"""Scraper for ST Engineering careers site (https://careers.stengg.com).

The site is built on Phenom People ATS — a React SPA that requires JavaScript
execution. This scraper uses Playwright (headless Chromium) to render pages,
paginate via the "Load More" button, and extract structured job data.

Usage
-----
    # Full scrape (headless by default)
    python scrapers/stengg_careers_scraper.py

    # Test with visible browser, 5 jobs
    python scrapers/stengg_careers_scraper.py --no-headless --limit 5 --verbose

    # Custom output paths
    python scrapers/stengg_careers_scraper.py \
        --csv-output output/jobs.csv --output output/jobs.xls
"""

from __future__ import annotations

import argparse
import csv
import logging
import random
import re
import sys
import time
from dataclasses import asdict, dataclass, fields
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Optional, Tuple

import pandas as pd
from playwright.sync_api import Page, TimeoutError as PlaywrightTimeoutError, sync_playwright

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scrapers.progress import PercentProgress, close_progress

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

BASE_URL = "https://careers.stengg.com/search/?createNewAlert=false&q="

USER_AGENT = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/129.0.0.0 Safari/537.36"
)

# Selectors used on the search/listing page
JOB_CARD_SELECTORS = [
    "[data-ph-at-id='jobs-list-item']",
    "li.job-list-item",
    "div[class*='job-card']",
    "li[class*='job']",
]

# Combined selector string for wait_for_selector calls
JOB_CARD_SELECTOR_COMBINED = ", ".join(JOB_CARD_SELECTORS)

LOAD_MORE_SELECTORS = [
    "button[data-ph-at-id='jobs-btn-load-more']",
    "button[class*='load-more']",
    "button:has-text('Load More')",
    "button:has-text('Show More')",
    "[aria-label*='load more' i]",
]

# Selectors for individual job detail pages
DETAIL_FIELD_SELECTORS: dict[str, list[str]] = {
    "title": [
        "[data-ph-at-id='job-title']",
        "h1.job-title",
        "h1",
    ],
    "location": [
        "[data-ph-at-id='jobs-item-location-text']",
        "[data-ph-at-id*='location']",
        "span[class*='location']",
        "[class*='job-location']",
        "[class*='location']",
    ],
    "employment_type": [
        "[data-ph-at-id='job-employment-type']",
        "[class*='employment-type']",
        "[class*='job-type']",
        "span[class*='type']",
    ],
    "department": [
        "[data-ph-at-id='job-department']",
        "nav[aria-label*='breadcrumb'] li:nth-child(2)",
        "[class*='department']",
        "[class*='category']",
    ],
    "description": [
        "[data-ph-at-id='job-description']",
        "div[class*='job-description']",
        "div[id*='description']",
        "div[class*='description-body']",
        "div[class*='description']",
        "article",
    ],
}

# Heading keywords that signal the start of a requirements section
REQUIREMENTS_HEADINGS = re.compile(
    r"(requirement|qualification|what we(?:'re)? looking for|"
    r"you will need|you(?:'ll)? need|skills required|"
    r"what you(?:'ll)? bring|minimum requirement)",
    re.IGNORECASE,
)

# Extract the numeric job ID from the URL path (last segment)
JOB_ID_PATTERN = re.compile(r"/(\d+)/?$")

# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------


@dataclass
class JobRecord:
    job_id: str
    job_title: str
    department: str
    location: str
    employment_type: str
    url: str
    description: str
    requirements: str
    date_scraped: str


CSV_FIELDNAMES = [f.name for f in fields(JobRecord)]

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def configure_logging(verbose: bool) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
        level=level,
    )


def parse_args() -> argparse.Namespace:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    parser = argparse.ArgumentParser(
        description="Scrape all career listings from careers.stengg.com"
    )
    parser.add_argument(
        "--csv-output",
        default=f"output/stengg_careers_{timestamp}.csv",
        help="Path for the output CSV file.",
    )
    parser.add_argument(
        "--output",
        default=f"output/stengg_careers_{timestamp}.xls",
        help="Path for the output XLS file.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Maximum number of jobs to scrape. 0 = no limit (default).",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=1.5,
        help="Base delay in seconds between page navigations (default: 1.5).",
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        default=True,
        help="Run browser headlessly (default: True).",
    )
    parser.add_argument(
        "--no-headless",
        dest="headless",
        action="store_false",
        help="Show the browser window (useful for debugging selectors).",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        default=False,
        help="Enable verbose (debug) logging.",
    )
    return parser.parse_args()


def gentle_pause(base_delay: float) -> None:
    """Sleep for base_delay seconds ± 20% jitter."""
    if base_delay <= 0:
        return
    jitter = random.uniform(-0.2, 0.2) * base_delay
    time.sleep(max(0.1, base_delay + jitter))


def sanitize_text(value: Optional[str]) -> str:
    """Collapse whitespace and strip, mirroring listing_schema.sanitize_csv_value."""
    if not isinstance(value, str):
        return ""
    cleaned = value.replace("\r\n", " ").replace("\r", " ").replace("\n", " ")
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
    return cleaned.strip()


def extract_job_id(url: str) -> str:
    """Extract the numeric job ID from the URL path."""
    match = JOB_ID_PATTERN.search(url.rstrip("/"))
    return match.group(1) if match else ""


def try_selector(container, selectors: List[str]) -> str:
    """Try CSS selectors in order and return inner_text() of the first match."""
    for sel in selectors:
        try:
            el = container.query_selector(sel)
            if el:
                text = el.inner_text()
                if text and text.strip():
                    return text.strip()
        except Exception:
            pass
    return ""


def extract_requirements(full_text: str) -> Tuple[str, str]:
    """Split description text at the first requirements-like heading.

    Returns (description_body, requirements_body). If no heading is found,
    the entire text goes into description and requirements is empty.
    """
    lines = full_text.splitlines()
    split_idx = None
    for i, line in enumerate(lines):
        stripped = line.strip()
        if stripped and REQUIREMENTS_HEADINGS.search(stripped):
            split_idx = i
            break
    if split_idx is None:
        return full_text.strip(), ""
    desc = "\n".join(lines[:split_idx]).strip()
    reqs = "\n".join(lines[split_idx:]).strip()
    return desc, reqs


# ---------------------------------------------------------------------------
# Stage 1: Collect job URLs from the search/listing page
# ---------------------------------------------------------------------------


def _find_load_more_button(page: Page):
    """Return the first visible Load More button element, or None."""
    for sel in LOAD_MORE_SELECTORS:
        try:
            btn = page.query_selector(sel)
            if btn and btn.is_visible():
                return btn
        except Exception:
            pass
    return None


def _count_job_cards(page: Page) -> int:
    """Count the number of job cards currently rendered on the page."""
    for sel in JOB_CARD_SELECTORS:
        try:
            cards = page.query_selector_all(sel)
            if cards:
                return len(cards)
        except Exception:
            pass
    return 0


def collect_job_urls(
    page: Page,
    limit: int,
    delay: float,
    progress: PercentProgress,
) -> List[str]:
    """Navigate the search page, paginate with Load More, and return all job URLs."""
    logging.info("Navigating to search page: %s", BASE_URL)
    page.goto(BASE_URL, wait_until="domcontentloaded", timeout=60_000)

    # Wait for initial job cards
    try:
        page.wait_for_selector(JOB_CARD_SELECTOR_COMBINED, timeout=30_000)
    except PlaywrightTimeoutError:
        logging.error(
            "Timed out waiting for job cards. The page structure may have changed."
        )
        return []

    progress.advance_to(5)
    logging.info("Initial job cards loaded. Starting Load More pagination...")

    page_num = 1
    while True:
        count_before = _count_job_cards(page)
        logging.debug("Page %s: %s cards visible so far", page_num, count_before)
        progress.set_postfix(f"Loading listings (page {page_num}, {count_before} jobs)")

        # Check limit early
        if limit > 0 and count_before >= limit:
            logging.info("Limit of %s reached; stopping pagination.", limit)
            break

        btn = _find_load_more_button(page)
        if btn is None:
            logging.info("No Load More button found — all listings loaded.")
            break

        try:
            btn.scroll_into_view_if_needed()
            btn.click()
            # Wait for new cards to appear
            page.wait_for_function(
                f"document.querySelectorAll({repr(JOB_CARD_SELECTORS[0])}).length > {count_before}",
                timeout=15_000,
            )
        except PlaywrightTimeoutError:
            logging.warning(
                "Load More clicked but card count did not increase — treating as done."
            )
            break
        except Exception as exc:
            logging.warning("Error clicking Load More: %s — treating as done.", exc)
            break

        page_num += 1
        gentle_pause(delay)

    # Collect all unique job URLs from rendered cards
    seen: set[str] = set()
    urls: List[str] = []
    anchors = page.query_selector_all("a[href*='/job/']")
    for anchor in anchors:
        try:
            href = anchor.get_attribute("href")
        except Exception:
            continue
        if not href:
            continue
        if href.startswith("/"):
            href = "https://careers.stengg.com" + href
        if href in seen:
            continue
        seen.add(href)
        urls.append(href)
        if limit > 0 and len(urls) >= limit:
            break

    logging.info("Collected %s unique job URLs.", len(urls))
    return urls


# ---------------------------------------------------------------------------
# Stage 2: Extract job details from individual job pages
# ---------------------------------------------------------------------------


def extract_job_detail(page: Page, url: str, retries: int = 3) -> Optional[JobRecord]:
    """Navigate to a job detail page and extract structured data."""
    for attempt in range(1, retries + 1):
        try:
            page.goto(url, wait_until="domcontentloaded", timeout=45_000)
            # Wait for the job title element before extracting
            page.wait_for_selector(
                "h1, [data-ph-at-id='job-title']",
                timeout=20_000,
            )

            title = try_selector(page, DETAIL_FIELD_SELECTORS["title"])
            location = try_selector(page, DETAIL_FIELD_SELECTORS["location"])
            emp_type = try_selector(page, DETAIL_FIELD_SELECTORS["employment_type"])
            department = try_selector(page, DETAIL_FIELD_SELECTORS["department"])
            full_desc = try_selector(page, DETAIL_FIELD_SELECTORS["description"])

            description, requirements = extract_requirements(full_desc)

            return JobRecord(
                job_id=extract_job_id(url),
                job_title=sanitize_text(title),
                department=sanitize_text(department),
                location=sanitize_text(location),
                employment_type=sanitize_text(emp_type),
                url=url,
                description=sanitize_text(description),
                requirements=sanitize_text(requirements),
                date_scraped=datetime.now(timezone.utc).isoformat(),
            )

        except PlaywrightTimeoutError:
            logging.warning(
                "Timeout on attempt %s/%s for %s", attempt, retries, url
            )
            if attempt < retries:
                time.sleep(5 * attempt)
        except Exception as exc:
            logging.error(
                "Failed to extract %s (attempt %s/%s): %s", url, attempt, retries, exc
            )
            if attempt < retries:
                time.sleep(3 * attempt)

    logging.error("Giving up on %s after %s attempts.", url, retries)
    return None


# ---------------------------------------------------------------------------
# Output helpers
# ---------------------------------------------------------------------------


def write_job_csv_row(
    record: JobRecord,
    writer: csv.DictWriter,
    csv_file,
) -> None:
    """Write a single JobRecord to the CSV file immediately."""
    writer.writerow(asdict(record))
    csv_file.flush()


def jobs_to_dataframe(records: List[JobRecord]) -> pd.DataFrame:
    return pd.DataFrame([asdict(r) for r in records], columns=CSV_FIELDNAMES)


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------


def scrape_all_jobs(
    limit: int,
    delay: float,
    headless: bool,
    csv_writer: csv.DictWriter,
    csv_file,
    progress: PercentProgress,
) -> List[JobRecord]:
    """Run both scraping stages inside a single Playwright browser context."""
    records: List[JobRecord] = []

    with sync_playwright() as pw:
        browser = pw.chromium.launch(headless=headless)
        context = browser.new_context(
            user_agent=USER_AGENT,
            viewport={"width": 1280, "height": 800},
            java_script_enabled=True,
        )
        # Block heavy media assets to speed up page loads
        context.route(
            "**/*.{png,jpg,jpeg,gif,svg,woff,woff2,mp4,webp,ico}",
            lambda route: route.abort(),
        )
        page = context.new_page()

        try:
            # ── Stage 1: collect job URLs ──────────────────────────────
            progress.set_postfix("Collecting job URLs")
            job_urls = collect_job_urls(page, limit, delay, progress)
            progress.advance_to(20)

            if not job_urls:
                logging.warning(
                    "No job URLs found. The site may have changed its structure."
                )
                return records

            # ── Stage 2: extract details ───────────────────────────────
            total = len(job_urls)
            logging.info("Extracting details for %s jobs...", total)

            for idx, url in enumerate(job_urls, start=1):
                progress.set_postfix(f"Detail {idx}/{total}: {url.split('/')[-2]}")
                logging.debug("[%s/%s] %s", idx, total, url)

                record = extract_job_detail(page, url)
                if record:
                    records.append(record)
                    write_job_csv_row(record, csv_writer, csv_file)
                    logging.info(
                        "[%s/%s] Scraped: %s (%s)",
                        idx, total, record.job_title, record.location,
                    )
                else:
                    logging.warning("[%s/%s] Skipped (extraction failed): %s", idx, total, url)

                progress.update_phase(idx, total, 20, 99)
                gentle_pause(delay)

        finally:
            browser.close()

    return records


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def main() -> None:
    args = parse_args()
    configure_logging(args.verbose)
    start_time = time.perf_counter()

    csv_path = Path(args.csv_output)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    xls_path = Path(args.output)
    xls_path.parent.mkdir(parents=True, exist_ok=True)

    limit = max(0, args.limit)
    logging.info(
        "Starting ST Engineering careers scrape (limit=%s, delay=%.1fs, headless=%s)",
        limit if limit > 0 else "none",
        args.delay,
        args.headless,
    )

    progress = PercentProgress("ST Engineering Careers", leave=True)
    records: List[JobRecord] = []

    try:
        with open(csv_path, "w", newline="", encoding="utf-8") as csv_file:
            csv_writer = csv.DictWriter(csv_file, fieldnames=CSV_FIELDNAMES)
            csv_writer.writeheader()
            records = scrape_all_jobs(
                limit=limit,
                delay=args.delay,
                headless=args.headless,
                csv_writer=csv_writer,
                csv_file=csv_file,
                progress=progress,
            )
    finally:
        close_progress(progress)
        elapsed = time.perf_counter() - start_time
        logging.info(
            "Scraped %s jobs in %.2f seconds. CSV: %s",
            len(records), elapsed, csv_path,
        )

    if not records:
        logging.warning("No records scraped — XLS export skipped.")
        return

    df = jobs_to_dataframe(records)
    logging.info("Writing %s rows to %s", len(df), xls_path)
    try:
        df.to_excel(xls_path, index=False, engine="xlwt")
        logging.info("XLS written: %s", xls_path)
    except Exception as exc:
        logging.error("XLS export failed (%s). CSV at %s is complete.", exc, csv_path)


if __name__ == "__main__":
    main()
