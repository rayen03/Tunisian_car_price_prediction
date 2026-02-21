import argparse
import json
import logging
import random
import re
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional

import pandas as pd
import requests
from requests.utils import requote_uri
from bs4 import BeautifulSoup

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
)
logger = logging.getLogger(__name__)

BASE_URL = "https://www.tayara.tn"
LISTING_URL = "https://www.tayara.tn/listing/c/v%C3%A9hicules/"

USER_AGENTS = [
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/122.0.0.0 Safari/537.36",
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 "
    "(KHTML, like Gecko) Version/17.0 Safari/605.1.15",
    "Mozilla/5.0 (X11; Linux x86_64; rv:124.0) Gecko/20100101 Firefox/124.0",
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64; rv:124.0) Gecko/20100101 Firefox/124.0",
]

# Attribute labels on the ad detail page 
FIELD_MAP = {
    "Kilométrage": "km",
    "Année": "annee",
    "Marque": "marque",
    "Modèle": "model",
    "Carburant": "carburant",
    "Puissance fiscale": "puissance",
    "Boîte de vitesse": "boite",
    "Nombre de cylindres": "cylindre",
}


@dataclass
class CarListing:
    """Represents one scraped car advertisement."""

    url: str = ""
    title: str = "NULL"
    price: str = "NULL"
    location: str = "NULL"
    date_posted: str = "NULL"
    km: str = "NULL"
    annee: str = "NULL"
    marque: str = "NULL"
    model: str = "NULL"
    carburant: str = "NULL"
    puissance: str = "NULL"
    boite: str = "NULL"
    cylindre: str = "NULL"


def _make_session() -> requests.Session:
    """Return a requests.Session with a random desktop User-Agent."""
    session = requests.Session()
    session.headers.update(
        {
            "User-Agent": random.choice(USER_AGENTS),
            "Accept-Language": "fr-FR,fr;q=0.9,en;q=0.8",
            "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
        }
    )
    return session


def _safe_encode_url(url: str) -> str:
    """Percent-encode any non-ASCII characters in URL."""
    encoded = url.encode("utf-8", errors="replace").decode("ascii", errors="replace")
    return requote_uri(encoded)


def _fetch(
    session: requests.Session,
    url: str,
    max_retries: int = 4,
    backoff_base: float = 2.0,
) -> Optional[BeautifulSoup]:
    """Fetch URL with exponential back-off retries."""
    safe_url = _safe_encode_url(url)

    for attempt in range(1, max_retries + 1):
        try:
            session.headers["User-Agent"] = random.choice(USER_AGENTS)
            resp = session.get(safe_url, timeout=15)
            resp.raise_for_status()
            resp.encoding = resp.apparent_encoding or "utf-8"
            return BeautifulSoup(resp.text, "html.parser")
        except requests.HTTPError as exc:
            if exc.response is not None and exc.response.status_code == 404:
                logger.debug("404 — skipping %s", safe_url)
                return None
            logger.warning("HTTP %s on attempt %d/%d for %s",
                           exc.response.status_code if exc.response else "?",
                           attempt, max_retries, safe_url)
        except (UnicodeDecodeError, UnicodeError) as exc:
            logger.warning("Unicode error fetching %s: %s — skipping", safe_url, exc)
            return None
        except requests.RequestException as exc:
            logger.warning("Network error on attempt %d/%d for %s: %s",
                           attempt, max_retries, safe_url, exc)

        sleep_secs = backoff_base ** attempt
        time.sleep(sleep_secs)

    logger.error("All %d retries exhausted for %s", max_retries, url)
    return None


def parse_listing_page(page: BeautifulSoup) -> list[str]:
    """Extract all car-ad URLs from a category listing page."""
    anchors = page.find_all("a", href=re.compile(r"^/item/"))
    seen: set[str] = set()
    urls: list[str] = []
    for a in anchors:
        href = a["href"].rstrip("/") + "/"
        full = BASE_URL + href
        if full not in seen:
            seen.add(full)
            urls.append(full)
    return urls


def parse_ad_page(page: BeautifulSoup, url: str) -> CarListing:
    """Extract structured data from a single car-ad page."""
    listing = CarListing(url=url)

    # Try JSON-LD first
    for script in page.find_all("script", type="application/ld+json"):
        try:
            data = json.loads(script.string or "")
            items = data if isinstance(data, list) else [data]
            for item in items:
                if not isinstance(item, dict):
                    continue
                if item.get("@type") in ("Product", "Car", "Vehicle"):
                    listing.title = item.get("name", listing.title)
                    offers = item.get("offers", {})
                    if isinstance(offers, dict):
                        listing.price = str(offers.get("price", listing.price))
                    break
        except (json.JSONDecodeError, TypeError):
            pass

    # Title fallbacks
    if listing.title == "NULL":
        og = page.find("meta", property="og:title")
        if og and og.get("content"):
            listing.title = og["content"].strip()
    if listing.title == "NULL":
        h1 = page.find("h1")
        if h1:
            listing.title = h1.get_text(strip=True)

    # Price fallback
    if listing.price == "NULL":
        for text_node in page.find_all(string=re.compile(r"\d[\d\s]*(?:DT|dt|TND)", re.I)):
            m = re.search(r"([\d\s]+)(?:DT|dt|TND)", str(text_node))
            if m:
                listing.price = re.sub(r"\s", "", m.group(1))
                break

    # Location & date
    for tag in page.find_all(["p", "span"]):
        text = tag.get_text(" ", strip=True)
        if re.search(r",\s*\d+\s*(hour|minute|day|week|month|an|heure|jour|mois)", text, re.I):
            parts = text.split(",", 1)
            listing.location = parts[0].strip()
            listing.date_posted = parts[1].strip()
            break

    _parse_detail_attributes(page, listing)

    return listing


def _parse_detail_attributes(page: BeautifulSoup, listing: CarListing) -> None:
    """Fill missing listing fields from visible HTML attribute elements."""
    # dt / dd pairs
    for dt in page.find_all("dt"):
        label = dt.get_text(strip=True)
        if label not in FIELD_MAP:
            continue
        dd = dt.find_next_sibling("dd")
        if dd:
            val = dd.get_text(strip=True)
            if val:
                setattr(listing, FIELD_MAP[label], val)

    # th / td table rows
    for row in page.find_all("tr"):
        cells = row.find_all(["th", "td"])
        if len(cells) >= 2:
            label = cells[0].get_text(strip=True)
            if label in FIELD_MAP:
                val = cells[1].get_text(strip=True)
                if val:
                    setattr(listing, FIELD_MAP[label], val)

    # Generic sibling scan
    for label, field in FIELD_MAP.items():
        if getattr(listing, field) != "NULL":
            continue
        node = page.find(string=re.compile(rf"^\s*{re.escape(label)}\s*$"))
        if node and node.parent:
            sibling = node.parent.find_next_sibling()
            if sibling:
                val = sibling.get_text(strip=True)
                if val:
                    setattr(listing, field, val)


class TayaraScraper:
    """Scrapes car listings from tayara.tn via paginated category pages."""

    def __init__(
        self,
        output_path: str = "data/tayara_cars_raw.csv",
        max_retries: int = 4,
        page_delay: float = 1.5,
        ad_delay: float = 1.0,
    ) -> None:
        self.output_path = Path(output_path)
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        self.max_retries = max_retries
        self.page_delay = page_delay
        self.ad_delay = ad_delay
        self.listings: list[CarListing] = []

    def _load_checkpoint(self) -> set[str]:
        """Load already-scraped URLs from checkpoint file."""
        cp = self.output_path.with_suffix(".checkpoint.csv")
        if not cp.exists():
            return set()
        try:
            df = pd.read_csv(cp, usecols=["url"])
            already_done = set(df["url"].dropna().tolist())
            full_df = pd.read_csv(cp)
            for row in full_df.to_dict(orient="records"):
                self.listings.append(CarListing(**{k: str(v) for k, v in row.items()}))
            logger.info("Resumed from checkpoint: %d ads already scraped.", len(already_done))
            return already_done
        except Exception as exc:
            logger.warning("Could not load checkpoint (%s) — starting fresh.", exc)
            return set()

    def run(self, max_pages: int = 30) -> pd.DataFrame:
        """Execute the full scrape pipeline."""
        session = _make_session()
        all_ad_urls: list[str] = []

        already_scraped = self._load_checkpoint()

        # Collect ad URLs
        logger.info("Collecting ad URLs from %d listing pages…", max_pages)
        for page_num in range(1, max_pages + 1):
            url = f"{LISTING_URL}?page={page_num}"
            page = _fetch(session, url, max_retries=self.max_retries)
            if page is None:
                logger.warning("Failed to fetch listing page %d — stopping.", page_num)
                break

            ad_urls = parse_listing_page(page)
            if not ad_urls:
                logger.info("No ads on page %d — end of listings.", page_num)
                break

            all_ad_urls.extend(ad_urls)
            logger.info(
                "Page %d/%d: %d ads found (running total: %d)",
                page_num, max_pages, len(ad_urls), len(all_ad_urls),
            )
            time.sleep(self.page_delay + random.uniform(0, 0.8))

        # Deduplicate
        seen: set[str] = set()
        unique_urls = [u for u in all_ad_urls if not (u in seen or seen.add(u))]

        # Skip already done URLs
        pending_urls = [u for u in unique_urls if u not in already_scraped]
        logger.info(
            "Unique ad URLs: %d total, %d already done, %d to scrape now.",
            len(unique_urls), len(already_scraped), len(pending_urls),
        )

        # Fetch individual ads
        for idx, ad_url in enumerate(pending_urls):
            ad_page = _fetch(session, ad_url, max_retries=self.max_retries)
            if ad_page is None:
                continue

            listing = parse_ad_page(ad_page, ad_url)
            self.listings.append(listing)

            if (idx + 1) % 50 == 0:
                logger.info("Progress: %d / %d new ads scraped", idx + 1, len(pending_urls))
                self._checkpoint()

            time.sleep(self.ad_delay + random.uniform(0, 0.5))

        return self._save()

    def _checkpoint(self) -> None:
        """Write a crash-safe checkpoint CSV."""
        if not self.listings:
            return
        df = pd.DataFrame([asdict(l) for l in self.listings])
        cp = self.output_path.with_suffix(".checkpoint.csv")
        df.to_csv(cp, index=False)
        logger.info("Checkpoint saved → %s (%d rows)", cp, len(df))

    def _save(self) -> pd.DataFrame:
        """Persist all listings to output_path."""
        df = pd.DataFrame([asdict(l) for l in self.listings])
        df.to_csv(self.output_path, index=False)
        logger.info("Done. Saved %d listings → %s", len(df), self.output_path)
        return df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Tayara.tn car scraper")
    parser.add_argument("--max-pages", type=int, default=30)
    parser.add_argument("--output", default="data/tayara_cars_raw.csv")
    parser.add_argument("--ad-delay", type=float, default=1.0)
    parser.add_argument("--page-delay", type=float, default=1.5)
    args = parser.parse_args()

    TayaraScraper(
        output_path=args.output,
        ad_delay=args.ad_delay,
        page_delay=args.page_delay,
    ).run(max_pages=args.max_pages)

