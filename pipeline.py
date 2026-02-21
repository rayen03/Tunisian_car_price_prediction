"""Entry point for Tayara Car Price Pipeline."""
import argparse
import logging

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
)
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="Tayara Car Price Pipeline")
    parser.add_argument("--scrape", action="store_true", help="Run the web scraper")
    parser.add_argument("--clean", action="store_true", help="Run data cleaning/feature engineering")
    parser.add_argument("--model", action="store_true", help="Train and evaluate models")
    parser.add_argument("--max-pages", type=int, default=50,
                        help="Number of listing pages to scrape (≈30 ads/page)")
    parser.add_argument("--raw-path", default="data/tayara_cars_raw.csv",
                        help="Path for raw scraped CSV")
    parser.add_argument("--clean-path", default="data/tayara_cars_clean.csv",
                        help="Path for cleaned CSV")
    parser.add_argument("--ad-delay", type=float, default=1.0,
                        help="Seconds to wait between individual ad fetches")
    return parser.parse_args()


def run_scraper(raw_path: str, max_pages: int, ad_delay: float) -> None:
    """Run the TayaraScraper."""
    from scraper import TayaraScraper
    scraper = TayaraScraper(output_path=raw_path, ad_delay=ad_delay)
    df = scraper.run(max_pages=max_pages)
    if df.empty:
        logger.error(
            "Scraper returned 0 rows. "
            "Check your internet connection and that tayara.tn is reachable."
        )
        raise SystemExit(1)
    logger.info("Scraping complete: %d rows collected.", len(df))


def run_preprocessing(raw_path: str, clean_path: str) -> None:
    """Run the data cleaning + feature engineering pipeline."""
    from preprocessing import CarDataPreprocessor
    prep = CarDataPreprocessor(raw_path)
    df = prep.run(output_path=clean_path)
    logger.info("Preprocessing complete: %d rows, %d columns.", *df.shape)


def run_modelling(clean_path: str) -> None:
    """Train and evaluate all regression models."""
    from modelling import CarPriceModeller
    modeller = CarPriceModeller(clean_path)
    results = modeller.run()
    print("\n===== Model Comparison (prices in DT) =====")
    print(results.to_string(index=False))


def main() -> None:
    """Entry point — parse args and execute selected pipeline stages."""
    args = parse_args()

    if not any([args.scrape, args.clean, args.model]):
        logger.warning("No stage selected. Use --scrape, --clean, and/or --model.")
        return

    if args.scrape:
        run_scraper(args.raw_path, args.max_pages, args.ad_delay)

    if args.clean:
        run_preprocessing(args.raw_path, args.clean_path)

    if args.model:
        run_modelling(args.clean_path)


if __name__ == "__main__":
    main()

