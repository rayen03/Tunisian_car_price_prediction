import logging
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

CURRENT_YEAR: int = 2025  


class CarDataPreprocessor:
    """Cleans raw tayara.tn car data and engineers predictive features."""

    RENAME_MAP = {
        "km": "km",
        "annee": "year",
        "marque": "brand",
        "carburant": "fuel_type",
        "boite": "transmission",
        "puissance": "horse_pow",
        "cylindre": "cylinders",
    }

    def __init__(
        self,
        input_path: str,
        current_year: int = CURRENT_YEAR,
        min_brand_count: int = 20,
        iqr_multiplier: float = 1.5,
    ) -> None:
        self.input_path = Path(input_path)
        self.current_year = current_year
        self.min_brand_count = min_brand_count
        self.iqr_multiplier = iqr_multiplier
        self.df: pd.DataFrame = pd.DataFrame()

    def run(self, output_path: Optional[str] = None) -> pd.DataFrame:
        """Execute the full cleaning pipeline."""
        self.df = pd.read_csv(self.input_path)
        logger.info("Loaded %d rows from %s", len(self.df), self.input_path)

        steps = [
            self._filter_car_ads_only,
            self._rename_columns,
            self._split_location,
            self._drop_useless_columns,
            self._replace_null_strings,
            self._clean_year,
            self._clean_km,
            self._clean_price,
            self._clean_horse_pow,
            self._remove_iqr_outliers,
            self._engineer_features,
            self._filter_rare_brands,
        ]

        for step in steps:
            before = len(self.df)
            step()
            after = len(self.df)
            if before != after:
                logger.info("%s: %d → %d rows (-%d)", step.__name__, before, after, before - after)

        if output_path:
            out = Path(output_path)
            out.parent.mkdir(parents=True, exist_ok=True)
            tmp = out.with_suffix(".tmp.csv")
            self.df.to_csv(tmp, index=False, encoding="utf-8-sig")
            try:
                if out.exists():
                    out.unlink()
                tmp.rename(out)
                logger.info("Saved cleaned data → %s", out)
            except PermissionError:
                logger.warning(
                    "Could not replace %s (file is locked). "
                    "Data saved to %s instead.", out, tmp
                )

        return self.df.copy()

    def _filter_car_ads_only(self) -> None:
        """Keep only car ads - filter out real-estate, services, etc."""
        if "url" not in self.df.columns:
            return
        mask = self.df["url"].astype(str).str.contains("/item/voitures/", na=False)
        self.df = self.df[mask].copy()

    def _rename_columns(self) -> None:
        """Rename raw column names to English snake_case."""
        self.df.rename(columns=self.RENAME_MAP, inplace=True)

    def _split_location(self) -> None:
        """Extract city name from the scraped location field."""
        loc = self.df["location"].astype(str).str.encode("utf-8", errors="replace").str.decode("utf-8", errors="replace")

        city = loc.str.replace(
            r"^(?:v[ée]hicules?|voitures?|autos?)\s*", "", regex=True, case=False
        ).str.strip()
        city = city.replace("", np.nan)
        self.df["city"] = city
        self.df.drop(columns=["location"], inplace=True)

    def _drop_useless_columns(self) -> None:
        """Remove columns that are not useful for modelling."""
        to_drop = ["Unnamed: 0", "date", "region", "cylinders"]
        existing = [c for c in to_drop if c in self.df.columns]
        self.df.drop(columns=existing, inplace=True)

    def _replace_null_strings(self) -> None:
        """Convert 'NULL' string to proper np.nan."""
        self.df.replace("NULL", np.nan, inplace=True)

    def _clean_year(self) -> None:
        """Validate and convert the year column."""
        self.df.dropna(subset=["year"], inplace=True)
        self.df["year"] = pd.to_numeric(self.df["year"], errors="coerce")
        self.df.dropna(subset=["year"], inplace=True)
        self.df["year"] = self.df["year"].astype(int)
        valid_mask = self.df["year"].between(1900, self.current_year)
        self.df = self.df[valid_mask].copy()

    def _clean_km(self) -> None:
        """Clean the kilometres-driven column."""
        self.df["km"] = (
            self.df["km"]
            .astype(str)
            .str.replace(r"[\s,]", "", regex=True)
        )
        self.df["km"] = pd.to_numeric(self.df["km"], errors="coerce")
        self.df.dropna(subset=["km"], inplace=True)
        self.df = self.df[self.df["km"] >= 0].copy()

    # Fake/placeholder prices sellers use when they don't want to show real price
    FAKE_PRICES: frozenset = frozenset([
        1111, 1112, 1113, 1122, 1123, 1124, 1133, 1144, 1155, 1166, 1177,
        1188, 1199, 1212, 1221, 1222, 1230, 1231, 1232, 1233, 1234, 1235,
        1236, 1237, 1238, 1239, 1243, 1244, 1245, 1246, 1247, 1248, 1249,
        1250, 1255, 1256, 1257, 1258, 1260, 1299, 1300, 1350, 1357, 1400,
        2222, 3333, 4444, 5555, 6666, 7777, 8888, 9999,
        11111, 12345, 22222, 33333, 44444, 55555, 99999, 123456,
    ])

    MIN_PRICE_DT: int = 3_000
    MAX_PRICE_DT: int = 800_000

    def _clean_price(self) -> None:
        """Clean the price column with multi-stage validation."""
        self.df["price"] = pd.to_numeric(self.df["price"], errors="coerce")
        self.df.dropna(subset=["price"], inplace=True)
        self.df = self.df[self.df["price"] > 0].copy()

        # Scale prices written in thousands (< 500 DT)
        scale_mask = self.df["price"] < 500
        self.df.loc[scale_mask, "price"] *= 1000
        logger.debug("Scaled %d prices from thousands notation.", scale_mask.sum())

        # Remove known fake placeholder prices
        fake_mask = self.df["price"].isin(self.FAKE_PRICES)
        n_fake = fake_mask.sum()
        if n_fake:
            logger.info("Dropping %d rows with fake placeholder prices %s…",
                        n_fake, sorted(self.df.loc[fake_mask, "price"].unique().astype(int).tolist())[:10])
        self.df = self.df[~fake_mask].copy()

        # Floor at MIN_PRICE_DT
        below_floor = self.df["price"] < self.MIN_PRICE_DT
        n_below = below_floor.sum()
        if n_below:
            logger.info("Dropping %d rows with price < %d DT.", n_below, self.MIN_PRICE_DT)
        self.df = self.df[~below_floor].copy()

        # Cap at MAX_PRICE_DT
        above_cap = self.df["price"] > self.MAX_PRICE_DT
        n_above = above_cap.sum()
        if n_above:
            logger.info("Dropping %d rows with price > %d DT.", n_above, self.MAX_PRICE_DT)
        self.df = self.df[~above_cap].copy()

    def _clean_horse_pow(self) -> None:
        """Clean the fiscal horsepower column."""
        self.df["horse_pow"] = pd.to_numeric(self.df["horse_pow"], errors="coerce")
        self.df.dropna(subset=["horse_pow"], inplace=True)
        self.df = self.df[self.df["horse_pow"].between(1, 50)].copy()

        if (self.df["horse_pow"] == 0).any():
            median_hp = self.df.loc[self.df["horse_pow"] != 0, "horse_pow"].median()
            self.df.loc[self.df["horse_pow"] == 0, "horse_pow"] = median_hp
        self.df["horse_pow"] = self.df["horse_pow"].astype(int)

    def _remove_iqr_outliers(self) -> None:
        """Remove rows where numeric columns fall outside IQR fences."""
        numeric_cols = ["price", "km", "horse_pow"]
        for col in numeric_cols:
            if col not in self.df.columns:
                continue
            q1 = self.df[col].quantile(0.25)
            q3 = self.df[col].quantile(0.75)
            iqr = q3 - q1
            lower = q1 - self.iqr_multiplier * iqr
            upper = q3 + self.iqr_multiplier * iqr
            before = len(self.df)
            self.df = self.df[self.df[col].between(lower, upper)].copy()
            logger.debug(
                "IQR filter on '%s': removed %d rows (fence=[%.1f, %.1f])",
                col, before - len(self.df), lower, upper,
            )

    def _engineer_features(self) -> None:
        """Create new derived features."""
        self.df["car_age"] = self.current_year - self.df["year"]
        self.df["km_per_year"] = self.df["km"] / self.df["car_age"].clip(lower=1)
        self.df["price_log"] = np.log1p(self.df["price"])
        self.df["brand_model"] = self.df["brand"].str.strip() + "_" + self.df["model"].str.strip()

    def _filter_rare_brands(self) -> None:
        """Drop brands with fewer than min_brand_count listings."""
        self.df = (
            self.df.groupby("brand")
            .filter(lambda x: len(x) >= self.min_brand_count)
            .copy()
        )

