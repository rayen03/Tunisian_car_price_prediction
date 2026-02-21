
import logging
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import RandomizedSearchCV, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor

try:
    import xgboost as xgb
    XGB_AVAILABLE = True
except ImportError:
    XGB_AVAILABLE = False

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Encoding helpers
# ---------------------------------------------------------------------------
def frequency_encode(df: pd.DataFrame, column: str) -> pd.Series:
    """Replace each value with its frequency (proportion of total rows)."""
    freq = df[column].value_counts(normalize=True)
    return df[column].map(freq).fillna(0)


def target_encode(
    train: pd.DataFrame,
    valid: pd.DataFrame,
    column: str,
    target: str = "price_log",
    smoothing: float = 10.0,
) -> tuple[pd.Series, pd.Series]:
    """Apply smoothed target encoding - blends category mean with global mean."""
    global_mean = train[target].mean()
    stats = train.groupby(column)[target].agg(["mean", "count"])
    stats["encoded"] = (
        (stats["count"] * stats["mean"] + smoothing * global_mean)
        / (stats["count"] + smoothing)
    )
    train_enc = train[column].map(stats["encoded"]).fillna(global_mean)
    valid_enc = valid[column].map(stats["encoded"]).fillna(global_mean)
    return train_enc, valid_enc


# ---------------------------------------------------------------------------
# Modeller class
# ---------------------------------------------------------------------------
class CarPriceModeller:
    """Trains multiple regression models to predict Tunisian car prices."""

    CATEGORICAL_COLS = ["brand", "model", "city", "fuel_type"]
    NUMERIC_COLS = ["car_age", "km", "km_per_year", "horse_pow"]

    def __init__(
        self,
        data_path: str,
        test_size: float = 0.2,
        random_state: int = 42,
        plots_dir: Optional[str] = "plots",
        encoding: str = "frequency",
    ) -> None:
        self.data_path = Path(data_path)
        self.test_size = test_size
        self.random_state = random_state
        self.plots_dir = Path(plots_dir) if plots_dir else None
        self.encoding = encoding

        if self.plots_dir:
            self.plots_dir.mkdir(parents=True, exist_ok=True)

    def run(self) -> pd.DataFrame:
        """Execute the full modelling pipeline."""
        df = pd.read_csv(self.data_path)
        X, y = self._prepare_features(df)

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=self.test_size, random_state=self.random_state
        )

        scaler = StandardScaler()
        X_train_sc = scaler.fit_transform(X_train)
        X_test_sc = scaler.transform(X_test)

        models = self._build_models()
        results = []

        for name, model, use_scaled in models:
            Xtr = X_train_sc if use_scaled else X_train
            Xte = X_test_sc if use_scaled else X_test

            logger.info("Training %s …", name)
            model.fit(Xtr, y_train)
            preds = model.predict(Xte)

            metrics = self._evaluate(y_test, preds, name)
            results.append({"model": name, **metrics})

            self._plot_residuals(y_test, preds, name)

        summary = pd.DataFrame(results).sort_values("rmse")
        logger.info("\n%s", summary.to_string(index=False))
        return summary

    def _prepare_features(self, df: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
        """Encode categoricals and assemble the feature matrix."""
        if "price_log" not in df.columns:
            raise ValueError("'price_log' column is missing — run CarDataPreprocessor first.")

        if len(df) < 100:
            logger.warning(
                "Only %d rows available. Consider scraping more pages "
                "(--max-pages 100+) for better model performance.", len(df)
            )

        y = df["price_log"].values
        X = pd.DataFrame(index=df.index)

        for col in self.NUMERIC_COLS:
            if col in df.columns:
                coverage = df[col].notna().mean()
                if coverage >= 0.5:
                    X[col] = df[col]
                else:
                    logger.warning("Skipping numeric column '%s' (%.0f%% coverage).", col, coverage * 100)

        for col in self.CATEGORICAL_COLS:
            if col not in df.columns:
                logger.warning("Categorical column '%s' not found — skipping.", col)
                continue
            coverage = df[col].notna().mean()
            if coverage < 0.5:
                logger.warning("Skipping categorical '%s' (%.0f%% coverage).", col, coverage * 100)
                continue
            enc_col = f"{col}_enc"
            filled = df[col].fillna("__missing__")
            X[enc_col] = frequency_encode(filled.to_frame(col), col)

        logger.info("Feature matrix: %d rows × %d features", *X.shape)
        return X, y

    def _build_models(self) -> list[tuple]:
        """Instantiate all models with tuned or sensible defaults."""
        rf_params = {
            "n_estimators": [100, 200, 400],
            "max_depth": [10, 20, None],
            "min_samples_split": [2, 5, 10],
            "min_samples_leaf": [1, 2, 4],
            "max_features": ["sqrt", 0.5],
        }
        rf = RandomizedSearchCV(
            RandomForestRegressor(random_state=self.random_state),
            param_distributions=rf_params,
            n_iter=15,
            cv=5,
            scoring="neg_root_mean_squared_error",
            random_state=self.random_state,
            n_jobs=-1,
            verbose=1,
        )

        models = [
            ("LinearRegression", LinearRegression(), True),
            ("DecisionTree", DecisionTreeRegressor(max_depth=12, random_state=self.random_state), False),
            ("RandomForest (tuned)", rf, False),
        ]

        if XGB_AVAILABLE:
            xgb_model = xgb.XGBRegressor(
                n_estimators=300,
                learning_rate=0.05,
                max_depth=7,
                subsample=0.8,
                colsample_bytree=0.8,
                objective="reg:squarederror",
                random_state=self.random_state,
                n_jobs=-1,
            )
            models.append(("XGBoost", xgb_model, False))
        else:
            logger.warning("xgboost not installed — skipping XGBoost model.")

        return models

    @staticmethod
    def _evaluate(y_true: np.ndarray, y_pred: np.ndarray, model_name: str) -> dict:
        """Compute regression metrics in original price space."""
        y_true_orig = np.expm1(y_true)
        y_pred_orig = np.expm1(y_pred)

        mae = mean_absolute_error(y_true_orig, y_pred_orig)
        rmse = np.sqrt(mean_squared_error(y_true_orig, y_pred_orig))
        r2 = r2_score(y_true_orig, y_pred_orig)

        logger.info(
            "[%s] MAE=%.0f DT | RMSE=%.0f DT | R²=%.4f",
            model_name, mae, rmse, r2,
        )
        return {"mae": mae, "rmse": rmse, "r2": r2}

    def _plot_residuals(
        self, y_true: np.ndarray, y_pred: np.ndarray, model_name: str
    ) -> None:
        """Save a residual distribution plot for the given model."""
        if self.plots_dir is None:
            return

        residuals = y_true - y_pred
        fig, ax = plt.subplots(figsize=(7, 4))
        sns.histplot(residuals, kde=True, ax=ax, color="steelblue")
        ax.axvline(0, color="red", linestyle="--", linewidth=1)
        ax.set_title(f"Residual Distribution — {model_name}")
        ax.set_xlabel("Prediction Error (log price)")
        ax.set_ylabel("Count")
        plt.tight_layout()

        safe_name = model_name.replace(" ", "_").replace("(", "").replace(")", "")
        fig.savefig(self.plots_dir / f"residuals_{safe_name}.png", dpi=120)
        plt.close(fig)
        logger.info("Residual plot saved for %s", model_name)

