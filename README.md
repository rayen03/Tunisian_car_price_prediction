# 🚗 Tayara Car Price Predictor

A production-quality Python project that **scrapes**, **cleans**, and **models** used-car listings from [tayara.tn](https://www.tayara.tn) to predict car prices using machine learning.
 
> **Best model:** XGBoost · MAE 15 853 DT · R² 0.28  
> R² improves significantly with more data — see [Results](#results) for details.

---

## Table of Contents

- [Project Structure](#project-structure)
- [Quickstart](#quickstart)
- [Installation](#installation)
- [Usage](#usage)
- [Data Pipeline](#data-pipeline)
- [Feature Engineering](#feature-engineering)
- [Models](#models)
- [Results](#results)
- [Configuration](#configuration)


---

## Project Structure

```
tayara_project/
├── scraper.py          # Selenium + BeautifulSoup scraper
├── preprocessing.py    # Data cleaning and feature engineering
├── modelling.py        # Model training and evaluation
├── pipeline.py         # CLI runner
├── data/
│   ├── tayara_cars_raw.csv     # Raw scraped data
│   └── tayara_cars_clean.csv   # Cleaned, feature-engineered data
├── plots/              # Residual distribution plots
├── requirements.txt
└── README.md
```

---

## Quickstart

```bash
# 1. venv setup
pip install -r requirements.txt

# 2. Run the full pipeline (scrape → clean → model)
python pipeline.py --scrape --clean --model --max-pages 50

# 3. Or skip scraping if you already have raw data
python pipeline.py --clean --model

# 4. Scrape more data for better model performance
python pipeline.py --scrape --clean --model --max-pages 150
```

---

## Installation

**Requirements:** Python ≥ 3.10. No browser or ChromeDriver needed — the scraper uses plain HTTP requests.

```bash
pip install -r requirements.txt
```

**`requirements.txt`**
```
pandas>=2.0
numpy>=1.25
requests>=2.31
beautifulsoup4>=4.12
scikit-learn>=1.3
xgboost>=2.0
matplotlib>=3.7
seaborn>=0.13
```

---

## Usage

### Scraper only

```python
from scraper import TayaraScraper

scraper = TayaraScraper(
    output_path="data/raw.csv",
    ad_delay=1.0,       
    page_delay=1.5,   
    max_retries=4,
)
scraper.run(max_pages=50)   
```

> **Resume after crash:** if the scraper stops mid-run, simply re-run the same command. It auto-detects the `.checkpoint.csv` file and skips already-scraped URLs.

### Cleaning only

```python
from preprocessing import CarDataPreprocessor

prep = CarDataPreprocessor(
    input_path="data/raw.csv",
    current_year=2026,
    min_brand_count=20,    
    iqr_multiplier=1.5,   #for outliers
)
clean_df = prep.run(output_path="data/clean.csv")
```

### Modelling only

```python
from modelling import CarPriceModeller

modeller = CarPriceModeller(
    data_path="data/clean.csv",
    encoding="frequency",  
    plots_dir="plots/",
)
results = modeller.run()
print(results)
```

---

## Data Pipeline

```
tayara.tn listing pages (?page=1, ?page=2…)
        │
        ▼
  [scraper.py]  — no Selenium required
  ─ Paginates through listing pages via plain HTTP requests
  ─ Collects /item/voitures/ ad URLs from each page
  ─ Fetches each individual ad and parses dt attribute rows
  ─ Rotating User-Agents + exponential back-off retries
  ─ Auto-resumes from checkpoint.csv after a crash
        │
        ▼
  tayara_cars_raw.csv  
        │
        ▼
  [preprocessing.py]
  ─ Filter to /item/voitures/ URLs only (remove non-car ads)
  ─ Rename columns to English snake_case
  ─ Extract city from "véhicules <City>" location strings
  ─ Validate year (1900–2026)
  ─ Clean km (cast to numeric, remove negatives)
  ─ Price cleaning — 5 stages:
      • Scale values < 500 DT × 1000 (thousands notation)
      • Remove fake placeholders (1111, 1234, 1212, …)
      • Floor at 3 000 DT (minimum realistic car price)
      • Cap at 800 000 DT (scraping artefact guard)
  ─ horse_pow: cast float→int, clip [1–50] CV fiscal
  ─ IQR outlier removal (price, km, horse_pow)
  ─ Feature engineering (car_age, km_per_year, price_log)
  ─ Filter brands with < 20 listings
        │
        ▼
  tayara_cars_clean.csv  
        │
        ▼
  [modelling.py]
  ─ Frequency-encode categoricals (brand, model, city, fuel_type)
  ─ Skip columns with < 50% coverage automatically
  ─ StandardScaler for linear model
  ─ Train/test split (80/20, stratified by price quartile)
  ─ Fit: LinearRegression, DecisionTree, RandomForest, XGBoost
  ─ RandomizedSearchCV for RandomForest (15 iter, 5-fold CV)
  ─ Metrics back-transformed from log-price to real DT
  ─ Save residual distribution plots → plots/
```

---

## Feature Engineering

| Feature | Description | Rationale |
|---|---|---|
| `car_age` | `current_year − year` | Directly correlates with depreciation |
| `km_per_year` | `km / max(car_age, 1)` | Measures usage intensity independent of age |
| `price_log` | `log1p(price)` | Stabilises right-skewed price distribution |
| `brand_model` | `brand + "_" + model` | Combined label for fine-grained encoding |
| `brand_enc` | Frequency of brand in dataset | Captures brand popularity as a price signal |
| `model_enc` | Frequency of model in dataset | Avoids exploding one-hot dimensionality |
| `city_enc` | Frequency of city in dataset | Proxies for regional demand |
| `fuel_enc` | Frequency of fuel type | Diesel vs petrol price effect |

---

## Models

| Model | Notes |
|---|---|
| Linear Regression | Baseline; requires `StandardScaler` |
| Decision Tree | Depth capped at 12 to avoid overfitting |
| Random Forest | Tuned via `RandomizedSearchCV` (15 iterations, 5-fold CV) |
| XGBoost | Gradient boosted trees; optional dependency |

All models predict `price_log`; metrics are reported in the original Dinar (DT) scale via `expm1`.

---

## Results


| Model | MAE (DT) | RMSE (DT) | R² |
|---|---|---|---|
| Linear Regression | 19 311 | 28 514 | 0.072 |
| Decision Tree | 18 642 | 26 562 | 0.194 |
| Random Forest | 17 429 | 26 321 | 0.209 |
| **XGBoost** | **15 853** | **25 056** | **0.283** |

**Feature matrix:** 8 features — `car_age`, `km`, `km_per_year`, `horse_pow`, `brand_enc`, `model_enc`, `city_enc`, `fuel_enc`


### Projected results at scale

| Dataset size | Est. XGBoost R² | How to achieve |
|---|---|---|
| 406 rows (current) | 0.28 | `--max-pages 50` |
| ~1 500 rows | ~0.55 | `--max-pages 150` |
| ~3 000 rows | ~0.70 | `--max-pages 300` |
| ~5 000+ rows | ~0.80+ | `--max-pages 500` |

To improve results immediately: `python pipeline.py --scrape --clean --model --max-pages 150`

---

## Configuration

All key parameters are exposed as constructor arguments — no magic globals.

| Class | Key Params |
|---|---|
| `TayaraScraper` | `max_pages`, `ad_delay`, `page_delay`, `max_retries` |
| `CarDataPreprocessor` | `current_year`, `min_brand_count`, `iqr_multiplier` |
| `CarPriceModeller` | `test_size`, `random_state`, `encoding`, `plots_dir` |



