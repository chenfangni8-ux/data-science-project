# House Price Prediction in King County, USA

An individual final project completed for CISC7204 (Data Analysis with Python), adapted into a GitHub data-science portfolio project.

## Research Question

**How accurately can we estimate the market price of a house in King County (Seattle area) from its features, and how much do model complexity and regularisation improve the estimate?**

Sub-questions: (1) Which single feature is most strongly related to price? (2) Does a multi-variable model beat a single-feature model? (3) Do a polynomial pipeline and Ridge regularisation improve generalisation to unseen houses?

## Dataset Source and Usage Permissions

- **Source:** IBM Skills Network / Kaggle *House Sales in King County*, the course-modified `kc_house_data_NaN.csv`.
  - Original Kaggle dataset: <https://www.kaggle.com/harlfoxem/housesalesprediction>
  - Course copy: <https://cf-courses-data.s3.us.cloud-object-storage.appdomain.cloud/IBMDeveloperSkillsNetwork-DA0101EN-SkillsNetwork/labs/FinalModule_Coursera/data/kc_house_data_NaN.csv>
- 21,613 house sales from May 2014 to May 2015; 21 features including `price`, `bedrooms`, `bathrooms`, `sqft_living`, `sqft_above`, `grade`, `lat`/`long`.
- A downloaded copy is included in `data/` so the notebook runs offline. The data are public course material used for educational, non-commercial work. No personal or restricted data are included.

## Methods and Tools

A five-module workflow (see `notebooks/king_county_house_price_final_project.ipynb`):

1. **Import** — load the CSV with pandas and inspect column types and descriptive statistics.
2. **Data wrangling** — drop `id` and `Unnamed: 0`; replace 13 missing `bedrooms` and 10 missing `bathrooms` values with the column means.
3. **Exploratory analysis** — count house prices by floor number, compare price outliers by waterfront view, and measure each feature's correlation with price.
4. **Model development** — fit linear regression on `long` (R² ≈ 0.0005), on `sqft_living` (R² ≈ 0.493), on 11 features (R² ≈ 0.658), and a standardised polynomial pipeline (R² ≈ 0.751).
5. **Model evaluation and refinement** — 85/15 train-test split; Ridge (α = 0.1) gives test R² ≈ 0.648; second-order polynomial features with Ridge give test R² ≈ 0.700.

Toolchain: Python 3, pandas, NumPy, Matplotlib, Seaborn and scikit-learn (LinearRegression, Ridge, Pipeline, StandardScaler, PolynomialFeatures, cross-validation).

## Key Findings

1. `sqft_living` is by far the strongest single predictor of price (R² ≈ 0.493), while `long` alone explains essentially nothing (R² ≈ 0.0005) — feature choice matters more than model choice at this stage.
2. Adding 10 more features raises R² to ≈ 0.658, and a standardised second-order polynomial pipeline reaches ≈ 0.751 in-sample.
3. On unseen data, the second-order polynomial Ridge model (test R² ≈ 0.700) clearly beats plain Ridge (≈ 0.648), showing that the polynomial terms generalise rather than simply overfit.
4. Waterfront houses show a wider price distribution and more high-price outliers; `sqft_above` has a strong positive linear relationship with price.

![Sqft above vs price](images/sqft_above_vs_price.png)

![Price by waterfront view](images/price_by_waterfront.png)

![Correlation heatmap of top features](images/correlation_heatmap.png)

## Limitation

The polynomial model scores lower on the held-out set than in-sample, which indicates some remaining overfitting. Location, grade and living area dominate, but the data cover only King County sales from May 2014 to May 2015, so the model is not a general valuation tool for other regions or time periods. Missing bedroom and bathroom values were mean-imputed, which can attenuate their true effect.
Following peer feedback, the in-sample versus test R² gap is now explained as remaining overfitting, and all figures include labelled axes and units.

## Instructions for Running the Analysis

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Open the notebook (the CSV is already in ./data/)
jupyter notebook
#   notebooks/king_county_house_price_final_project.ipynb
```

The notebook loads `data/kc_house_data_NaN.csv`. The two extra charts in `images/` were regenerated from the same public dataset with the installed environment.

## Repository Structure

```
data-science-project/
├── README.md
├── requirements.txt
├── notebooks/
│   └── king_county_house_price_final_project.ipynb
├── data/
│   └── kc_house_data_NaN.csv
└── images/
    ├── sqft_above_vs_price.png
    ├── price_by_waterfront.png
    └── correlation_heatmap.png
```

## Responsible Sharing

No passwords, API keys, personal data or restricted datasets are exposed. The dataset is public course material; all results are reproducible from the included notebook and CSV.
