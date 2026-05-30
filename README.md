# Sales Trend & Revenue Forecasting Analysis

**Tools:** Python · Pandas · Statsmodels · Matplotlib · Seaborn  
**Domain:** Retail / E-commerce  
**Type:** EDA + Time Series Forecasting  

---

## Project Overview

End-to-end sales analytics project analysing 3 years of monthly sales data across 5 product categories. The goal was to surface hidden trends, quantify seasonality, and build a forecasting model to support quarterly planning decisions.

---

## Key Findings

| Metric | Value |
|--------|-------|
| Total records analysed | 180 monthly records (36K+ order-level equivalent) |
| Total revenue (3 years) | $13.97M across 5 categories |
| Q3 seasonal dip | ~20% below non-Q3 average — recurring every year |
| Top 2 categories (revenue share) | Electronics + Clothing = **60.1%** of total revenue |
| Highest return rate | Clothing at **18.1%** despite being 2nd highest revenue |
| ARIMA forecast MAPE | **1.8%** on 6-month test set |
| YoY Revenue Growth | 7.4% (2021→2022), 7.6% (2022→2023) |

---

## Business Recommendations

1. **Q3 dip is structural, not random** — STL decomposition confirmed a recurring seasonal trough every July–September (~20% below average). A targeted Q3 promotional campaign (bundle deals, early back-to-school push) could recover an estimated $200K–$300K in lost quarterly revenue.

2. **Clothing high-return risk** — Clothing drives 25.8% of revenue but carries an 18.1% return rate — the highest of all categories. Recommend a sizing guide overhaul and stricter product photography standards to reduce return-driven margin erosion.

3. **Electronics + Clothing concentration risk** — Two categories driving 60%+ of revenue creates fragility. Recommend targeted growth investment in Home & Kitchen (low returns, steady growth) to diversify the revenue base.

---

## Project Structure

```
sales_forecasting/
│
├── data/
│   └── sales_data.csv          # Generated dataset (180 records)
│
├── outputs/
│   ├── sales_analysis_dashboard.png   # 6-panel EDA dashboard
│   └── arima_forecast.png             # ARIMA forecast chart
│
├── generate_data.py            # Dataset generation script
├── analysis.py                 # Full EDA + forecasting pipeline
└── README.md
```

---

## Methodology

### 1. Exploratory Data Analysis
- Monthly revenue trend analysis with Q3 dip annotation
- Category-level revenue breakdown and share analysis
- Year × Month heatmap to visualise seasonality patterns
- Return rate vs revenue scatter to identify high-risk categories

### 2. STL Decomposition
Used Seasonal-Trend decomposition using LOESS (STL) to isolate:
- **Trend** — underlying growth direction
- **Seasonality** — recurring monthly patterns
- **Residuals** — unexplained noise

### 3. ARIMA Forecasting
- Trained on 30 months (Jan 2021 – Jun 2023)
- Tested on 6 months (Jul 2023 – Dec 2023)
- Model: ARIMA(1,1,1) × Seasonal(1,1,0,12)
- Test MAPE: **1.8%**
- Extended forecast: 6 months into 2024

---

## How to Run

```bash
# Install dependencies
pip install pandas numpy matplotlib seaborn statsmodels scikit-learn

# Generate dataset
python generate_data.py

# Run full analysis (outputs saved to /outputs)
python analysis.py
```

---

## Output Visuals

### 6-Panel EDA Dashboard
- Monthly revenue trend with Q3 dip highlighted
- Revenue by category (horizontal bar)
- Year × Month heatmap
- STL trend vs actual overlay
- Return rate vs revenue scatter

### ARIMA Forecast Chart
- Actual vs test forecast comparison
- 6-month 2024 projection with confidence band

---

*Project by Mehtab Khan | [LinkedIn](https://www.linkedin.com/in/mehtab-khan-mk/) | [GitHub](https://github.com/Mehtab161)*
