# Time-Series Properties of Stock Returns
## VCU – Advanced Financial Analytics (FIRE 691) | Week 2 Assignment

Comprehensive analysis of **time-series properties of stock returns**: autocorrelation structure, volatility clustering, ARIMA/SARIMA forecasting models, and out-of-sample predictive performance on CRSP data.

---

## Overview

This project examines whether stock returns exhibit predictable time-series patterns and quantifies how well statistical models can forecast future returns. Analysis spans two questions:

- **Q1** — Time-series return characteristics and predictability using CRSP monthly NFLX and market data
- **Q2** — Out-of-sample R² evaluation across multiple predictors (Goyal-Welch extended framework)

---

## Data

| Dataset | Coverage | Key Variables |
|---------|----------|--------------|
| NFLX monthly returns | Multi-year daily/monthly | DlyRet, MthRet |
| FF3 monthly factors | 1962–2025 | Mkt-RF, SMB, HML, RF |
| CRSP VW monthly | 1927–2024 | Market return, d/p ratio |

---

## Analysis

### Q1 — Return Characteristics
- Autocorrelation function (ACF) and PACF plots
- Rolling volatility estimation
- ARIMA model identification and fitting
- SARIMA with seasonal components
- Holt-Winters triple exponential smoothing
- Rolling beta vs. Fama-French factors

### Q2 — Out-of-Sample R² (Goyal-Welch Extended)
- Compared 10+ predictors vs. historical mean benchmark
- Evaluated both 1927-2004 and 1927-2024 samples
- Annual and monthly frequency analysis
- Combined predictor construction

---

## Key Results

- **ARIMA/SARIMA models**: best specification identified via AIC/BIC grid search
- **Holt-Winters**: outperformed ARIMA on stocks with seasonal patterns
- **OOS R²**: positive for combined predictor at annual frequency; near-zero at monthly — consistent with Week 1 findings that predictability is a long-horizon phenomenon
- Rolling beta vs. Fama-French shows significant time-variation in factor exposures

---

## Output Files

```
FA_Week02_Time Series Return Characteristics and Predictability Q1.ipynb
FA_Week02_Time Series Return Characteristics Q2.ipynb
W2_Q2_FullSummaryTable.csv
W2_Q2_CombinedPredictor_All.csv
W2_Q2_Figures/
  ├── CombinedPredictor_Monthly_OOSR2.png
  ├── Heatmap_Monthly_Annual_Unc_Both_1927_2024.png
  ├── Annual_1927_2024_Both_bar.png
  └── ...12 additional figures
```

---

## Tech Stack

`Python` `pandas` `statsmodels` `pmdarima` `matplotlib` `Google Colab` `WRDS/CRSP`

---

*Virginia Commonwealth University · MS Business (Financial Analytics) · FIRE 691*
