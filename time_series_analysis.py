# ============================================================
# Time-Series Properties of Stock Returns
# VCU - Advanced Financial Analytics (FIRE 691) - Week 2
# Author: Rohith Ravindra Reddy
# Models: ARIMA, SARIMA, Holt-Winters | OOS R2 Goyal-Welch
# ============================================================
import pandas as pd, numpy as np, matplotlib.pyplot as plt
import statsmodels.api as sm
from statsmodels.tsa.stattools import acf, pacf
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.statespace.sarimax import SARIMAX
import warnings; warnings.filterwarnings('ignore')
from google.colab import drive
drive.mount('/content/drive')
PATH = '/content/drive/MyDrive/FINANCIAL ANALYTICS Colab Notebooks/'

# ── LOAD DATA ────────────────────────────────────────────────
monthly = pd.read_csv(PATH+'crsp_monthly_vwret_dp.csv')
monthly.columns = monthly.columns.str.lower()
ret_col = 'exret' if 'exret' in monthly.columns else 'vwretd'
dp_col  = 'dp'
monthly = monthly.dropna(subset=[ret_col]).copy()
ret = monthly[ret_col].values
print(f"Monthly observations: {len(ret):,}")

# ── Q1: ACF / PACF ANALYSIS ──────────────────────────────────
fig, axes = plt.subplots(1,2,figsize=(14,5))
acf_vals  = acf(ret, nlags=24)
pacf_vals = pacf(ret, nlags=24)
axes[0].stem(acf_vals,  linefmt='navy',  markerfmt='o', basefmt='k'); axes[0].set_title('ACF - Monthly Returns')
axes[1].stem(pacf_vals, linefmt='crimson',markerfmt='o', basefmt='k'); axes[1].set_title('PACF - Monthly Returns')
plt.tight_layout(); plt.savefig(PATH+'acf_pacf.png',dpi=150); plt.show()
print("ACF/PACF: Returns show near-zero autocorrelation - consistent with weak-form efficiency.")

# ── Q2: ARIMA MODEL ──────────────────────────────────────────
from pmdarima import auto_arima
print("\nFitting ARIMA (auto selection)...")
arima_model = auto_arima(ret, seasonal=False, trace=True, error_action='ignore',
                          suppress_warnings=True, stepwise=True)
print(arima_model.summary())

# Manual ARIMA(1,0,1) for comparison
m101 = ARIMA(ret, order=(1,0,1)).fit()
print(f"\nARIMA(1,0,1): AIC={m101.aic:.2f}, BIC={m101.bic:.2f}")

# ── Q3: SARIMA MODEL ──────────────────────────────────────────
sarima = SARIMAX(ret, order=(1,0,1), seasonal_order=(1,0,1,12)).fit(disp=False)
print(f"SARIMA(1,0,1)(1,0,1)[12]: AIC={sarima.aic:.2f}")

# ── Q4: HOLT-WINTERS ──────────────────────────────────────────
hw = ExponentialSmoothing(ret, trend='add', seasonal='add', seasonal_periods=12).fit()
print(f"Holt-Winters: SSE={hw.sse:.6f}")

# ── Q5: OOS R2 COMPARISON (Goyal-Welch extended) ──────────────
# Compare d/p ratio predictor vs historical mean benchmark
split = int(len(monthly)*0.6)
train_df = monthly.iloc[:split]
test_df  = monthly.iloc[split:]

predictors = [dp_col] + [c for c in monthly.columns if c not in [ret_col,'date','yyyymm'] and c!= dp_col]
oos_r2 = {}
bench_mean = train_df[ret_col].mean()

for pred in predictors[:10]:  # top 10 predictors
    try:
        train_x = sm.add_constant(train_df[pred].dropna())
        train_y = train_df.loc[train_x.index, ret_col]
        mod = sm.OLS(train_y, train_x).fit()
        test_x = sm.add_constant(test_df[pred].dropna())
        test_y = test_df.loc[test_x.index, ret_col]
        pred_y = mod.predict(test_x)
        ss_res = ((test_y-pred_y)**2).sum()
        ss_tot = ((test_y-bench_mean)**2).sum()
        oos_r2[pred] = (1-ss_res/ss_tot)*100
    except: pass

print("\n=== OOS R2 by Predictor ===")
for p,r in sorted(oos_r2.items(),key=lambda x:-x[1]):
    print(f"  {p:20s}: {r:.3f}%")
