# Walmart Weekly Sales: EDA and 12-Week Forecast

Exploratory analysis and a per-store 12-week sales forecast for 45 Walmart stores, built in Python (Google Colab).

The forecast is a 50/50 blend of a seasonal naive baseline and an XGBoost model, validated on two 12-week windows with no future data in training. Expected error is about 5% WAPE.

## Problem

Capstone problem statement: a retail chain struggles to match inventory to demand.

- **Part 1 (analysis):** data quality, outliers, and six questions (unemployment, seasonality, temperature, CPI, best stores, worst stores).
- **Part 2 (prediction):** forecast sales for each store for the next 12 weeks.

## Data

`Walmart DataSet.csv`: 6,435 rows, 45 stores, one row per store per week, 5-Feb-2010 to 26-Oct-2012. No missing values and no gaps between weeks.

| Column | Meaning |
|---|---|
| Store | Store number |
| Date | Week of sales (dd-mm-yyyy) |
| Weekly_Sales | Sales for that store that week |
| Holiday_Flag | 1 if a holiday week |
| Temperature | Temperature that week (Fahrenheit) |
| Fuel_Price | Regional fuel cost |
| CPI | Consumer Price Index |
| Unemployment | Unemployment rate |

## EDA findings

| Question | Finding |
|---|---|
| Data quality | No missing values. 300 sales outliers (IQR rule per store), 85% of them in Nov-Dec and 93% above the store median. They are real holiday demand, so they were kept. |
| 1a Unemployment | Significant in 19 of 45 stores (14 negative, 5 positive). Strongest in small stores 38 and 44 (r about -0.78). Inconsistent across stores, and correlation does not establish cause. |
| 1b Seasonality | Clear Nov-Dec peak that repeats yearly (week 51 index 1.61, week 47 index 1.38). January is lowest. Holiday_Flag misses the biggest pre-Christmas week. |
| 1c Temperature | Weak (pooled r = -0.079). The negative sign comes from the Nov-Dec peak. After removing it, r = +0.161. |
| 1d CPI | Per-store r ranges from -0.92 to +0.81. Median r between CPI and time is 0.974, so it mostly reflects each store's time trend. |
| 1e / 1f Stores | Best: Store 20 (2.11M per week). Worst: Store 33 (0.26M per week). Gap: 8.1x. |

Per-store correlations were used throughout, because pooling all stores mixes store size with the effect being measured.

## Forecasting approach

**Target:** sales index = Weekly_Sales / the store's mean over training rows. This stops large stores dominating training. Predictions are multiplied back by the store mean.

**Features:** Store, week of year, month, Holiday_Flag, and `lag_52_index` (sales 52 weeks earlier, scaled the same way). Only information known 12 weeks ahead is used. Temperature, CPI, unemployment and fuel price are excluded, because their future values are unknown and the EDA showed they are weak or a time trend.

**Validation:** two 12-week windows, each trained only on data before the window.

- `calm_2012`: Aug to Oct 2012.
- `holiday_2011`: Nov 2011 to Jan 2012, the same season as the real forecast period.

**Metrics:** MAE, MAPE (every store counts equally) and WAPE (total error / total sales).

| Model | calm_2012 WAPE | holiday_2011 WAPE |
|---|---|---|
| Seasonal naive (sales 52 weeks earlier) | 5.13% | 5.65% |
| XGBoost (no lag) | 6.01% | 5.66% |
| XGBoost + lag_52 | 4.30% | 5.75% |
| **Blend 50/50 (final)** | 4.51% | **5.41%** |

- XGBoost alone lost to the baseline until `lag_52` gave it each store's own last-year value.
- The blend was chosen because it is best on the window closest to the real forecast period and is never the worst on either window.
- The blend weight was fixed at 0.5, not tuned on the validation windows.

## Forecast: 2-Nov-2012 to 18-Jan-2013

- Total over 45 stores: 627.0M, almost the same as the same weeks last year (627.4M).
- Peak: week of 21-Dec-2012 (76.5M). Thanksgiving week of 23-Nov: 66.7M. Week after Christmas: 45.0M. January: 42M to 45M.
- Output: `walmart_forecast_next_12_weeks.csv` (per store, per week).

## Limitations

- Assumes the 2012 season repeats the level and shape of 2011. No growth trend is modelled.
- Christmas falls on a different weekday each year, so sales may shift between the weeks of 21-Dec and 28-Dec, which a 52-week lag cannot capture.
- Future Holiday_Flag values are copied from 52 weeks earlier.
- About 2.7 years of data (two Christmases) and two validation windows, so differences of 1 to 2% between models are ties, not rankings.
- No error can be computed on the future forecast itself. The 5% figure is a validation estimate.

## How to run

1. Open the notebook in Google Colab.
2. Put `Walmart DataSet.csv` in a Drive folder and set `DATA_PATH` in the first code cell.
3. Run all cells in order. Later cells reuse variables from earlier ones.

**Requirements:** pandas, numpy, matplotlib, scipy, xgboost (all preinstalled in Colab).

## Files

- `walmart_forecasting.ipynb`: full analysis, validation and forecast.
- `Walmart DataSet.csv`: input data.
- `walmart_forecast_next_12_weeks.csv`: final forecast.