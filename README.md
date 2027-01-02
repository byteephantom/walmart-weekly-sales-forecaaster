# Walmart Weekly Sales Forecaster

## Problem

A retail chain has to plan stock for every store, every week. Wrong demand estimates lead to stockouts or extra inventory. Holiday weeks matter most, so errors in them are weighted 5 times higher.

**Primary metric:** WMAE (weighted mean absolute error), holiday weight = 5, normal weight = 1.

## Dataset

- **Source:** [Walmart Dataset (Kaggle)](https://www.kaggle.com/datasets/yasserh/walmart-dataset)
- **Size:** 6,435 rows, 45 stores, from February 5, 2010, to October 26, 2012.
- **Frequency:** Weekly (every Friday).

| Column       | Description                                 |
| ------------ | ------------------------------------------- |
| Store        | Store number (1 to 45)                      |
| Date         | Date of the week                            |
| Weekly_Sales | Total sales for that week (target variable) |
| Holiday_Flag | 1 = Holiday week, 0 = Non-holiday week      |
| Temperature  | Temperature in Fahrenheit                   |
| Fuel_Price   | Fuel price                                  |
| CPI          | Consumer Price Index                        |
| Unemployment | Unemployment rate                           |

## Key findings

- Total sales show no clear long-term trend, but a strong yearly pattern.
- Thanksgiving weeks average about 41% higher sales than non-holiday weeks.
- Christmas sales peak one week **before** the flagged holiday week.
- The top store (20) sells about 8 times more per week than the lowest (33).
- External factors have a very weak linear relation with sales.
- The same week of last year is a strong predictor (average autocorrelation 0.83).

## Approach

1. Data cleaning and outlier check (genuine values were kept)
2. Exploratory data analysis
3. Feature engineering: date and holiday features, lags, store average and tier
4. Time-based split (no random split)
5. Model comparison and tuning with `TimeSeriesSplit`
6. Holiday-season backtest
7. Streamlit app

### Final model

A Random Forest that predicts the **difference from last year's sales**:

```
forecast = sales in the same week last year + Random Forest correction
```

Settings: 300 trees, `min_samples_leaf=10`, `max_features=0.5`. Rolling features were dropped.

## Results

### Test set (10 Aug to 26 Oct 2012)

| Model                         |       WMAE |        MAE |       RMSE |        R² |
| ----------------------------- | ---------: | ---------: | ---------: | --------: |
| Baseline (last year)          |     56,385 |     53,769 |     85,366 |     0.974 |
| Linear Regression (single)    |     52,313 |     50,052 |     83,276 |     0.975 |
| Linear Regression (multiple)  |     55,666 |     54,605 |     81,814 |     0.976 |
| Ridge                         |     55,702 |     54,667 |     81,871 |     0.976 |
| Random Forest                 |     41,638 |     40,482 |     64,547 |     0.985 |
| XGBoost                       |     42,809 |     41,409 |     61,166 |     0.987 |
| Random Forest (tuned, direct) |     39,691 |     38,512 |     57,164 |     0.988 |
| **Final model**               | **41,281** | **40,731** | **67,094** | **0.984** |

### Holiday backtest (Nov to Dec 2011)

| Model                        |       WMAE |
| ---------------------------- | ---------: |
| Baseline (last year)         |     82,357 |
| Direct Random Forest (tuned) |    181,344 |
| **Final model**              | **65,277** |

The tuned direct Random Forest is slightly better on the test set, but fails in the holiday season. The final model beats the baseline in both periods (26.8% and 20.7% lower WMAE).\

## App

- **Store forecast:** pick a store and a week (Nov 2012 to Dec 2013)
- **Stock planning:** safety stock settings and CSV download
- **Store performance:** tiers, trends, sales variation and holiday lift
- **Model:** method, scores and limitations

| Forecast type        | Period               | Reliability                               |
| -------------------- | -------------------- | ----------------------------------------- |
| Short-term           | First 4 weeks        | Highest (final model)                     |
| Long-range           | Up to about Oct 2013 | Low (separate model without recent sales) |
| Estimate on estimate | Rest of 2013         | Lowest (built on earlier forecasts)       |

## Project Structure

```
├── data/                          # raw, cleaned and feature files
├── model/                         # walmart_model.pkl
├── notebooks/
│   ├── data_understanding_cleaning.ipynb
│   ├── EDA.ipynb
│   ├── Feature_Engineering.ipynb
│   ├── SQL_Analysis.ipynb
│   ├── modelling.ipynb
│   └── forecast.ipynb
├── business_understanding.ipynb
├── app.py
├── requirements.txt
└── README.md
```

## Limitations

- The dataset has no discount or markdown data, so the effect of discounts is not analysed.
- There are only two Nov–Dec seasons, so holiday forecasts are less reliable.
- The final model shows some overfitting (training WMAE 31,197 vs validation 54,355) and tends to under-predict in validation, so keep safety stock.
- Store averages and tiers use all data before 10 Aug 2012, so validation scores may be slightly optimistic.
- Forecasts for 2013 are rough estimates and cannot be checked against actual sales.
- A store needs at least one year of history to be forecast.
- Staffing is not modelled, as there is no staff data.

## Tools and Technologies

Python, Pandas, NumPy, Matplotlib, Seaborn, Scikit-learn, Statsmodels, Streamlit.

## Author

## Author

**Ayush** · [GitHub](https://github.com/byteephantom) · [LinkedIn](https://linkedin.com/in/ayushk24)
