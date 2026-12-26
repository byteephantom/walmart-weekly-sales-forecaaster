# Walmart Weekly Sales Forecaster

## Overview

A retail chain needs to plan **stock** and **staff** for each store every week. In this project, we aim to **forecast weekly sales** using calendar and economic data, group stores into **performance tiers**, and build a **sales forecasting tool** and a **store performance dashboard**.

## Dataset

- **Source:** [Walmart Dataset (Kaggle)](https://www.kaggle.com/datasets/yasserh/walmart-dataset)
- **Size:** 6,435 rows, 45 stores, from February 5, 2010, to October 26, 2012.
- **Frequency:** Weekly (every Friday).

| Column | Description |
|---|---|
| Store | Store number (1 to 45) |
| Date | Date of the week |
| Weekly_Sales | Total sales for that week (target variable) |
| Holiday_Flag | 1 = Holiday week, 0 = Non-holiday week |
| Temperature | Temperature in Fahrenheit |
| Fuel_Price | Fuel price |
| CPI | Consumer Price Index |
| Unemployment | Unemployment rate |

## Project Structure

```text
walmart_weekly_sales_forecaster/
├── data/
│   └── Walmart.csv
│   └── cleaned.csv
│   └── cleaned.pkl
├── notebooks/
├── .gitignore
└── README.md
```

## Roadmap

| # | Notebook | Status |
|---|---|---|
| 01 | Business Understanding | Completed |
| 02 | Data Cleaning | Completed |
| 03 | EDA | Completed |
| 04 | SQL Analysis | In progress |

## Data Cleaning Findings (So Far)

- No missing values found.
- No duplicate rows found.
- No invalid (zero or negative) values found in Sales, CPI, Fuel Price, or Unemployment.
- Converted `Date` to datetime format.
- Converted `Temperature` from Fahrenheit to Celsius.
- Created a `Holiday_Name` column to identify major holidays:
  - Super Bowl
  - Labour Day
  - Thanksgiving
  - Christmas
- Verified that the new holiday information matches the original `Holiday_Flag`.

## Tools and Technologies

Python, Pandas, NumPy, Matplotlib, Seaborn, Scikit-learn, Statsmodels, Streamlit.

## Author

Ayush Kumar
