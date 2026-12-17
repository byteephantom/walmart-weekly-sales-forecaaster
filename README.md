# Walmart Weekly Sales Forecaster

## Overview
Ek retail chain ko har store ke liye har week **stock** aur **staff** plan karna padta hai. Is project mein hum calendar aur economic data se **weekly sales forecast** karte hain, stores ko **performance tiers** mein group karte hain, aur ek **forecast tool** aur **store-performance dashboard** banate hain.

## Dataset
- **Source:** [Walmart Dataset (Kaggle)](https://www.kaggle.com/datasets/yasserh/walmart-dataset)
- **Size:** 6,435 rows, 45 stores, 5 Feb 2010 se 26 Oct 2012 tak
- **Frequency:** Weekly (har Friday)

| Column | Meaning |
|---|---|
| Store | Store number (1 se 45) |
| Date | Week ki date |
| Weekly_Sales | Us hafte ki sales (target) |
| Holiday_Flag | 1 = holiday week |
| Temperature | Temperature (Fahrenheit) |
| Fuel_Price | Fuel ka rate |
| CPI | Consumer Price Index (mehngai) |
| Unemployment | Berozgaari ki dar |

## Project Structure
```
walmart_weekly_sales_forecaster/
├── data/
│   ├── raw/            # original Walmart.csv
│   └── processed/      # cleaned data
├── notebooks/          # saare notebooks (01 se 11)
├── app/                # forecast tool
├── dashboard/          # dashboard files / screenshots
├── .gitignore
└── README.md
```

## Roadmap
| # | Notebook | Status |
|---|---|---|
| 01 | Business Understanding | Done |
| 02 | Data Cleaning | In Progress |
| 03 | EDA + Business Analysis | Pending |
| 04 | Feature Engineering | Pending |
| 05 | Hypothesis Testing | Pending |
| 06 | Baseline Forecasting | Pending |
| 07 | Statistical Forecasting | Pending |
| 08 | ML Forecasting | Pending |
| 09 | Model Evaluation | Pending |
| 10 | Store Segmentation | Pending |
| 11 | Forecast Tool + Dashboard | Pending |

## Data Cleaning Findings (so far)
- Koi **missing value** nahi hai.
- Koi **duplicate row** nahi hai.
- Sales, CPI, Fuel Price aur Unemployment mein koi **invalid (zero/negative) value** nahi hai.
- `Date` ko datetime banaya aur `Temperature` ko Celsius mein bhi convert kiya.
- `Holiday_Name` column banaya (Super Bowl, Labour Day, Thanksgiving, Christmas) aur check kiya ki original `Holiday_Flag` se **bilkul match** karta hai.

## Tools Used
Python, Pandas, NumPy, Matplotlib/Seaborn, Scikit-learn, Statsmodels, Streamlit

## How to Run
1. Repo clone karo
2. `pip install -r requirements.txt`
3. `data/raw/` mein `Walmart.csv` rakho
4. `notebooks/` ke notebooks order mein run karo

## Author
Ayush