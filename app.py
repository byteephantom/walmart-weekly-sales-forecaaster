from pathlib import Path

import joblib
import pandas as pd
import streamlit as st
from sklearn.ensemble import RandomForestRegressor

ROOT = Path(__file__).parent
# Nov 2012 se Dec 2013 tak ke holiday weeks
HOLIDAYS = {pd.Timestamp(d): name for d, name in [
    ("2012-11-23", "thanksgiving"), ("2012-12-28", "christmas"),
    ("2013-02-08", "super_bowl"), ("2013-09-06", "labour_day"),
    ("2013-11-29", "thanksgiving"), ("2013-12-27", "christmas")]}
# 2013 mein Thanksgiving ek hafta khisakta hai, isliye 53 hafte purana base
SHIFT_53 = [pd.Timestamp("2013-11-22"), pd.Timestamp("2013-11-29")]
LONG_FEATURES = ["store", "holiday_flag", "month", "week", "weeks_to_christmas",
                 "holiday_name_christmas", "holiday_name_labour_day",
                 "holiday_name_super_bowl", "holiday_name_thanksgiving",
                 "lag_52", "store_avg_sales", "store_tier_code"]

st.set_page_config(page_title="Walmart Sales Forecaster", layout="wide")


def find_file(folder, name):
    path = ROOT / folder / name
    if not path.exists():  
        path = next(ROOT.rglob(name), None)
    if path is None:
        st.error(f"{name} nahi mili. Ise {folder} folder mein rakho.")
        st.stop()
    return path


@st.cache_data
def load_data():
    df = pd.read_pickle(find_file("data", "walmart_features.pkl"))
    df.columns = df.columns.str.lower().str.replace(" ", "_")
    df["store"] = df["store"].astype(int)
    df["holiday_flag"] = df["holiday_flag"].astype(int)
    df["store_tier"] = df["store_tier"].astype(str)
    df = df.sort_values(["store", "date"]).reset_index(drop=True)
    return df


@st.cache_resource
def load_model():
    return joblib.load(find_file("model", "walmart_model.pkl"))


def add_calendar(f):
    f["year"] = f["date"].dt.year
    f["month"] = f["date"].dt.month
    f["week"] = f["date"].dt.isocalendar().week.astype(int)
    xmas = pd.to_datetime(f["year"].astype(str) + "-12-25")
    next_xmas = pd.to_datetime((f["year"] + 1).astype(str) + "-12-25")
    xmas = xmas.where(f["date"] <= xmas, next_xmas)
    f["weeks_to_christmas"] = (xmas - f["date"]).dt.days // 7
    f["holiday_flag"] = f["date"].isin(HOLIDAYS).astype(int)
    for name in ["christmas", "labour_day", "super_bowl", "thanksgiving"]:
        f[f"holiday_name_{name}"] = (f["date"].map(HOLIDAYS) == name).astype(int)
    return f


def new_long_model(rows):
    model = RandomForestRegressor(n_estimators=300, min_samples_leaf=10,
                                  max_features=0.5, random_state=42, n_jobs=-1)
    model.fit(rows[LONG_FEATURES], rows["weekly_sales"] - rows["lag_52"],
              sample_weight=rows["holiday_flag"] * 4 + 1)
    return model


@st.cache_data
def check_long_model():
    """Aug-Oct 2012 ko chhupa ke long-range model aur baseline ka WMAE."""
    rows = load_data().dropna(subset=["lag_52"])
    train = rows[rows["date"] <= "2012-08-03"]
    test = rows[rows["date"] > "2012-08-03"]
    pred = test["lag_52"] + new_long_model(train).predict(test[LONG_FEATURES])
    weight = test["holiday_flag"] * 4 + 1

    def wmae(p):
        return ((test["weekly_sales"] - p).abs() * weight).sum() / weight.sum()

    return wmae(pred), wmae(test["lag_52"])


@st.cache_data
def make_forecast():
    df = load_data()
    art = load_model()
    long_model = new_long_model(df.dropna(subset=["lag_52"]))

    last = df["date"].max()
    dates = pd.date_range(last + pd.Timedelta(weeks=1), "2013-12-27", freq="7D")
    info = df.groupby("store")[["store_avg_sales", "store_tier_code", "store_tier"]].last()
    history = df.set_index(["store", "date"])
    sales = history["weekly_sales"].to_dict()  # forecast bhi isi mein judta jayega

    weeks = []
    for i, date in enumerate(dates, start=1):  # ek-ek hafta aage
        f = add_calendar(pd.DataFrame({"store": info.index, "date": date}))
        f = f.join(info, on="store")
        back = pd.Timedelta(weeks=53 if date in SHIFT_53 else 52)
        f["lag_52"] = [sales[(s, date - back)] for s in f["store"]]

        if i <= 4:  # short-term model: recent sales aur economic data
            then = date - pd.Timedelta(weeks=4)
            f["lag_4"] = [sales[(s, then)] for s in f["store"]]
            keys = pd.MultiIndex.from_arrays([f["store"], [then] * len(f)])
            for col in ["temperature_celsius", "fuel_price", "cpi", "unemployment"]:
                f[f"{col}_lag4"] = history[col].reindex(keys).values
            f["forecast"] = f["lag_52"] + art["model"].predict(f[art["features"]])
            f["forecast_type"] = "Short-term"
        else:  # long-range model: calendar aur pichhla saal
            f["forecast"] = f["lag_52"] + long_model.predict(f[LONG_FEATURES])
            f["forecast_type"] = ("Long-range" if date - back <= last
                                  else "Estimate on estimate")

        sales.update({(s, date): v for s, v in zip(f["store"], f["forecast"])})
        weeks.append(f)

    return pd.concat(weeks, ignore_index=True)


df = load_data()
fc = make_forecast()

st.title("Walmart weekly sales forecaster")
st.caption(f"45 stores. Actual data {df['date'].max():%d %b %Y} tak, "
           "forecast Dec 2013 tak.")

tab_fc, tab_plan, tab_dash, tab_about = st.tabs(
    ["Store forecast", "Stock planning", "Store performance", "Model"])

with tab_fc:
    c1, c2 = st.columns(2)
    store = c1.selectbox("Store", sorted(df["store"].unique()))
    week = c2.selectbox("Forecast week", sorted(fc["date"].unique()),
                        format_func=lambda d: f"{pd.Timestamp(d):%d %b %Y}")

    mine = fc[fc["store"] == store]
    row = mine[mine["date"] == week].iloc[0]
    past_sales = df[df["store"] == store]
    is_holiday = row["holiday_flag"] == 1

    st.subheader(f"Store {store}, week of {pd.Timestamp(week):%d %b %Y}")
    change = (row["forecast"] / row["lag_52"] - 1) * 100
    st.caption(f"Forecast type: {row['forecast_type']}")
    c1, c2, c3 = st.columns(3)
    c1.metric("Forecast weekly sales", f"${row['forecast']:,.0f}",
              f"{change:+.1f}% vs last year")
    c2.metric("Base (last year)", f"${row['lag_52']:,.0f}")
    c3.metric("Holiday week", HOLIDAYS.get(pd.Timestamp(week), "No").replace("_", " ").title())

    extra = st.slider("Safety stock (%)", 0, 40, 10 if is_holiday else 5,
                      key=f"buffer_{week}")
    c1, c2, c3 = st.columns(3)
    c1.metric("Stock target (sales value)", f"${row['forecast'] * (1 + extra / 100):,.0f}")
    c2.metric("Store average weekly sales", f"${past_sales['weekly_sales'].mean():,.0f}")
    c3.metric("Store tier", row["store_tier"])

    st.subheader("Sales trend and forecast")
    st.line_chart(pd.concat([
        past_sales.tail(52).set_index("date")["weekly_sales"].rename("Actual"),
        mine.set_index("date")["forecast"].rename("Forecast"),
        mine.set_index("date")["lag_52"].rename("Base (last year)"),
    ], axis=1))

    st.subheader("Monthly forecast")
    monthly = mine.groupby(mine["date"].dt.to_period("M"))["forecast"].agg(["count", "sum"])
    st.dataframe(pd.DataFrame({
        "Month": monthly.index.strftime("%b %Y"),
        "Weeks": monthly["count"],
        "Forecast ($)": monthly["sum"].round(0),
    }), hide_index=True)

    st.subheader("All forecast weeks")
    st.dataframe(pd.DataFrame({
        "Week": mine["date"].dt.strftime("%d %b %Y"),
        "Forecast ($)": mine["forecast"].round(0),
        "Base ($)": mine["lag_52"].round(0),
        "Type": mine["forecast_type"],
    }), hide_index=True)

    st.subheader("Recent actual sales")
    recent = past_sales.tail(4)
    st.dataframe(pd.DataFrame({
        "Week": recent["date"].dt.strftime("%d %b %Y"),
        "Sales ($)": recent["weekly_sales"].round(0),
    }), hide_index=True)

    if row["forecast_type"] == "Short-term":
        st.subheader("Economic factors used (4 weeks earlier)")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Temperature", f"{row['temperature_celsius_lag4']:.1f} °C")
        c2.metric("Fuel price", f"${row['fuel_price_lag4']:.2f}")
        c3.metric("CPI", f"{row['cpi_lag4']:.1f}")
        c4.metric("Unemployment", f"{row['unemployment_lag4']:.1f}%")

with tab_plan:
    c1, c2 = st.columns(2)
    normal = c1.slider("Safety stock, normal week (%)", 0, 30, 5)
    holiday = c2.slider("Safety stock, holiday week (%)", 0, 40, 10)

    week = st.selectbox("Week", sorted(fc["date"].unique()),
                        format_func=lambda d: f"{pd.Timestamp(d):%d %b %Y}")
    plan = fc[fc["date"] == week].copy()
    buffer = plan["holiday_flag"].map({0: normal, 1: holiday})
    plan["stock_target"] = plan["forecast"] * (1 + buffer / 100)
    plan["vs_last_year_%"] = (plan["forecast"] / plan["lag_52"] - 1) * 100

    table = plan[["store", "store_tier", "forecast", "stock_target", "vs_last_year_%"]]
    table = table.sort_values("forecast", ascending=False).round(1)
    st.dataframe(table, hide_index=True)
    st.caption("Stock target sales value ($) mein hai, units mein nahi.")
    st.download_button("Download plan (CSV)", table.to_csv(index=False),
                       f"stock_plan_{pd.Timestamp(week):%Y_%m_%d}.csv")

with tab_dash:
    tiers = st.multiselect("Store tier", ["High", "Medium", "Low"],
                           default=["High", "Medium", "Low"])
    view = df[df["store_tier"].isin(tiers)]
    if view.empty:
        st.info("Kam se kam ek tier chuno.")
    else:
        stats = view.groupby(["store", "store_tier"])["weekly_sales"].agg(
            ["sum", "mean", "std"]).reset_index()
        stats["variation_%"] = stats["std"] / stats["mean"] * 100
        lift = view.groupby(["store", "holiday_flag"])["weekly_sales"].mean().unstack()
        stats["holiday_lift_%"] = stats["store"].map((lift[1] / lift[0] - 1) * 100)

        c1, c2, c3 = st.columns(3)
        c1.metric("Total sales", f"${view['weekly_sales'].sum() / 1e9:,.2f} B")
        c2.metric("Avg weekly sales per store", f"${view['weekly_sales'].mean():,.0f}")
        c3.metric("Stores", view["store"].nunique())

        st.subheader("Total weekly sales")
        st.line_chart(view.groupby("date")["weekly_sales"].sum())

        st.subheader("Average weekly sales by store")
        st.bar_chart(stats.set_index("store")["mean"])

        st.subheader("Store scorecard")
        st.dataframe(stats.drop(columns="std").sort_values("sum", ascending=False)
                     .round(1), hide_index=True)

with tab_about:
    st.write("Forecast = pichhle saal ke usi hafte ki sale + Random Forest ka correction.")
    st.dataframe(pd.DataFrame({
        "Period": ["Aug to Oct 2012 (test)", "Nov to Dec 2011 (holiday backtest)"],
        "Model WMAE": [41281, 65277],
        "Baseline WMAE": [56385, 82357],
    }), hide_index=True)
    long_wmae, base_wmae = check_long_model()
    st.write(f"Long-range model, Aug to Oct 2012 check: WMAE {long_wmae:,.0f}, "
             f"baseline {base_wmae:,.0f}. Ye sirf 12 hafton ki check hai, "
             "2013 ki accuracy isse pata nahi chalti.")
    st.write("Limitations: discount data nahi hai, holiday history sirf 2 saal ki hai, "
             "aur naye store (1 saal se kam data) ka forecast nahi ho sakta.")