# ============================================================
# STOCKSENSE - STOCK TREND PREDICTION APPLICATION
# ============================================================

from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf


# ============================================================
# 1. PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="StockSense",
    page_icon="📈",
    layout="wide"
)


# ============================================================
# 2. LOAD TRAINED XGBOOST MODEL
# ============================================================

MODEL_PATH = Path(__file__).with_name("stocksense_xgboost_model.pkl")

try:
    model = joblib.load(MODEL_PATH)
except Exception as exc:
    st.error(f"Unable to load trained model: {exc}")
    st.stop()


# ============================================================
# 3. DASHBOARD HEADER
# ============================================================

st.title("📈 StockSense")
st.subheader("Stock Trend Prediction Dashboard")

st.markdown(
    """
    Analyze historical stock prices, technical indicators,
    and experimental next-day stock direction predictions.
    """
)

st.info(
    "Educational project only. Predictions are experimental "
    "and are not guaranteed trading signals."
)


# ============================================================
# 4. DOWNLOAD STOCK MARKET DATA
# ============================================================

@st.cache_data(ttl=3600)
def load_stock_data():
    data = yf.download(
        "RELIANCE.NS",
        period="5y",
        interval="1d",
        auto_adjust=True,
        progress=False
    )

    # Handle Yahoo Finance MultiIndex columns.
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)

    return data


df = load_stock_data()

if df.empty:
    st.error("Unable to download stock data. Please try again later.")
    st.stop()

if len(df) < 2:
    st.error("Not enough stock data to calculate the daily change.")
    st.stop()

st.success("Stock data downloaded successfully!")


# ============================================================
# 5. STOCK INFORMATION
# ============================================================

st.header("Reliance Industries Stock Overview")

latest_price = float(df["Close"].iloc[-1])
previous_price = float(df["Close"].iloc[-2])
price_change = latest_price - previous_price
percentage_change = (price_change / previous_price) * 100

col1, col2, col3 = st.columns(3)

col1.metric("Latest Closing Price", f"₹{latest_price:.2f}")
col2.metric(
    "Daily Change",
    f"₹{price_change:.2f}",
    f"{percentage_change:.2f}%"
)
col3.metric("Trading Volume", f"{int(df['Volume'].iloc[-1]):,}")


# ============================================================
# 6. HISTORICAL STOCK PRICE CHART
# ============================================================

st.subheader("Historical Closing Price")
st.line_chart(df["Close"])


# ============================================================
# 7. FEATURE ENGINEERING
# ============================================================

df["Daily_Return"] = df["Close"].pct_change() * 100

df["SMA_20"] = df["Close"].rolling(window=20).mean()
df["SMA_50"] = df["Close"].rolling(window=50).mean()

df["EMA_20"] = df["Close"].ewm(
    span=20,
    adjust=False
).mean()

df["EMA_50"] = df["Close"].ewm(
    span=50,
    adjust=False
).mean()


# ============================================================
# 8. RSI CALCULATION
# ============================================================

delta = df["Close"].diff()
gain = delta.clip(lower=0)
loss = -delta.clip(upper=0)

avg_gain = gain.ewm(
    alpha=1 / 14,
    min_periods=14,
    adjust=False
).mean()

avg_loss = loss.ewm(
    alpha=1 / 14,
    min_periods=14,
    adjust=False
).mean()

rs = avg_gain / avg_loss
df["RSI_14"] = 100 - (100 / (1 + rs))


# ============================================================
# 9. MOMENTUM CALCULATION
# ============================================================

df["Momentum_5"] = df["Close"].pct_change(periods=5) * 100
df["Momentum_10"] = df["Close"].pct_change(periods=10) * 100


# ============================================================
# 10. TECHNICAL INDICATOR DISPLAY
# ============================================================

st.header("Technical Indicators")

latest_sma = df["SMA_20"].iloc[-1]
latest_ema = df["EMA_20"].iloc[-1]
latest_rsi = df["RSI_14"].iloc[-1]

col1, col2, col3 = st.columns(3)

col1.metric("SMA 20", f"₹{latest_sma:.2f}")
col2.metric("EMA 20", f"₹{latest_ema:.2f}")
col3.metric("RSI 14", f"{latest_rsi:.2f}")


# ============================================================
# 11. MOVING AVERAGE CHART
# ============================================================

st.subheader("Stock Price with Moving Averages")
st.line_chart(df[["Close", "SMA_20", "EMA_20"]])


# ============================================================
# 12. RSI CHART
# ============================================================

st.subheader("Relative Strength Index")

fig, ax = plt.subplots(figsize=(12, 4))
ax.plot(df.index, df["RSI_14"], label="RSI 14")
ax.axhline(70, linestyle="--", label="Overbought Level")
ax.axhline(30, linestyle="--", label="Oversold Level")
ax.set_title("Reliance Industries RSI")
ax.set_xlabel("Date")
ax.set_ylabel("RSI Value")
ax.legend()
ax.grid(True)
plt.tight_layout()

st.pyplot(fig)
plt.close(fig)


# ============================================================
# 13. PREPARE MODEL INPUT FEATURES
# ============================================================

feature_columns = [
    "Open",
    "High",
    "Low",
    "Close",
    "Volume",
    "Daily_Return",
    "SMA_20",
    "SMA_50",
    "EMA_20",
    "EMA_50",
    "RSI_14",
    "Momentum_5",
    "Momentum_10"
]

model_data = df.copy()
model_data = model_data.replace([np.inf, -np.inf], np.nan)
model_data = model_data.dropna(subset=feature_columns)

if model_data.empty:
    st.error("Insufficient data to generate a prediction.")
    st.stop()

latest_features = model_data[feature_columns].iloc[[-1]]


# ============================================================
# 14. XGBOOST PREDICTION
# ============================================================

st.header("Next-Day Stock Direction Prediction")

if st.button("Predict Next-Day Direction", type="primary"):
    prediction = int(model.predict(latest_features)[0])
    probabilities = model.predict_proba(latest_features)[0]

    classes = list(model.classes_)
    up_class_index = classes.index(1)
    up_score = probabilities[up_class_index] * 100

    st.subheader("Prediction Result")

    if prediction == 1:
        st.success("Predicted Direction: UP 📈")
    else:
        st.error("Predicted Direction: DOWN 📉")

    col1, col2 = st.columns(2)

    col1.metric(
        "Predicted Direction",
        "UP" if prediction == 1 else "DOWN"
    )
    col2.metric("Model UP Score", f"{up_score:.2f}%")

    st.caption(
        "The UP score is the model's estimated class score, "
        "not a calibrated probability or guaranteed accuracy."
    )

    st.info(
        "This prediction is experimental and should not be used "
        "as the sole basis for investment decisions."
    )


# ============================================================
# 15. PROJECT FOOTER
# ============================================================

st.divider()

st.markdown(
    """
    **StockSense | Stock Trend Prediction Using Machine Learning**

    Developed using Python, Pandas, NumPy, yfinance,
    Scikit-learn, XGBoost and Streamlit.
    """
)

st.caption("Educational and demonstration purposes only.")
