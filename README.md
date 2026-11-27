# StockSense – Stock Trend Prediction App

## Project Overview
StockSense is a machine-learning-based stock trend analysis and prediction application built with Python, XGBoost and Streamlit. It analyzes historical Reliance Industries (NSE: RELIANCE.NS) data and technical indicators to classify next-day direction as UP or DOWN.

## Features
- Historical stock price analysis using Yahoo Finance data
- Simple Moving Average (SMA) and Exponential Moving Average (EMA)
- Relative Strength Index (RSI) and momentum indicators
- Random Forest and XGBoost model comparison
- Chronological validation and TimeSeriesSplit cross-validation
- Interactive Streamlit dashboard
- Experimental next-day direction classification

## Technologies
Python, Pandas, NumPy, Matplotlib, scikit-learn, XGBoost, yfinance, Streamlit and Joblib.

## Validation Metrics
The tuned XGBoost model obtained the following validation results on the project's validation split:

| Metric | Score |
|---|---:|
| Accuracy | 55.79% |
| Precision | 55.93% |
| Recall | 67.35% |
| F1 Score | 61.11% |
| ROC-AUC | 54.31% |

These are validation results, not guaranteed future performance. The model's predictive ability is modest.

## Run Locally

Install dependencies:

```bash
pip install -r requirements.txt
```

Launch the app:

```bash
python -m streamlit run app.py
```

## Disclaimer
For educational and demonstration purposes only. Predictions are experimental and are not investment advice or guaranteed trading signals.
