# 🛒 Rossmann Store Sales Forecasting & Anomaly Detection

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)](https://python.org)
[![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?logo=jupyter&logoColor=white)](https://jupyter.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

End-to-end time-series forecasting pipeline on the [Rossmann Store Sales](https://www.kaggle.com/c/rossmann-store-sales) dataset (1M+ daily records, 1,115 stores). Compares classical statistical models with gradient-boosted tree methods and includes residual-based anomaly detection to flag unusual sales days.

---

## 📊 Key Results

| Model | RMSPE | Highlights |
|-------|-------|------------|
| Random Forest (baseline) | Benchmark | First-pass with calendar + store features |
| **XGBoost + log-transform** | **Best single model** | Log target trick for skewed sales distribution |
| LightGBM + Walk-Forward CV | Competitive | TimeSeriesSplit for realistic out-of-sample evaluation |
| Holt-Winters (Store #1) | Classical baseline | Additive trend + weekly seasonality |

> **Anomaly Detection:** Residuals from the best model flag dates with |residual| > 2σ as anomalies — capturing holiday spikes, promo effects, and data-quality issues.

---

## 🏗️ Project Structure

```
rossmann-sales-forecasting/
├── notebooks/
│   └── rossmann-sales-and-anomaly-detection.ipynb   # Full analysis notebook
├── src/
│   ├── __init__.py
│   ├── features.py        # Feature engineering (time, lag, rolling)
│   └── evaluate.py         # Metrics (MAE, RMSE, MAPE) & plotting
├── data/                   # ⬇ Download from Kaggle (not tracked in Git)
│   ├── train.csv
│   ├── store.csv
│   └── test.csv
├── requirements.txt
├── LICENSE
└── README.md
```

---

## 🔬 Methods & Workflow

### 1. Exploratory Data Analysis
- Sales trends, seasonal decomposition, and distribution analysis
- Day-of-week and promotion impact visualisation
- Store metadata merge and business-logic imputation

### 2. Feature Engineering
- **Calendar features:** year, month, day of week, week of year, weekend flag
- **Lag features:** 1-day, 7-day, 14-day, 28-day lagged sales
- **Rolling statistics:** 7/14/30-day rolling mean and standard deviation (shifted to avoid leakage)
- **Categorical encoding:** one-hot encoding for store type, assortment, state holidays

### 3. Models
| Approach | Details |
|----------|---------|
| **Random Forest** | Baseline tree ensemble with calendar + store features |
| **XGBoost** | Log-transformed target, early stopping, feature importance analysis |
| **LightGBM** | Walk-forward validation via `TimeSeriesSplit` for realistic evaluation |
| **Holt-Winters** | Classical exponential smoothing with additive trend + weekly seasonality |

### 4. Classical Time-Series Analysis (Store #1 Deep Dive)
- **ADF test** for stationarity
- **ACF / PACF** plots for lag structure identification
- **Holt-Winters** exponential smoothing forecast

### 5. Anomaly Detection
- Train XGBoost on Store #1, compute residuals (actual − predicted)
- Flag dates where |residual| > 2× standard deviation
- Visualise anomalous sales days with business context

---

## 🚀 Getting Started

### 1. Clone the repository
```bash
git clone https://github.com/Abhishek-IITM99/rossmann-sales-forecasting.git
cd rossmann-sales-forecasting
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Download the data
Download from the [Rossmann Store Sales](https://www.kaggle.com/c/rossmann-store-sales/data) Kaggle competition and place the CSV files in `data/`:
```
data/train.csv
data/store.csv
data/test.csv
```

### 4. Run the notebook
```bash
jupyter notebook notebooks/rossmann-sales-and-anomaly-detection.ipynb
```

---

## 🛠️ Tech Stack

**Core:** Python · Pandas · NumPy · Matplotlib · Seaborn  
**ML:** scikit-learn · XGBoost · LightGBM  
**Time Series:** statsmodels (ADF, ACF/PACF, Holt-Winters)  
**Evaluation:** MAE · RMSE · MAPE · RMSPE (Kaggle metric)

---

## 💡 Key Takeaways

1. **Log-transforming the target** significantly improves performance on right-skewed sales data
2. **Lag and rolling features** capture temporal dependencies that tree models can't learn natively
3. **Walk-forward validation** prevents data leakage and gives realistic performance estimates
4. **Residual-based anomaly detection** is a practical, interpretable approach for flagging unusual business days
5. **Classical methods** (Holt-Winters) still provide valuable baselines and interpretability for single-store analysis

---

## 📚 Dataset

**Rossmann Store Sales** — [Kaggle Competition](https://www.kaggle.com/c/rossmann-store-sales)  
- 1,017,209 daily sales records across 1,115 German drugstores  
- Features: promotions, competition distance, school/state holidays, store type, assortment level  
- Time span: Jan 2013 – Jul 2015

---

## 📝 License

This project is licensed under the MIT License — see [LICENSE](LICENSE) for details.

---

## 👤 Author

**Abhishek S. Chankapure**  
[![LinkedIn](https://img.shields.io/badge/LinkedIn-abhishek--chankapure-blue?logo=linkedin)](https://linkedin.com/in/abhishek-chankapure)
[![GitHub](https://img.shields.io/badge/GitHub-Abhishek--IITM99-181717?logo=github)](https://github.com/Abhishek-IITM99)
