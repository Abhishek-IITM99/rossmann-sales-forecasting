"""Evaluation metrics and comparison plotting for time series models."""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error, mean_squared_error


def evaluate(y_true, y_pred, model_name: str = "Model") -> dict:
    """Compute MAE, RMSE, MAPE and print a summary."""
    y_true, y_pred = np.array(y_true), np.array(y_pred)
    mae = mean_absolute_error(y_true, y_pred)
    rmse = mean_squared_error(y_true, y_pred, squared=False)
    mask = y_true != 0
    mape = np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100

    print(f"\n{'='*40}")
    print(f"  {model_name}")
    print(f"{'='*40}")
    print(f"  MAE  : {mae:,.2f}")
    print(f"  RMSE : {rmse:,.2f}")
    print(f"  MAPE : {mape:.2f}%")
    return {"model": model_name, "MAE": mae, "RMSE": rmse, "MAPE": mape}


def plot_forecast(y_train, y_test, y_pred, title="Forecast vs Actual"):
    """Plot training data, test actuals, and forecast."""
    fig, ax = plt.subplots(figsize=(14, 5))
    ax.plot(y_train.index, y_train, label='Train', alpha=0.6)
    ax.plot(y_test.index, y_test, label='Actual', color='black', linewidth=2)
    ax.plot(y_test.index, y_pred, label='Forecast', color='red',
            linewidth=2, linestyle='--')
    ax.set_title(title)
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    return fig


def compare_models(results: list[dict]) -> pd.DataFrame:
    """Build a comparison DataFrame from a list of evaluate() outputs."""
    df = pd.DataFrame(results).set_index('model')
    df = df.sort_values('MAPE')
    print("\n" + df.to_string())
    return df
