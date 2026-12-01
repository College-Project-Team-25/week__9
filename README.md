# Kelmarsh Wind Farm 72-Hour Power Forecasting (Group 25)

**Repository**: [https://github.com/orgs/College-Project-Team-25/repositories](https://github.com/orgs/College-Project-Team-25/repositories)  
**Site**: Kelmarsh Wind Farm, Northamptonshire, UK (6 Senvion MM92 Turbines, 12.3 MW Rated)

---

## 1. Project Overview & Notebook Pipeline

The entire data ingestion, exploratory analysis, preprocessing, visualization, scaling, modeling, and Optuna hyperparameter tuning workflow is consolidated into a single Jupyter notebook:

- **`kelmarsh_wind_forecasting.ipynb`** (30 cells, 11 sections):
  1. **Environment & Path Setup**: Dependency installation (`%pip install`) and notebook-safe path resolution.
  2. **Data Ingestion & Merging**: Loads all 6 raw 10-minute SCADA CSVs into `data/merged_turbines_data.csv`.
  3. **Exploratory Data Analysis (EDA)**: Inspects shape, head/tail, info, summary stats, missing values, and turbine counts.
  4. **Data Preprocessing & Feature Engineering**: Clips boundaries (`[0, 2050]` kW, `[0, 50]` m/s), interpolates missing values, decomposes wind vectors ($u, v$), resamples to 1-hour means, computes Senvion MM92 theoretical power, adds farm aggregates, cyclical time features (`hour_sin/cos`, `month_sin/cos`), and lag features (`1h`, `2h`, `24h`). Saves `data/processed_kelmarsh_hourly.parquet` and `.csv`.
  5. **Data Visualization**: Generates `data/turbine_comparison.png` and `data/diurnal_seasonal_heatmap.png`.
  6. **Chronological Splitting & Feature Scaling**: 70% Train / 15% Val / 15% Test chronological split with `StandardScaler` fit strictly on training data (`models/feature_scaler.joblib`).
  7. **Baseline MLP Model**: 3-hidden-layer PyTorch MLP (`128 -> 64 -> 32 -> 1`, ReLU, Dropout `0.2`, Adam `lr=0.001`, 40 epochs).
  8. **Baseline Random Forest & Comparison**: `RandomForestRegressor(n_estimators=100)` compared against Baseline MLP.
  9. **Hybrid Model (Without Tuning)**: Stage 1 Senvion MM92 physical power curve + Stage 2 untuned XGBoost & LSTM residual ensemble (`0.50 * XGBoost + 0.50 * LSTM`).
  10. **Tuned Hybrid Model (Optuna Hyperparameter Tuning)**: Optuna-tuned XGBoost (50 trials), Optuna-tuned LSTM (15 trials), and validation-tuned blend weight (`0.25 * XGBoost + 0.75 * LSTM`).
  11. **Final Model Comparison**: Side-by-side metrics table, error/accuracy bar charts, and 72-hour test forecast overlay across all 4 models.

---

## 2. Datasets Used

> ⚠️ **Raw turbine data files are NOT included in this repository**.
> Download them manually and place them inside the `data/` folder before running the ingestion/preprocessing cells.

### Dataset 1 — Kelmarsh Wind Farm SCADA Data
- **Source**: Cubico Sustainable Investments via Zenodo ([https://zenodo.org/records/5841834](https://zenodo.org/records/5841834))
- **Files**: `Turbine_Data_Kelmarsh_1_*.csv` through `Turbine_Data_Kelmarsh_6_*.csv` (placed in `data/`)
- **Frequency**: 10-minute intervals for all 6 turbines across 2024
- **Signals**: Wind speed, wind direction, ambient temperature, active power

### Dataset 2 — Open-Meteo UKMO Weather Forecast API
- **Source**: Open-Meteo ([https://api.open-meteo.com](https://api.open-meteo.com))
- **Utility Script**: `src/weather_service.py` (standalone CLI script with local daily caching to `data/cached_weather_forecast.csv`)
- **Coordinates**: Kelmarsh Wind Farm — 52.41° N, -0.95° W

---

## 3. Saved Models & Test Results Summary

Evaluated on the held-out 15% chronological test split (12,300 kW rated farm capacity):

| Model | Artifacts | MAE (kW) | RMSE (kW) | Norm MAE (%) | Accuracy Cap (%) | Accuracy Act (%) | $R^2$ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline MLP** | `models/baseline_mlp.pth` | 198.25 | 243.17 | 1.61% | 98.39% | 81.83% | 0.9966 |
| **Random Forest** | `models/baseline_rf.joblib` | 134.38 | 231.19 | 1.09% | 98.91% | 96.13% | 0.9969 |
| **Hybrid Model (Untuned)** | `hybrid_xgboost.joblib` + `hybrid_lstm.pth` | 58.40 | 99.15 | 0.47% | 99.53% | 98.00% | 0.9994 |
| **Tuned Hybrid Model** | `hybrid_xgboost_tuned.joblib` + `hybrid_lstm_tuned.pth` | **45.91** | **80.09** | **0.37%** | **99.63%** | **97.95%** | **0.9996** |

> **Best Model**: **Tuned Hybrid Model** (45.91 kW MAE, 80.09 kW RMSE, 99.63% capacity accuracy, $R^2 = 0.9996$). See `model_results_and_tuning_report.txt` and `model_results_and_tuning_report.pdf` for full details.

---

## 4. Repository Structure & Execution

```text
├── kelmarsh_wind_forecasting.ipynb      # Main end-to-end pipeline & modeling notebook
├── model_results_and_tuning_report.txt  # Text report of parameters & accuracy comparison
├── model_results_and_tuning_report.pdf  # Formatted PDF report with charts
├── Combined_Project_Plans.txt           # Formal project planning documents
├── data/                                # Raw CSVs, processed parquet/csv, scaled splits, plots
├── models/                              # Saved scaler and trained PyTorch/Joblib models
└── src/
    └── weather_service.py               # Standalone CLI Open-Meteo forecast fetcher & cache
```

### Running the Notebook
1. Open `kelmarsh_wind_forecasting.ipynb` in Jupyter / VS Code.
2. Run all cells from top to bottom (Section 1 installs any missing packages via `%pip install`).

### Running the Standalone Weather Forecast Service
```bash
python src/weather_service.py 0 72
```
