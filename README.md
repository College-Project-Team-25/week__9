# Kelmarsh Wind Farm 72-Hour Power Forecasting (Group 25)

**Repository**: [https://github.com/orgs/College-Project-Team-25/repositories](https://github.com/orgs/College-Project-Team-25/repositories)  
**Site**: Kelmarsh Wind Farm, Northamptonshire, UK (6 Senvion MM92 Turbines, 12.3 MW Rated)

---

## 1. Project Overview & Notebook Pipeline

The entire data ingestion, exploratory analysis, preprocessing, visualization, scaling, modeling, Optuna CV tuning, live Open-Meteo inference, and stress-testing workflow is consolidated into:

- **`kelmarsh_wind_forecasting.ipynb`** (43 cells, 14 sections):
  1. **Environment & Path Setup**: Dependency installation (`%pip install`) and notebook-safe path resolution.
  2. **Data Ingestion & Merging**: Loads all 6 raw 10-minute SCADA CSVs into `data/merged_turbines_data.csv`.
  3. **Exploratory Data Analysis (EDA)**: Inspects shape, head/tail, info, summary stats, missing values, and turbine counts.
  4. **Data Preprocessing & Feature Engineering**: Clips boundaries (`[0, 2050]` kW, `[0, 50]` m/s), interpolates missing values, decomposes wind vectors ($u, v$), resamples to 1-hour means, computes Senvion MM92 theoretical power, adds farm aggregates (`farm_mean_wind_speed`, `farm_mean_wind_u`, `farm_mean_wind_v`, `farm_mean_temperature`, `farm_theoretical_power`), cyclical time features (`hour_sin/cos`, `month_sin/cos`), and lag features. Saves `data/processed_kelmarsh_hourly.parquet` and `.csv`.
  5. **Data Visualization**: Generates `data/turbine_comparison.png`, `data/diurnal_seasonal_heatmap.png`, and `data/power_curve.png`.
  6. **Chronological Splitting & Feature Scaling**: 70% Train / 15% Val / 15% Test chronological split with `StandardScaler` fit strictly on training data (`models/feature_scaler.joblib`).
  7. **Baseline MLP Model**: 3-hidden-layer PyTorch MLP (`128 -> 64 -> 32 -> 1`, ReLU, Dropout `0.2`, Adam `lr=0.001`, 40 epochs) on **9 leakage-free, Open-Meteo compatible features** (no same-hour turbine power, no short lags).
  8. **Baseline Random Forest & Comparison**: Incremental `RandomForestRegressor` (10–100 trees) compared against Baseline MLP (MAE, RMSE, $R^2$).
  9. **Hybrid Model (Without Tuning)**: Stage 1 Senvion MM92 physical power curve + Stage 2 untuned XGBoost & LSTM residual ensemble (`0.50 * XGBoost + 0.50 * LSTM`).
  10. **Tuned Hybrid Model (`TimeSeriesSplit` CV + Optuna)**: 3-fold `TimeSeriesSplit` CV across `train + val` with untuned parameters enqueued as Trial 0 (`XGBoost` 30 trials, `LSTM` 10 trials, and validation-tuned blend weight).
  11. **LightGBM Gradient Boosting Model**: `LGBMRegressor` with L2/MSE train & validation loss tracking (`models/lightgbm_model.joblib`).
  12. **Temporal Fusion Transformer (TFT)**: PyTorch GRN + LSTM + Multi-Head Self-Attention model on 24h windows (`models/tft_model.pth`).
  13. **Final Model Comparison & Loss Curves**: Compares all 6 models on Test Loss (MSE), MAE, RMSE, Norm MAE (%), $R^2$ Score, 2×3 train/val loss curves, and 72-hour forecast overlay.
  14. **Pre-Normalization Ranges, Open-Meteo Use Cases & Stress Tests**: Prints raw feature ranges, runs live Open-Meteo predictions for **5 PM–8 PM** and **5 PM**, and stress-tests extreme wind (`32 m/s`, `-2 m/s`), heat (`40 °C`), and wind direction (`355°`) with **Hybrid + Safety** shutdown rules.

---

## 2. Leakage-Free 6-Model Test Results

Evaluated on the held-out 15% chronological test split (12,300 kW rated farm capacity) using the 9 leakage-free weather/time features:

| Model | Artifacts | MAE (kW) | RMSE (kW) | Norm MAE (%) | $R^2$ |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Baseline MLP** | `models/baseline_mlp.pth` | 240.63 | **386.76** | 1.96% | **0.9913** |
| **Tuned Hybrid Model (CV)** | `hybrid_xgboost_tuned.joblib` + `hybrid_lstm_tuned.pth` | 266.22 | 402.05 | 2.16% | 0.9906 |
| **Random Forest** | `models/baseline_rf.joblib` | 266.70 | 404.33 | 2.17% | 0.9905 |
| **LightGBM** | `models/lightgbm_model.joblib` | **238.46** | 422.63 | **1.94%** | 0.9897 |
| **Hybrid Model (Untuned)** | `hybrid_xgboost.joblib` + `hybrid_lstm.pth` | 260.01 | 429.77 | 2.11% | 0.9893 |
| **TFT** | `models/tft_model.pth` | 335.66 | 486.55 | 2.73% | 0.9863 |

> **KPI Note**: All models achieve Normalized MAE well below the `<= 8%` target (`1.94%–2.73%`). Historical SCADA wind inputs have zero NWP forecast error; live 72h Open-Meteo forecasts naturally experience ~1–2 m/s weather error.

---

## 3. Operational Safety Guidelines & Model Interruptions

Each Senvion MM92 turbine (2,050 kW rated; 12,300 kW farm) follows strict safety boundaries:
- **Cut-in Wind Speed**: `< 3.0 m/s` → `0 kW` (blades idle).
- **Ramp & Rated Operation**: `3.0 – 12.5 m/s` (cubic ramp), `12.5 – 25.0 m/s` (`2,050 kW` / turbine).
- **Storm Cut-out**: `> 25.0 m/s` → `0 kW` (automatic safety feathering/shutdown).
- **Hybrid + Safety Override**: Post-processing forces `0.0 kW` whenever `wind_speed < 3.0 m/s` or `> 25.0 m/s` to prevent ML extrapolation during storms or sensor glitches.
- **Key Model Interruptions**: Storm cut-outs, extreme heat derating (`> 35 °C`) or blade icing (`< -10 °C`), grid curtailment/maintenance downtime, Open-Meteo NWP forecast drift, SCADA dropouts, and directional wake losses (mitigated via `wind_u`/`wind_v`).

See **`kelmarsh_safety_and_interruption_guidelines.pdf`** for the full safety and risk checklist.

---

## 4. Datasets Used

> ⚠️ **Raw turbine data files are NOT included in this repository**.
> Download them manually and place them inside the `data/` folder before running ingestion/preprocessing.

- **Kelmarsh Wind Farm SCADA (2024)**: Cubico Sustainable Investments via Zenodo ([https://zenodo.org/records/5841834](https://zenodo.org/records/5841834)) — `Turbine_Data_Kelmarsh_1_*.csv` through `6_*.csv` (10-min intervals).
- **Open-Meteo UKMO Forecast API**: [https://api.open-meteo.com](https://api.open-meteo.com) (`52.41° N, -0.95° W`, 100m wind speed/direction, 2m temp, pressure, gusts). Standalone CLI fetcher: `src/weather_service.py`.

---

## 5. Repository Structure & Documentation

```text
├── kelmarsh_wind_forecasting.ipynb              # Main 14-section pipeline & modeling notebook
├── kelmarsh_safety_and_interruption_guidelines.pdf # Senvion MM92 safety limits & risk guide
├── kelmarsh_wind_forecasting_overview.pdf       # Plain-English overview for general audience
├── hybrid_and_tuned_hybrid_explanation.pdf      # Technical guide: Hybrid & Optuna tuning
├── data_leakage_report.pdf                      # Data leakage audit & remediation guide
├── model_results_and_tuning_report.pdf          # Executive benchmark report
├── model_results_and_tuning_report.txt          # Plain-text benchmark summary
├── Combined_Project_Plans.txt                   # Formal project planning documents
├── data/                                        # Processed parquet/csv, scaled splits, plots
├── models/                                      # Saved scaler & trained models (.pth / .joblib)
└── src/
    └── weather_service.py                       # Standalone CLI Open-Meteo fetcher & cache
```

### Running the Notebook
1. Open `kelmarsh_wind_forecasting.ipynb` in Jupyter / VS Code.
2. Run all cells from top to bottom (skip `%pip install` if dependencies are already installed).
