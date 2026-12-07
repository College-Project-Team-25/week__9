# Kelmarsh Wind Farm — 72-Hour Power Forecasting (Group 25)

**Repository**: [https://github.com/orgs/College-Project-Team-25/repositories](https://github.com/orgs/College-Project-Team-25/repositories)  
**Site**: Kelmarsh Wind Farm, Northamptonshire, UK (6 Senvion MM92 Turbines | 12.3 MW Rated Capacity)  
**Current Milestone**: **Week 9 Completed** — End-to-End Pipeline, Leakage-Free 6-Output Models, CV Tuning, Live Open-Meteo Forecasting & Stress Testing

---

## 1. Project Overview

Wind power generation is intermittent and weather-dependent. This project forecasts hourly electricity generation up to **72 hours ahead** for Kelmarsh Wind Farm by combining **historical 2024 SCADA telemetry** with **live Open-Meteo numerical weather forecasts**.

Up to **Week 9**, the entire data engineering, exploratory analysis, modeling, Optuna cross-validation tuning, and live inference workflow is consolidated in:
- **`kelmarsh_wind_forecasting.ipynb`** (42 cells, 14 sections)

---

## 2. How the Models Are Built (4 Models, 6-Output Architecture)

All four models use a **6-output architecture (Option 1)** predicting `[t1_power, t2_power, t3_power, t4_power, t5_power, t6_power]` simultaneously (`0–2,050 kW` per turbine). This supports **whole-farm totals** (`0–12,300 kW`) as well as **any custom turbine combination** (e.g., `T1`, `T3`, and `T1+T3`).

### Input Features (9 Leakage-Free, Open-Meteo Compatible Features)
All same-hour turbine power columns (`t1_power..t6_power`) and short-term lags were removed to eliminate target leakage. Every model trains strictly on 9 standardized features available both in SCADA and Open-Meteo:
- **Weather Features**: `farm_mean_wind_speed`, `farm_mean_wind_u`, `farm_mean_wind_v`, `farm_mean_temperature`, `farm_theoretical_power`
- **Cyclical Time Features**: `hour_sin`, `hour_cos`, `month_sin`, `month_cos`

### Model Descriptions
1. **Baseline Random Forest (`models/baseline_rf.joblib`)**
   - 6-output `RandomForestRegressor` trained incrementally (`10` to `100` trees with `warm_start=True`) to track Train vs. Validation MSE loss across tree counts.
2. **Hybrid Model — Without Tuning (`models/hybrid_xgboost.joblib` + `models/hybrid_lstm.pth`)**
   - **Stage 1 (Physical)**: Senvion MM92 aerodynamic power curve (`cut-in = 3.0 m/s`, `rated = 12.5 m/s` at `2,050 kW/turbine`, `cut-out = 25.0 m/s`).
   - **Stage 2a (Aerodynamic Non-Linearity)**: Six `XGBRegressor` residual models (`n_estimators=500`, `lr=0.05`, `max_depth=6`, `subsample=0.8`, `colsample_bytree=0.8`, `early_stopping_rounds=30`) learning `Actual kW - Theoretical kW`.
   - **Stage 2b (Temporal Lags)**: 2-layer 6-output PyTorch `HybridLSTM` (`seq_len=24`, `hidden_size=64`, `dropout=0.2`, `lr=0.001`, 30 epochs) modeling multi-hour wind ramp inertia.
   - **Combination**: `clip(Theoretical + 0.50 * XGBoost_Residual + 0.50 * LSTM_Residual, 0, 2050)` per turbine.
3. **Tuned Hybrid Model — `TimeSeriesSplit` CV + Optuna (`models/hybrid_xgboost_tuned.joblib` + `models/hybrid_lstm_tuned.pth`)**
   - Uses **3-fold chronological `TimeSeriesSplit` CV** across `train + val` (zero test leakage) with untuned parameters enqueued as Trial 0.
   - Tunes XGBoost (30 Optuna TPE trials), LSTM (10 Optuna TPE trials), and the validation blend weight `w` (`w * XGBoost + (1 - w) * LSTM`).
4. **LightGBM (`models/lightgbm_model.joblib`)**
   - Six `LGBMRegressor` models (`n_estimators=600`, `lr=0.05`, `num_leaves=31`, `subsample=0.8`, `colsample_bytree=0.8`) tracking Train vs. Validation L2 (MSE) loss per boosting iteration.

---

## 3. Notebook Features & Pipeline (Sections 1–14)

| Section | Feature / Capability | Output / Artifact |
| :--- | :--- | :--- |
| **1. Setup** | Dependency install & notebook-safe `BASE_DIR` paths | `DATA_DIR`, `MODELS_DIR` |
| **2–3. Ingestion & EDA** | Merges 6 raw SCADA CSVs; inspects shape, head/tail, info, describe, nulls | `data/merged_turbines_data.csv` |
| **4. Preprocessing** | Clips `[0, 2050]` kW & `[0, 50]` m/s, interpolates, decomposes `u/v` wind, 1h resampling, MM92 power curve, cyclical time | `data/processed_kelmarsh_hourly.parquet` & `.csv` |
| **5. Visualizations** | Inter-turbine boxplot/bar, diurnal/seasonal heatmap, Senvion MM92 power curve, Pearson correlation heatmap | `turbine_comparison.png`, `diurnal_seasonal_heatmap.png`, `power_curve.png`, `correlation_heatmap.png` |
| **6–7. Split & Features** | Chronological 70/15/15 split, train-only `StandardScaler`, 9 leakage-free features, 6-turbine targets | `feature_scaler.joblib`, `train/val/test_scaled.parquet` |
| **8–11. Model Training** | Trains all 4 models and plots individual Train vs. Validation loss curves after each model | Saved `.joblib` / `.pth` artifacts |
| **12. Final Comparison** | Compares all 4 models on `Test Loss (MSE)`, `MAE`, `RMSE`, `Norm MAE (%)`, `$R^2$`, 2×2 loss curves, 72h overlay | Evaluation tables & plots |
| **13. Ranges & Stress Test** | Pre-normalization feature ranges, Open-Meteo `5 PM–8 PM` & `5 PM` use cases, storm/heat/glitch tests (`Hybrid + Safety`) | `Hybrid + Safety` (`0 kW` outside `3–25 m/s`) |
| **14. Manual Forecast (Week 9)** | Interactive UK date-time (`up to 72h`) + turbine selection (`1,3` or `all`) across all 4 models with **24h smart Open-Meteo cache** & `TOTAL` HTML tables | `data/cached_weather_forecast.csv` |

---

## 4. Datasets & Documentation

> ⚠️ **Raw 10-minute SCADA CSVs are excluded from git** due to file size. Download them from Zenodo ([https://zenodo.org/records/5841834](https://zenodo.org/records/5841834)) and place them in `data/` before running Sections 2–4.

- **Open-Meteo UKMO Forecast API**: [https://api.open-meteo.com](https://api.open-meteo.com) (`52.41° N, -0.95° W`, `Europe/London` time, 100m wind speed/direction, 2m temperature, pressure, gusts). Standalone CLI script: `src/weather_service.py`.

### Project Reports & Documentation
- `kelmarsh_wind_forecasting.ipynb` — Complete 14-section modeling & forecasting notebook
- `kelmarsh_safety_and_interruption_guidelines.pdf` — Senvion MM92 safety limits & model interruption safeguards
- `kelmarsh_wind_forecasting_overview.pdf` — Plain-English project overview for general audiences
- `hybrid_and_tuned_hybrid_explanation.pdf` — Technical guide on Hybrid physics + ML & Optuna tuning
- `data_leakage_report.pdf` — Audit of historical target leakage and remediation steps
- `model_results_and_tuning_report.pdf` / `.txt` — Model benchmark summary
- `Combined_Project_Plans.txt` — Formal project specifications, timeline, DMP, pipeline, and test plan

---

## 5. Repository Structure

```text
├── kelmarsh_wind_forecasting.ipynb                 # Main 14-section notebook (Week 9)
├── README.md                                       # Project documentation
├── Combined_Project_Plans.txt                      # Formal project plans
├── kelmarsh_safety_and_interruption_guidelines.pdf # Turbine safety & model risks
├── kelmarsh_wind_forecasting_overview.pdf          # General-audience overview
├── hybrid_and_tuned_hybrid_explanation.pdf         # Hybrid & tuning technical guide
├── data_leakage_report.pdf                         # Leakage audit & fix report
├── model_results_and_tuning_report.pdf / .txt      # Benchmark reports
├── data/                                           # Processed data, scaled splits, plots, 24h cache
├── models/                                         # Saved scaler & trained 6-output models
└── src/
    └── weather_service.py                          # Standalone CLI Open-Meteo fetcher
```

---

## 6. Pending Work (Remaining Tasks)

The following deliverables remain after **Week 9**:
- **Web Interface & Backend Deployment**:
  - Build a **FastAPI** REST backend serving the trained 6-output models and 24-hour Open-Meteo cache.
  - Develop an interactive **Web Dashboard UI** allowing users to select turbines (`T1`–`T6` or whole farm), pick date-time intervals up to 72 hours, view forecast curves, and read AI explanations (target inference latency `< 2.5s`).
  - Containerize the backend and UI with **Docker**.
- **Automated Testing & Code Quality**:
  - Add `pytest` unit tests for preprocessing, power curve math, caching, and API endpoints (`>= 80%` coverage target).
- **Final Report & Viva**:
  - Complete the final technical dissertation and prepare for the project viva demonstration.
