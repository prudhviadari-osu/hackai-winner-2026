# Strategic Energy Investment Prioritization

**Team Anarchy** — HackAI 2026, The Ohio State University · **🏆 1st Place, Energy Track**

AI-enabled decision tool that analyzes ~60 days of campus building energy meter data, weather, and building metadata from Ohio State University to rank buildings for energy efficiency investment. The system identifies buildings that consistently consume more energy than expected — given their size, age, and weather conditions — and produces an explainable, stakeholder-tunable ranking of the top candidates for retrofit investment.

## Links

- [Presentation Video](https://drive.google.com/drive/folders/16ZrS_h_ANLD-5eg7Bl71KPT2ZSlrplOm)
- [Interactive Map Dashboard](http://65.109.75.3:3000/)
- [Application Repository](https://github.com/morimori00/anarchy_20260221_application)

## Team & My Role

A team project built over the hackathon weekend. Roles:

- **Prudhvi Adari** — data pipeline & cleaning (the basis of the Energy track), problem diagnosis, and primary presenter.
- **Qifan Wen** (MS) — led the dual-branch LSTM architecture.
- **Shintaro Morimoto** ([@morimori00](https://github.com/morimori00)) — the web application (dashboard, API). *All commits land on his account because the team shared one environment during the hackathon.*

My primary contribution was the **data pipeline and cleaning** that every model trained on, plus the diagnosis that reshaped our modeling approach:

- **Built the 7-step cleaning pipeline** (`src/data_cleaner.py`) over ~1.49M raw meter readings across 5 utilities — dropping null join keys, excluding dead utilities/unmatched buildings, applying per-utility sensor-fault caps, imputing short gaps, and removing dead/sparse meters, at ~93% overall data retention (poster slides 1–2).
- **Found the problem first.** My initial XGBoost baseline was accurate on most utilities (R² > 0.92) but stuck at R² ≈ 0.65 on **gas**. Digging into the data, the cause was thermal lag: gas/heating load doesn't track temperature instantaneously — the building retains and releases heat, so consumption depends on the recent temperature *trajectory*, not the current reading. A point-in-time model can't capture that.
- **Co-developed the fix.** Since the signal was sequential, we moved to a **dual-branch LSTM** (temporal LSTM branch + static building-feature MLP, fused in a GELU head — `lstm/model.py`). Qifan led the architecture given his deep-learning background; I drove the problem framing and data side and we built it together. It reached **R² = 0.9723 on the gas hold-out — 3.8× better than XGBoost (0.6539)**, turning the portfolio's weakest utility into one of its strongest.
- As **primary presenter**, I presented the work; the extended Dual-Branch LSTM was later invited to the inaugural **TDAI AI Research Summit** (OSU Translational Data Analytics Institute).

## Pipeline

```
Raw meter data ─> Predictive model f_θ(weather, building, time)
               ─> Expected consumption ê_{b,t}
               ─> Residuals δ_{b,t} = actual - expected
               ─> Building-level scores
               ─> Multi-objective ranking
               ─> Investment shortlist (top 5-10 buildings)
```

## Approach

1. **Data Preparation** — ~1.5M readings across 1,022 meters, 287 buildings, 8 utility types. Meter data joined with building metadata and hourly weather. Features include weather conditions, building characteristics (sqft, floors, age), and time signals (hour, day of week, weekend).

2. **Expected Consumption Model** — Train regression models to predict normal energy use: `ê = f_θ(weather, building, time)`. The model learns typical consumption patterns across the full building portfolio, establishing a baseline of normal behavior.

3. **Inefficiency Scoring** — Compute residuals `δ_{b,t} = e_{b,t} - ê_{b,t}`. Buildings the model consistently under-predicts are consuming more than what's typical for similar buildings under similar conditions.

4. **Anomaly Detection** — Flag buildings with statistically significant excess consumption using z-scores and isolation forests.

5. **Investment Ranking** — Multi-objective score `r_b = α₁·s̃_b + α₂·a_b + α₃·g_b` with stakeholder-tunable weights. Portfolio-level optimization under budget constraints.

6. **Explainability** — Per-building evidence cards, SHAP feature attributions, uncertainty quantification, and an interactive map dashboard for non-technical decision-makers.

## Models

We trained 14 model variants spanning four families to ensure robust predictions across utility types:

| Family | Models |
|---|---|
| Gradient Boosting | XGBoost, LightGBM, DART, CatBoost, NGBoost |
| Tree Ensembles | Random Forest, Extra Trees, Quantile Regression Forest |
| Deep Learning | CNN (1D Conv), LSTM, Transformer (Encoder-Only), Temporal Fusion Transformer |
| Gas-specific | XGBoost-Gas, Neural Net-Gas |

On the GAS utility, the four main architectures diverge sharply — the dual-branch LSTM wins decisively because gas load is sequential:

| Model | Test R² (gas) | Training time | Parameters |
|---|---|---|---|
| CNN | 0.6237 | 8.8 min | 195K |
| **LSTM (dual-branch)** | **0.9723** | 33.3 min | 1.39M |
| Transformer | 0.9029 | 35.9 min | 559K |
| XGBoost | 0.6539 | 1.7 min | 166 trees |

## Poster

Six-slide research poster (also in [`slides/`](slides/)). Data cleaning → feature engineering → XGBoost baseline → validation → the dual-branch LSTM and its gas-model comparison.

| | |
|---|---|
| ![Data cleaning pipeline](slides/slide_1.png) | ![Per-utility data shape](slides/slide_2.png) |
| ![XGBoost models](slides/slide_3.png) | ![XGBoost validation metrics](slides/slide_4.png) |
| ![Dual-branch LSTM architecture](slides/slide_5.png) | ![Gas model comparison](slides/slide_6.png) |

## Data

| Dataset | Records | Interval | Join Key |
|---|---|---|---|
| Smart meter readings | ~1.5M | 15-min | `simsCode` → `buildingNumber` |
| Building metadata (SIMS) | 287 buildings | static | `buildingNumber` |
| Weather (Open-Meteo) | ~60 days | hourly | `date` → `readingTime` |

Utilities covered: Electricity, Gas, Heat, Steam, Cooling, and corresponding power/rate types.

## Project Structure

```
src/                          # Core pipeline
├── data_loader.py            # Load and preprocess energy, weather, building data
├── data_cleaner.py           # 7-step data cleaning pipeline
├── feature_engineer.py       # Shared feature engineering (lags, rolling, interactions)
├── prepare_tree_features.py  # Pre-compute tree features to parquet
├── scoring.py                # Residuals and building-level scores
├── explainer.py              # SHAP analysis and visualizations
├── uncertainty.py            # Uncertainty quantification
├── evidence_cards.py         # Per-building evidence card generation
└── config.py                 # Shared configuration

xgb/  cb/  lgbm/  dart/       # Gradient boosting model implementations
rf/  extratrees/  qrf/        # Tree ensemble model implementations
cnn/  lstm/  transformer/     # Deep learning model implementations
tft/                          # Temporal Fusion Transformer
xgb_gas/  nn_gas/             # Gas-specific model variants

data/                         # Energy meter CSVs, weather, building metadata
output/                       # Generated rankings, reports, plots
doc/                          # Methodology, model specs, project report
slides/                       # Presentation materials
```

## Setup

```bash
pip install -e ".[dev]"
```

## Usage

Pre-compute features (run once):
```bash
python src/prepare_tree_features.py
```

Train a model:
```bash
python xgb/train.py --precomputed --utility ELECTRICITY
```

Run tests:
```bash
pytest tests/
```

## Documentation

- [`doc/PROJECT_REPORT.md`](doc/PROJECT_REPORT.md) — Full project report
- [`doc/methodology.md`](doc/methodology.md) — Detailed methodology
- [`doc/XGB_MODEL.md`](doc/XGB_MODEL.md) — XGBoost model specification
- [`doc/CNN_MODEL.md`](doc/CNN_MODEL.md) — CNN model specification
- [`doc/data-dictionary.md`](doc/data-dictionary.md) — Data dictionary
