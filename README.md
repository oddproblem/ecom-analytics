# E-Commerce Delivery SLA Intelligence Console

A machine-learning system for real-time SLA breach prediction in e-commerce fulfillment networks. Built on 96,470 verified orders from a Brazilian marketplace, the system predicts delivery failures before they occur, quantifies customer satisfaction risk, and generates AI-assisted operational diagnostics.

**Live deployment:** https://ecom-analytics-argha.streamlit.app

---

## Overview

Late deliveries are not a random event. They are the predictable output of specific, measurable conditions: aggressive SLA commitments made without logistics capacity to back them up, sellers with poor dispatch track records, and routes that require multi-hop hub transfers. This system makes those conditions visible before a shipment breaches its promise date.

The pipeline ingests raw order data, engineers operational features, trains a gradient boosting classifier, and exposes predictions through a five-panel analytics console. A secondary AI layer — powered by DeepSeek via OpenRouter — converts model outputs into structured operational memos and answers analyst questions in natural language.

---

## Screenshots

### Executive Overview

![Executive Overview — KPI cards and fulfillment trends](docs/01_executive_overview.png)

![Executive Overview — Monthly volume and on-time trend charts](docs/02_executive_charts.png)

### SLA Risk Simulation

![SLA Risk Simulation — Interactive parameter controls and breach probability output](docs/03_sla_simulation.png)

![SLA Risk Simulation — Risk flags and operational mitigation panel](docs/04_sla_risk_output.png)

### Geographic Corridors

![Geographic Corridors — Delay rate by state and freight cost scatter](docs/05_geographic_corridors.png)

### Model Evaluation and Explainability

![Model Evaluation — Feature importance and confusion matrix](docs/06_model_evaluation.png)

![Model Evaluation — Threshold tuning and cost-utility analysis](docs/07_threshold_tuning.png)

### Root Cause Diagnostic

![Root Cause Diagnostic — Shipment selector and AI brief generator](docs/08_root_cause_diagnostic.png)

![Root Cause Diagnostic — Generated DeepSeek operational memo](docs/09_ai_operational_brief.png)

---

## Architecture

```
Raw CSV Data (Olist Dataset — 96,470 orders)
        |
        v
+---------------------------+
|   src/pipeline.py         |   ETL: joins orders, items, customers,
|   Feature Store Builder   |   sellers, reviews, geolocation.
+---------------------------+   Outputs three Parquet files to data/processed/
        |
        |-- orders_sla_features.parquet      (per-order feature vectors)
        |-- executive_kpis.parquet           (aggregate KPIs)
        |-- state_logistics.parquet          (corridor-level summaries)
        |
        v
+---------------------------+
|   src/model.py            |   Trains HistGradientBoostingClassifier
|   Model Training          |   with class-weight balancing.
+---------------------------+   Cost-sensitive threshold tuning on PR curve.
        |
        |-- models/delivery_delay_classifier.joblib
        |-- models/model_metrics.json
        |
        v
+---------------------------+
|   src/predictor.py        |   Real-time inference wrapper.
|   Inference Engine        |   Accepts a dict of order features,
+---------------------------+   returns probability, risk tier, flags.
        |
        v
+---------------------------+
|   src/llm_advisor.py      |   Calls DeepSeek via OpenRouter API.
|   AI Operational Advisor  |   Generates 3-section operational memos.
+---------------------------+   Falls back to deterministic heuristics
        |                       if no API key is present.
        |
        v
+---------------------------+
|   app.py                  |   Streamlit application controller.
|   Analytics Console       |   Reads cached Parquet stores and the
+---------------------------+   joblib model. Renders 5 analysis panels.
```

**Data flow summary:**

1. `src/pipeline.py` reads the raw Olist CSVs from `data/raw/`, joins them, engineers 17 predictive features per order, and writes three Parquet feature stores to `data/processed/`.
2. `src/model.py` reads the feature store, applies class-imbalanced training (`HistGradientBoostingClassifier`), tunes the decision threshold on the precision-recall curve for concession-cost minimization, and persists the model artifact and performance metrics.
3. `src/predictor.py` provides a stateless `predict(order_dict)` function used by the Streamlit app for live simulation and historical order scoring.
4. `src/llm_advisor.py` wraps the OpenRouter API with strict input sanitization, a 420-token hard cap, session-level response caching, and a full deterministic fallback so the app works without an API key.
5. `app.py` is the top-level Streamlit controller. It caches data with `@st.cache_data` and the model with `@st.cache_resource`, so the pipeline loads once per session.

---

## Model Performance

All numbers come from `python -m src.model` and are saved in `models/model_metrics.json`.

Evaluation is **out-of-time**. Orders are sorted by purchase timestamp. The oldest 65,599 (Sep 2016 to Apr 2018) train the model. The next 11,577 (Apr to May 2018) are a validation slice used only to pick the decision threshold and whether to keep `purchase_month`. The newest 19,294 (May to Aug 2018) are the test set, touched once.

Two models answer two different questions:

| Prediction point | What is known | ROC-AUC | PR-AUC | Precision | Recall |
|---|---|---|---|---|---|
| `at_purchase` | Order placed: route, freight, product, promised window, seller's delivered history | 0.587 | 0.066 | 6.5% | 14.7% |
| `at_handoff` (dashboard default) | Adds approval delay and the seller's carrier handoff lag | **0.722** | **0.252** | 14.5% | 40.9% |

The test set's late-delivery rate is 5.3%, so a random flag would be right 5.3% of the time. The at-handoff model's PR-AUC of 0.252 is 4.8x that base rate; the at-purchase model's 0.066 is 1.3x. Precision and recall are at the F1-maximising threshold chosen on the validation slice (0.732 at handoff).

Most of the usable signal arrives at carrier handoff, not at checkout. The at-purchase model also drifts: its validation ROC-AUC was 0.723 but its test ROC-AUC is 0.587. The test period has fewer late deliveries (5.3%) than training (about 8%), so a model trained on 2017 conditions over-flags mid-2018 orders. `purchase_month` lowered validation AUC for both models (for example 0.802 to 0.748 at handoff), so both models drop it.

**Business impact is a scenario estimate, not a measurement.** At handoff the model catches 418 of the test set's 1,021 late orders (with 2,465 false alarms). If each late order costs a $12.50 concession and a proactive action fixes 70% of them (both assumptions), that is about $3,658 avoided across the test period. Neither assumption has been validated.

---

## Leakage audit

The first version of this project reported ROC-AUC 0.855. That number was inflated by three leaks, all fixed now:

| Leak | What it did | Fix |
|---|---|---|
| Seller delay rate over all orders | `seller_historical_delay_rate` averaged `is_delayed` over every order of the seller, including the order being predicted and every later order (test set included) | Point-in-time feature: only the seller's earlier orders that were already **delivered** before this order was placed count (`time_aware_seller_delay_rate` in `src/pipeline.py`) |
| Random split | A random stratified 80/20 split mixed 2018 orders into training, so the model saw the future | Out-of-time split by purchase timestamp |
| Threshold tuned on the test set | The F1-optimal threshold was chosen on the same rows it was scored on | Threshold chosen on a separate validation slice from the training period |

| Setup | Test ROC-AUC | Test PR-AUC |
|---|---|---|
| Original (all three leaks; reproduced by `reproduce_legacy_leaky()` in `src/model.py`) | 0.855 | 0.487 |
| Fixed, at handoff | 0.722 | 0.252 |
| Fixed, at purchase | 0.587 | 0.066 |

How it was found: the code comment promised a "leave-one-out or expanding mean", but the code computed a plain groupby mean over all orders. `tests/test_leakage.py` now guards the fix. It checks that an order's own label cannot change its own feature, that undelivered history is not counted, that each seller's first order sees only the prior, and that the split is strictly time-ordered.

---

## Feature Importance

Top five features of the at-handoff model by permutation importance (drop in ROC-AUC) on the test set:

| Feature | Importance | Interpretation |
|---|---|---|
| Promised SLA window (days) | 0.235 | Short promised windows are the single biggest driver of breaches |
| Customer state | 0.072 | Remote destination states (North and Northeast Brazil) are late far more often |
| Carrier handoff lag (days) | 0.042 | Slow first-mile handoff eats into the promised window |
| Haversine distance | 0.026 | Longer routes add hub transfers and variance |
| Items in order | 0.017 | Multi-item orders are slower to fulfil |

---

## Console Panels

**Executive Overview** — Five KPI cards (volume, GMV, SLA rate, delivery window, satisfaction score) plus two interactive charts: a defect rate comparison between on-time and late cohorts, and a monthly dual-axis trend showing volume growth against SLA compliance.

**SLA Risk Simulation** — Configurable simulation for any hypothetical shipment. Set origin and destination state, package weight and volume, order value, freight cost, seller dispatch lag, and the promised delivery window. The model returns a breach probability, a risk tier (LOW / MODERATE / ELEVATED / CRITICAL), and a list of specific risk flags driving the prediction.

**Geographic Corridors** — A ranked bar chart of the 10 states with the highest delay rates, and a scatter plot mapping each state's average transit time against average freight cost, colored by delay rate. Northern and Northeastern states consistently show 15-24% delay rates due to structural routing through multiple sorting hubs.

**Model Evaluation and Explainability** — Feature importance bar chart (permutation-based, test partition), a full confusion matrix at the operating threshold, and an interactive threshold slider with real-time precision/recall readout and projected concession impact.

**Root Cause Diagnostic** — Select any historically delayed order from a dropdown. The system runs it through the classifier and shows a breach probability card, then generates a three-section operational memo (Root Cause / Fulfillment Actions / Customer Retention) via DeepSeek. A follow-up Q&A input lets you ask free-form questions about the selected shipment. Both the memo and Q&A answers are session-cached to avoid duplicate API calls.

---

## Dataset

Source: [Brazilian E-Commerce Public Dataset by Olist](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce) (Kaggle)

96,470 verified delivered orders from September 2016 to October 2018. Covers eight raw tables: orders, order items, products, customers, sellers, reviews, payments, and geolocation. The dataset is representative of a mid-market marketplace fulfillment network with a mix of intra-state and long-haul inter-state shipments.

Overall SLA breach rate in the dataset: **8.11%** — a class imbalance that is explicitly handled during training via `class_weight` balancing in the classifier.

---

## Project Structure

```
.
├── app.py                          # Streamlit application entry point
├── requirements.txt                # Pinned Python dependencies
├── data/
│   ├── raw/                        # Original Olist CSV files (not committed)
│   └── processed/                  # Parquet feature stores (committed)
│       ├── orders_sla_features.parquet
│       ├── executive_kpis.parquet
│       └── state_logistics.parquet
├── models/
│   ├── delivery_delay_classifier.joblib   # Trained model artifact
│   └── model_metrics.json                 # Performance metrics and threshold
├── sql/
│   ├── 01_staging/                        # Data cleaning and standardizing views
│   │   ├── stg_orders.sql                 # Order lifecycle, lead times, and SLA flags
│   │   └── stg_order_items.sql            # Order items, pricing, and freight ratios
│   └── 02_marts/                          # Dimensional modeling / star schema marts
│       ├── mart_fulfillment_sla.sql       # Core fulfillment fact table
│       └── mart_carrier_performance.sql   # Carrier and route-level aggregation
├── src/
│   ├── config.py                   # Centralized path and constant definitions
│   ├── pipeline.py                 # ETL and feature engineering
│   ├── model.py                    # Training, threshold tuning, artifact export
│   ├── predictor.py                # Real-time inference wrapper
│   └── llm_advisor.py              # OpenRouter AI advisor with fallback heuristics
├── tests/
│   └── test_pipeline.py            # Pipeline integrity and model performance tests
└── .streamlit/
    ├── config.toml                 # Server and security configuration
    └── secrets.toml                # API keys (gitignored, never committed)
```

---

## Local Setup

**Prerequisites:** Python 3.10+, pip

```bash
# 1. Clone the repository
git clone https://github.com/oddproblem/ecom-analytics.git
cd ecom-analytics

# 2. Install dependencies
pip install -r requirements.txt

# 3. Download the Olist dataset from Kaggle and place CSV files in:
#    data/raw/

# 4. Build the feature store (point-in-time seller features)
python -m src.pipeline

# 5. Train both prediction-point models and reproduce the leakage audit
python -m src.model

# Run the tests (includes the leakage tests)
pytest -q tests

# 6. (Optional) Add your OpenRouter API key for AI diagnostics
#    Create .streamlit/secrets.toml and add:
#    OPENROUTER_API_KEY = "sk-or-v1-..."

# 7. Launch the console
streamlit run app.py
```

Open `http://localhost:8501` in your browser.

**Running tests:**

```bash
python -m pytest tests/ -v
```

---

## Deployment

Deployed on Streamlit Community Cloud. To deploy your own instance:

1. Fork the repository on GitHub.
2. Go to [share.streamlit.io](https://share.streamlit.io) and connect the fork.
3. Set main file path to `app.py`.
4. In app Settings, add `OPENROUTER_API_KEY` under Secrets.
5. Deploy. The app will install pinned dependencies and start within ~3 minutes.

The committed Parquet feature stores and `.joblib` model artifact mean the app starts immediately without needing to re-run the pipeline on the cloud instance.

---

## Dependencies

| Package | Version | Purpose |
|---|---|---|
| scikit-learn | 1.8.0 (pinned) | HistGradientBoostingClassifier, metrics |
| pandas | >=2.0 | Data processing |
| numpy | >=1.24 | Numerical operations |
| pyarrow | >=14.0 | Parquet feature store read/write |
| joblib | >=1.3 | Model serialization |
| streamlit | >=1.30 | Web application framework |
| plotly | >=5.18 | Interactive charts |

scikit-learn is pinned to an exact version because the `.joblib` model artifact encodes internal sklearn structures. A version mismatch causes a `No module named '_loss'` error at load time. If you retrain the model locally, update the pin in `requirements.txt` to match your installed version.

---

## Author

[Argha Saha](https://github.com/oddproblem) — arghasaha.dev@gmail.com
