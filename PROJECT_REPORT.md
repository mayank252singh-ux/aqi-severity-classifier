# Project Report: CPCB Air Quality (AQI) Severity Classifier

## 1. Overview

Air pollution is one of the most urgent public-health and urban-planning challenges across India and developing economies. The **CPCB Air Quality (AQI) Severity Classifier** is a lightweight, CPU-only machine learning application that transforms raw station pollutant readings—`PM2.5`, `PM10`, `NO2`, `NH3`, `SO2`, `CO`, and `OZONE`—into actionable **CPCB AQI Severity** tiers:

| Tier | AQI Range | Health Impact Summary |
| --- | --- | --- |
| **Good** | 0–50 | Minimal health impact; clean air |
| **Satisfactory** | 51–100 | Minor breathing discomfort for sensitive individuals |
| **Moderate** | 101–200 | Discomfort for people with lung or heart conditions |
| **Poor** | 201–300 | Breathing discomfort on prolonged exposure |
| **Very Poor** | 301–400 | Respiratory illness risk on prolonged exposure |
| **Severe** | 401–500 | Health alert; affects even healthy individuals |

### Objectives
- Deliver a **zero-GPU, fast-training** ML pipeline optimized for standard consumer CPUs (e.g., AMD Ryzen 5 5500U, 12 threads).
- Support both **long-format** CPCB/AIKosh real-time CSVs and **wide-format** tabular datasets, handling missing sensor readings gracefully.
- Automatically benchmark three distinct classifiers (`LogisticRegression`, `RandomForest`, `LightGBM`) and export the best model by **Macro F1** alongside evaluation plots.
- Provide a **modern, intuitive Streamlit web dashboard** featuring one-click **live location AQI fetching** (no paid API keys required), quick preset scenarios, probability breakdowns, and practical health guidance.

### System Architecture

```mermaid
flowchart LR
    A["AIKosh / CPCB CSV or Demo Generator"] --> B["train.py (Pivot, Impute, Label CPCB Tier)"]
    B --> C["Benchmark: LogReg, RandomForest, LightGBM"]
    C --> D["artifacts/ (aqi_model.joblib + PNG Plots)"]
    E["User Location (ipwho.is / geojs.io)"] --> F["Open-Meteo Air Quality API"]
    F --> G["app.py (Streamlit Dashboard)"]
    D --> G
    G --> H["Severity Tier, Confidence, Health Action & Chart"]
```

---

## 2. Contents

| File / Folder | Role |
| --- | --- |
| `train.py` | End-to-end training & benchmarking script: long/wide CSV ingestion, CPCB bucket mapping, stratified 80/20 split, median imputation (`keep_empty_features=True`), 3-model comparison, plot generation, and `joblib` export. |
| `app.py` | Modern Streamlit UI with hero header, one-click **Use My Location** live CTA, preset scenarios, grouped pollutant sliders, color-coded result card, sorted Altair probability chart, benchmark KPIs, evaluation plots, and CPCB guide tab. |
| `fetch_aikosh.py` | Optional AIKosh SDK discovery script (`aikosh.list_directory`) demonstrating programmatic dataset catalog queries using `AIKOSH_API_KEY`. |
| `start.ps1` / `start.bat` | One-command Windows startup scripts supporting automatic venv setup, model check, custom port (`-Port`), and LAN hosting (`-Network`). |
| `requirements.txt` | Complete, GPU-free dependency list. |
| `data/` | Storage folder for `aqi_raw.csv` downloaded from AIKosh (excluded from Git via `.gitignore`). |
| `artifacts/` | Auto-generated `aqi_model.joblib`, `confusion_matrix.png`, and `feature_importance.png`. |
| `README.md` | Quick-start guide and local hosting commands. |
| `PROJECT_REPORT.md` | This report. |

### Key Engineering Details
- **Resilient Missing-Data Handling**: All three pipelines use `SimpleImputer(strategy="median", keep_empty_features=True)` so real-world stations missing an entire pollutant column (e.g., `NH3`) never drop features or crash feature-importance plotting.
- **Unit Alignment for Live Readings**: When fetching live readings from Open-Meteo, `CO` arrives in `µg/m³`; `app.py` converts it to an approximate CPCB 8-hour sub-index (`0–500`) via official piecewise linear breakpoints, while leaving absent `NH3` as `NaN` for model imputation.
- **Fallback Geolocation**: Uses `ipwho.is` with automatic fallback to `get.geojs.io` for reliable IP-based location detection without browser permission popups or API keys.

---

## 3. Tools & Technologies Used

| Category | Tool / Library | Installed Version | Purpose |
| --- | --- | --- | --- |
| Language & Runtime | Python | `3.11.9` | Core runtime and virtual environment (`venv`) |
| Dataset Discovery | `aikosh` | `2.0.0` | Optional programmatic AIKosh catalog search |
| Data Processing | `pandas` / `numpy` | `3.1.2` / `2.4.6` | CSV pivoting, cleaning, numeric clipping, synthetic generation |
| Classical ML | `scikit-learn` | `1.9.1` | Pipelines, imputation, scaling, `LogisticRegression`, `RandomForestClassifier`, metrics |
| Gradient Boosting | `lightgbm` | `4.7.0` | Fast multi-threaded CPU tree boosting (`n_jobs=-1`) |
| Persistence | `joblib` | `1.6.0` | Serializing model pipeline, `LabelEncoder`, features, and benchmark table |
| Visualization | `matplotlib` / `seaborn` / `altair` | `3.11.2` / `0.13.2` / `6.4.0` | Saved confusion matrix/importance PNGs and interactive horizontal probability chart |
| Web UI | `streamlit` | `1.68.0` | Interactive modern dashboard and local web server |
| Live APIs | `requests` + `ipwho.is` / `geojs.io` + Open-Meteo | `2.34.2` | Zero-key IP geolocation and live air quality readings |
| Version Control | Git & GitHub | — | Repository management, reproducibility, and deployment readiness |

---

## 4. Current Benchmark Results (Demo Dataset)

> **Note:** Results below are measured on the built-in synthetic CPCB-like dataset (`n = 1,200` stations, ~10% random missingness, stratified `960 / 240` train/test split). Re-run `python train.py --csv data/aqi_raw.csv` once the real AIKosh CSV is downloaded to generate production metrics.

| Model | Test Accuracy | Macro F1 |
| --- | ---: | ---: |
| **LightGBM** *(Selected)* | **0.9875** | **0.9835** |
| RandomForest | 0.9292 | 0.9395 |
| LogisticRegression | 0.7167 | 0.7220 |

### LightGBM Classification Report (240 Test Samples)

| Class | Precision | Recall | F1-Score | Support |
| --- | ---: | ---: | ---: | ---: |
| Good | 1.00 | 1.00 | 1.00 | 33 |
| Moderate | 0.99 | 0.99 | 0.99 | 80 |
| Poor | 1.00 | 1.00 | 1.00 | 45 |
| Satisfactory | 0.98 | 0.98 | 0.98 | 51 |
| Severe | 1.00 | 0.92 | 0.96 | 13 |
| Very Poor | 0.95 | 1.00 | 0.97 | 18 |
| **Macro Avg** | **0.99** | **0.98** | **0.98** | **240** |

### Live Integration Verification
During end-to-end testing from Kolkata, India, the **Use My Location** CTA detected `Kolkata (22.56, 88.36)`, pulled live Open-Meteo readings (`PM2.5: 214.2`, `PM10: 217.9`, `NO2: 55.5`, `SO2: 54.1`, `CO: 913.0 µg/m³ → 45.6 sub-index`, `OZONE: 42.0`, `US AQI: 229`), imputed missing `NH3`, and classified the condition as **Poor** (`Breathing discomfort on prolonged exposure`).

---

## 5. Conclusion

This project demonstrates that an accurate, responsive, production-structured AQI severity classification system can be built and served entirely on modest CPU hardware with **zero GPU cost and zero paid API keys**. Tree-based ensembles—specifically **LightGBM**—outperform linear baselines significantly because CPCB AQI severity follows a non-linear `max()` boundary across pollutants.

### Current Limitations
- The packaged `aqi_model.joblib` is currently trained on **synthetic CPCB-like data** until `data/aqi_raw.csv` from AIKosh is supplied.
- Live IP geolocation approximates city-level coordinates (can point to an ISP hub) and Open-Meteo's global feed may omit `NH3`.
- Current classification estimates *instantaneous* severity rather than *multi-hour/multi-day forecasting*.

### Future Roadmap
1. Train and evaluate on multi-year historical CPCB/AIKosh datasets with station-level cross-validation.
2. Add **browser GPS geolocation** or manual **city search** alongside IP geolocation for street-level accuracy.
3. Add **24–72 hour forecasting** (time-series lag features / LightGBM regressor) and automated SMS/WhatsApp/Email alerts.
4. Containerize with **Docker** and expose a **FastAPI REST endpoint** with API-key rate limiting.

---

## 6. Profitable Usage & Commercial Applications

Because the entire stack is lightweight, CPU-only, and cheap to host (often <\$10/month on a basic VPS or free-tier container), it offers attractive margins across multiple monetization channels:

### 1. B2B SaaS — Compliance & ESG Reporting
- **Target customers:** Construction companies, mining/cement plants, industrial parks, hospitals, and municipal corporations.
- **Value proposition:** Automated daily severity logs, dominant-pollutant attribution, and audit-ready PDF/CSV compliance reports for state pollution control boards and ESG disclosures.
- **Revenue model:** Monthly per-site subscription (e.g., \$29–\$149/site/month) plus enterprise onboarding.

### 2. Smart Building, HVAC & Air-Purifier Integration
- **Target customers:** Commercial offices, co-working spaces, schools, hotels, and smart-home OEMs.
- **Value proposition:** Expose the model as a low-latency edge/microservice that triggers fresh-air dampers, purifier fan speeds, and building alerts before indoor air degrades.
- **Revenue model:** Per-device licensing or OEM API fee.

### 3. API-as-a-Service (Micro-SaaS)
- **Target customers:** Quick-commerce/delivery apps, fitness trackers, travel apps, and outdoor-event planners.
- **Value proposition:** A simple REST API returning normalized CPCB severity tier, confidence, dominant pollutant, and human-friendly health advice for rider safety incentives, route planning, or event rescheduling.
- **Revenue model:** Freemium + tiered pay-per-request pricing (e.g., via RapidAPI / Stripe metering).

### 4. Insurance & Occupational Health Risk Scoring
- **Target customers:** Health insurers, gig-economy platforms, and corporate wellness programs.
- **Value proposition:** Historical and real-time location exposure scoring to price wellness perks, respiratory risk advisories, or parametric air-quality micro-insurance.
- **Revenue model:** Annual B2B data/scoring contract.

### 5. Campus, EdTech & Civic Dashboards
- **Target customers:** Universities, K–12 school chains, residential RWAs, and smart-city portals.
- **Value proposition:** White-label live air-quality display boards advising when to move sports/assemblies indoors.
- **Revenue model:** Annual institutional license (\$200–\$1,000/campus/year) + low-cost sensor bundle upsells.
