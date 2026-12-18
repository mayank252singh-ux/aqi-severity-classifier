# CPCB Air Quality (AQI) Severity Classifier

A fast, CPU-only machine learning pipeline and interactive Streamlit dashboard that classifies station pollutant readings into the 6 official **CPCB AQI Severity** tiers (`Good`, `Satisfactory`, `Moderate`, `Poor`, `Very Poor`, `Severe`). Includes a one-click **Use My Location** live lookup powered by IP geolocation and Open-Meteo (zero API key required).

## Quick Start (Windows)

### Option 1 — One-Click Startup Script
Double-click `start.bat` or run in PowerShell:

```powershell
.\start.ps1
```

Host on your local Wi-Fi / LAN so phones and other laptops can open it:

```powershell
.\start.ps1 -Network -Port 8501
```

### Option 2 — Manual Command

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt

# Train on synthetic demo data (instant test)
python train.py --demo-data

# Or train on real AIKosh CPCB CSV
python train.py --csv data\aqi_raw.csv

# Launch locally
streamlit run app.py --server.address localhost --server.port 8501
```

Open **http://localhost:8501** in your browser.

## Project Structure

```text
aqi-severity-classifier/
├── data/
│   └── aqi_raw.csv          # Download from AIKosh portal (optional)
├── artifacts/
│   ├── aqi_model.joblib     # Best trained sklearn/LightGBM pipeline
│   ├── confusion_matrix.png
│   └── feature_importance.png
├── fetch_aikosh.py          # Optional AIKosh SDK catalog search
├── train.py                 # Preprocess, benchmark 3 models, save best
├── app.py                   # Modern Streamlit dashboard + live location CTA
├── start.ps1 / start.bat    # One-command local startup scripts
├── requirements.txt
└── PROJECT_REPORT.md        # Full overview, results, conclusion & business uses
```

## Optional: Real Dataset from AIKosh
1. Sign in at https://aikosh.indiaai.gov.in/home/datasets/all and download **"Real time Air Quality Index from various locations"** (CSV) to `data/aqi_raw.csv`.
2. Run `python train.py --csv data/aqi_raw.csv`.
3. Optionally query programmatically with `fetch_aikosh.py`:
   ```powershell
   $env:AIKOSH_API_KEY="your-key"
   python fetch_aikosh.py
   ```
