from pathlib import Path
import altair as alt
import joblib
import numpy as np
import pandas as pd
import requests
import streamlit as st

st.set_page_config(
    page_title="CPCB AQI Severity Classifier",
    page_icon="🌬️",
    layout="wide",
)

# Subtle, theme-adaptive modern styling
st.markdown(
    """
    <style>
      .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
        max-width: 1180px;
      }
      .hero-wrap {
        padding: 1.4rem 1.6rem;
        border-radius: 16px;
        background: linear-gradient(135deg, rgba(14,165,233,0.14) 0%, rgba(16,185,129,0.10) 100%);
        border: 1px solid rgba(148,163,184,0.22);
        margin-bottom: 1.1rem;
      }
      .hero-title {
        font-size: 2rem;
        font-weight: 800;
        letter-spacing: -0.02em;
        margin: 0;
        line-height: 1.15;
      }
      .hero-sub {
        opacity: 0.82;
        margin: 0.45rem 0 0.85rem 0;
        font-size: 0.98rem;
      }
      .pill-row {
        display: flex;
        flex-wrap: wrap;
        gap: 0.45rem;
      }
      .pill {
        font-size: 0.76rem;
        font-weight: 600;
        padding: 0.24rem 0.65rem;
        border-radius: 999px;
        background: rgba(148,163,184,0.16);
        border: 1px solid rgba(148,163,184,0.28);
      }
      .result-card {
        padding: 1.25rem 1.4rem;
        border-radius: 14px;
        margin-bottom: 1rem;
        border: 1px solid rgba(148,163,184,0.22);
      }
      .result-meta {
        display: flex;
        justify-content: space-between;
        align-items: center;
        gap: 0.75rem;
        margin-bottom: 0.4rem;
        font-size: 0.8rem;
        opacity: 0.85;
      }
      .conf-badge {
        font-weight: 700;
        padding: 0.2rem 0.62rem;
        border-radius: 999px;
        font-size: 0.76rem;
        white-space: nowrap;
        flex-shrink: 0;
      }
      .result-title {
        font-size: 1.75rem;
        font-weight: 800;
        margin: 0.1rem 0 0.3rem 0;
        line-height: 1.15;
      }
      .result-note {
        margin: 0 0 0.6rem 0;
        font-size: 0.95rem;
      }
      .result-action {
        font-size: 0.86rem;
        opacity: 0.88;
        padding-top: 0.55rem;
        border-top: 1px solid rgba(148,163,184,0.22);
      }
      .section-label {
        font-size: 0.78rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        opacity: 0.65;
        margin: 0.6rem 0 0.25rem 0;
      }
    </style>
    """,
    unsafe_allow_html=True,
)

MODEL_PATH = Path("artifacts/aqi_model.joblib")
if not MODEL_PATH.exists():
    st.error("Model artifact not found. Run `python train.py --demo-data` (or `python train.py --csv data/aqi_raw.csv`) first.")
    st.stop()

bundle = joblib.load(MODEL_PATH)
model = bundle["model"]
le = bundle["label_encoder"]
features = list(bundle["features"])
benchmark_df = bundle["benchmark"]

SEVERITY_ORDER = ["Good", "Satisfactory", "Moderate", "Poor", "Very Poor", "Severe"]

ADVISORY = {
    "Good": (
        "#10b981",
        "0–50",
        "Minimal health impact. Air quality is clean.",
        "Safe for all outdoor activities and natural ventilation.",
    ),
    "Satisfactory": (
        "#84cc16",
        "51–100",
        "Minor breathing discomfort for sensitive individuals.",
        "Generally safe outdoors; sensitive groups should monitor symptoms.",
    ),
    "Moderate": (
        "#eab308",
        "101–200",
        "Discomfort for people with lung or heart conditions.",
        "Limit prolonged strenuous outdoor exertion if sensitive.",
    ),
    "Poor": (
        "#f97316",
        "201–300",
        "Breathing discomfort on prolonged exposure for most people.",
        "Reduce outdoor workouts; keep windows closed during peak traffic.",
    ),
    "Very Poor": (
        "#ef4444",
        "301–400",
        "Respiratory illness risk on prolonged exposure.",
        "Avoid outdoor exertion; use N95 masks outdoors and indoor air purifiers.",
    ),
    "Severe": (
        "#a855f7",
        "401–500",
        "Health alert: affects healthy people and impacts those with existing conditions.",
        "Stay indoors with filtered air; avoid all non-essential outdoor travel.",
    ),
}

PRESETS = {
    "Clean Air": {
        "PM2.5": 22.0, "PM10": 38.0, "NO2": 14.0, "NH3": 6.0, "SO2": 7.0, "CO": 12.0, "OZONE": 18.0,
    },
    "Moderate": {
        "PM2.5": 85.0, "PM10": 110.0, "NO2": 40.0, "NH3": 15.0, "SO2": 18.0, "CO": 35.0, "OZONE": 45.0,
    },
    "Severe": {
        "PM2.5": 420.0, "PM10": 465.0, "NO2": 115.0, "NH3": 48.0, "SO2": 58.0, "CO": 105.0, "OZONE": 125.0,
    },
}

DEFAULTS = PRESETS["Moderate"]

# Initialize session state cleanly once
for feat in features:
    skey = f"slider_{feat}"
    if skey not in st.session_state:
        st.session_state[skey] = DEFAULTS.get(feat, 0.0)

if "prediction_input" not in st.session_state:
    st.session_state["prediction_input"] = {f: DEFAULTS.get(f, 0.0) for f in features}
    st.session_state["prediction_source"] = "preset"
    st.session_state["preset_name"] = "Moderate"


def co_ugm3_to_cpcb_subindex(co_ugm3: float) -> float:
    """Convert CO from µg/m³ to an approximate CPCB 8-hr sub-index (0–500)."""
    co_mgm3 = max(0.0, co_ugm3 / 1000.0)
    breakpoints = [
        (0.0, 1.0, 0.0, 50.0),
        (1.0, 2.0, 51.0, 100.0),
        (2.0, 10.0, 101.0, 200.0),
        (10.0, 17.0, 201.0, 300.0),
        (17.0, 34.0, 301.0, 400.0),
    ]
    for c_lo, c_hi, i_lo, i_hi in breakpoints:
        if co_mgm3 <= c_hi:
            return round(i_lo + (co_mgm3 - c_lo) * (i_hi - i_lo) / (c_hi - c_lo), 1)
    return 500.0


def detect_location() -> dict:
    """Detect approximate current location via public IP geolocation (no API key)."""
    try:
        resp = requests.get("https://ipwho.is/", timeout=8)
        resp.raise_for_status()
        data = resp.json()
        if data.get("success"):
            return {
                "city": data.get("city") or "Unknown",
                "region": data.get("region") or "",
                "country": data.get("country") or "",
                "lat": float(data["latitude"]),
                "lon": float(data["longitude"]),
            }
    except Exception:
        pass

    resp = requests.get("https://get.geojs.io/v1/ip/geo.json", timeout=8)
    resp.raise_for_status()
    data = resp.json()
    return {
        "city": data.get("city") or "Unknown",
        "region": data.get("region") or "",
        "country": data.get("country") or "",
        "lat": float(data["latitude"]),
        "lon": float(data["longitude"]),
    }


def fetch_live_air_quality(lat: float, lon: float) -> dict:
    """Fetch current pollutant readings from Open-Meteo Air Quality API (no API key)."""
    resp = requests.get(
        "https://air-quality-api.open-meteo.com/v1/air-quality",
        params={
            "latitude": lat,
            "longitude": lon,
            "current": "pm2_5,pm10,nitrogen_dioxide,sulphur_dioxide,carbon_monoxide,ozone,ammonia,us_aqi",
            "timezone": "auto",
        },
        timeout=10,
    )
    resp.raise_for_status()
    payload = resp.json()
    return {
        "current": payload.get("current", {}),
        "timezone": payload.get("timezone_abbreviation") or payload.get("timezone") or "local",
    }


def get_dominant_pollutant(vals: dict) -> tuple[str, float]:
    valid = {
        k: float(v)
        for k, v in vals.items()
        if v is not None and not (isinstance(v, float) and np.isnan(v))
    }
    if not valid:
        return ("N/A", 0.0)
    dom = max(valid, key=valid.get)
    return (dom, valid[dom])


def apply_preset(name: str) -> None:
    vals = PRESETS[name]
    for feat in features:
        st.session_state[f"slider_{feat}"] = float(vals.get(feat, 0.0))
    st.session_state["prediction_input"] = {f: float(vals.get(f, 0.0)) for f in features}
    st.session_state["prediction_source"] = "preset"
    st.session_state["preset_name"] = name
    st.session_state.pop("live_error", None)


def handle_fetch_location_aqi() -> None:
    st.session_state.pop("live_error", None)
    try:
        loc = detect_location()
        aq = fetch_live_air_quality(loc["lat"], loc["lon"])
        cur = aq["current"]

        raw_map = {
            "PM2.5": cur.get("pm2_5"),
            "PM10": cur.get("pm10"),
            "NO2": cur.get("nitrogen_dioxide"),
            "NH3": cur.get("ammonia"),
            "SO2": cur.get("sulphur_dioxide"),
            "CO": co_ugm3_to_cpcb_subindex(cur["carbon_monoxide"])
            if cur.get("carbon_monoxide") is not None
            else None,
            "OZONE": cur.get("ozone"),
        }

        missing = []
        model_inputs = {}
        for feat in features:
            val = raw_map.get(feat)
            if val is None or (isinstance(val, float) and np.isnan(val)):
                model_inputs[feat] = np.nan
                missing.append(feat)
            else:
                clamped = float(np.clip(round(float(val), 1), 0.0, 500.0))
                model_inputs[feat] = clamped
                st.session_state[f"slider_{feat}"] = clamped

        st.session_state["live_meta"] = {
            "location": loc,
            "time": cur.get("time", "Unknown"),
            "timezone": aq["timezone"],
            "us_aqi": cur.get("us_aqi"),
            "co_raw_ugm3": cur.get("carbon_monoxide"),
            "missing": missing,
        }
        st.session_state["prediction_input"] = model_inputs
        st.session_state["prediction_source"] = "live"
    except Exception as exc:
        st.session_state["live_error"] = f"Could not fetch live AQI for your location: {exc}"


# Hero Header
best_row = benchmark_df.iloc[0]
st.markdown(
    f"""
    <div class="hero-wrap">
      <h1 class="hero-title">Air Quality Severity Classifier</h1>
      <p class="hero-sub">Real-time CPCB severity classification from 7 pollutants — fast CPU inference with live location lookup.</p>
      <div class="pill-row">
        <span class="pill">Best Model: {best_row['Model']}</span>
        <span class="pill">Macro F1: {best_row['Macro_F1']:.4f}</span>
        <span class="pill">6 CPCB Tiers</span>
        <span class="pill">Zero GPU Required</span>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# Live Location CTA Banner
with st.container(border=True):
    cta_left, cta_right = st.columns([2.2, 1.0], vertical_alignment="center")
    with cta_left:
        st.markdown("**Check Air Quality Right Now**")
        st.caption("Detects your approximate location via IP (ipwho.is / geojs.io) and pulls live readings from Open-Meteo — no API key needed.")
    with cta_right:
        st.button(
            "📍 Use My Location",
            type="primary",
            width="stretch",
            on_click=handle_fetch_location_aqi,
        )

    if st.session_state.get("live_error"):
        st.error(st.session_state["live_error"])

    if st.session_state.get("prediction_source") == "live" and st.session_state.get("live_meta"):
        meta = st.session_state["live_meta"]
        loc = meta["location"]
        raw_time = str(meta["time"])
        display_time = raw_time.split("T")[-1] if "T" in raw_time else raw_time
        dom_name, dom_val = get_dominant_pollutant(st.session_state["prediction_input"])

        mc = st.columns(4)
        mc[0].metric("Detected Location", loc["city"])
        mc[1].metric("Open-Meteo US AQI", meta["us_aqi"] if meta["us_aqi"] is not None else "N/A")
        mc[2].metric("Dominant Pollutant", f"{dom_name} ({dom_val:.0f})")
        mc[3].metric("Reading Time", display_time)

        place = ", ".join(part for part in [loc["city"], loc["region"], loc["country"]] if part)
        notes = [f"{place} ({loc['lat']:.2f}, {loc['lon']:.2f}) · {raw_time.replace('T', ' ')} {meta['timezone']}"]
        if meta["co_raw_ugm3"] is not None:
            notes.append(f"CO converted from {meta['co_raw_ugm3']} µg/m³ to CPCB sub-index")
        if meta["missing"]:
            notes.append(f"Missing live {', '.join(meta['missing'])} imputed by model median")
        st.caption(" · ".join(notes))

st.write("")

# Main Interactive Two-Column Dashboard
left_col, right_col = st.columns([1.05, 1.15], gap="large")

with left_col:
    with st.container(border=True):
        st.subheader("Pollutant Inputs")
        st.markdown('<div class="section-label">Quick Presets</div>', unsafe_allow_html=True)
        pcols = st.columns(len(PRESETS))
        for col, pname in zip(pcols, PRESETS.keys()):
            col.button(pname, width="stretch", on_click=apply_preset, args=(pname,))

        st.markdown('<div class="section-label">Particulate Matter <span style="text-transform:none;">(sub-index / µg/m³)</span></div>', unsafe_allow_html=True)
        pm_cols = st.columns(2)
        inputs = {}
        for i, feat in enumerate([f for f in features if f in ("PM2.5", "PM10")]):
            with pm_cols[i % 2]:
                inputs[feat] = st.slider(feat, 0.0, 500.0, step=1.0, key=f"slider_{feat}")

        st.markdown('<div class="section-label">Gaseous Pollutants <span style="text-transform:none;">(sub-index / µg/m³)</span></div>', unsafe_allow_html=True)
        gas_feats = [f for f in features if f not in ("PM2.5", "PM10")]
        gas_cols = st.columns(2)
        for i, feat in enumerate(gas_feats):
            with gas_cols[i % 2]:
                inputs[feat] = st.slider(feat, 0.0, 500.0, step=1.0, key=f"slider_{feat}")

        if st.button("🔍 Predict from Sliders", width="stretch"):
            st.session_state["prediction_input"] = dict(inputs)
            st.session_state["prediction_source"] = "manual"

with right_col:
    active_input = st.session_state["prediction_input"]
    input_df = pd.DataFrame([active_input])[features]
    pred_idx = model.predict(input_df)[0]
    label = le.inverse_transform([pred_idx])[0]
    probs = model.predict_proba(input_df)[0]
    conf = float(np.max(probs)) * 100.0
    dom_name, dom_val = get_dominant_pollutant(active_input)
    color, aqi_range, note, action = ADVISORY.get(label, ("#3b82f6", "—", "", ""))

    src = st.session_state.get("prediction_source")
    if src == "live":
        source_label = "📍 Live Location Reading"
    elif src == "preset":
        source_label = f"⚡ Preset: {st.session_state.get('preset_name', 'Demo')}"
    else:
        source_label = "🎚️ Manual Slider Input"

    st.markdown(
        f"""
        <div class="result-card" style="background: linear-gradient(135deg, {color}26 0%, {color}0c 100%); border-left: 6px solid {color};">
          <div class="result-meta">
            <span>{source_label} · CPCB Range {aqi_range}</span>
            <span class="conf-badge" style="background:{color}33; color:{color};">{conf:.1f}% confidence</span>
          </div>
          <div class="result-title" style="color:{color};">{label}</div>
          <p class="result-note">{note}</p>
          <div class="result-action">
            <strong>Action:</strong> {action}<br/>
            <strong>Dominant driver:</strong> {dom_name} ({dom_val:.1f})
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.container(border=True):
        st.markdown("**Class Probability Distribution**")
        ordered_classes = [c for c in SEVERITY_ORDER if c in list(le.classes_)]
        prob_map = {cls: float(p) for cls, p in zip(le.classes_, probs)}
        prob_df = pd.DataFrame([
            {
                "Severity": c,
                "Probability": prob_map[c],
                "Pct": f"{prob_map[c] * 100:.1f}%",
                "Color": ADVISORY.get(c, ("#3b82f6",))[0],
            }
            for c in ordered_classes
        ])

        bars = (
            alt.Chart(prob_df)
            .mark_bar(cornerRadiusEnd=6, height=22)
            .encode(
                x=alt.X(
                    "Probability:Q",
                    scale=alt.Scale(domain=[0, 1.18]),
                    axis=alt.Axis(values=[0, 0.25, 0.5, 0.75, 1.0], format="%", grid=True, title=None),
                ),
                y=alt.Y("Severity:N", sort=ordered_classes, axis=alt.Axis(title=None)),
                color=alt.Color("Color:N", scale=None, legend=None),
                tooltip=["Severity:N", alt.Tooltip("Probability:Q", format=".2%")],
            )
        )
        labels = (
            alt.Chart(prob_df)
            .mark_text(align="left", baseline="middle", dx=6, fontSize=12, fontWeight="bold", color="#94a3b8")
            .encode(
                x="Probability:Q",
                y=alt.Y("Severity:N", sort=ordered_classes),
                text="Pct:N",
            )
        )
        chart = (bars + labels).properties(height=230).configure_view(strokeWidth=0)
        st.altair_chart(chart, width="stretch", theme="streamlit")

st.write("")

# Bottom Reference & Evaluation Tabs
tab_bench, tab_plots, tab_guide = st.tabs(["Model Benchmark", "Evaluation Plots", "CPCB AQI Scale"])

with tab_bench:
    k1, k2, k3 = st.columns(3)
    k1.metric("Selected Model", str(best_row["Model"]))
    k2.metric("Test Accuracy", f"{best_row['Accuracy'] * 100:.2f}%")
    k3.metric("Macro F1 Score", f"{best_row['Macro_F1']:.4f}")
    st.dataframe(benchmark_df, width="stretch", hide_index=True)

with tab_plots:
    p1, p2 = st.columns(2)
    cm_path = Path("artifacts/confusion_matrix.png")
    fi_path = Path("artifacts/feature_importance.png")
    with p1:
        if cm_path.exists():
            st.image(str(cm_path), caption="Confusion Matrix (Test Split)", width="stretch")
        else:
            st.info("Confusion matrix plot not found.")
    with p2:
        if fi_path.exists():
            st.image(str(fi_path), caption="Pollutant Feature Importance", width="stretch")
        else:
            st.info("Feature importance plot not found.")

with tab_guide:
    guide_md = [
        "| Severity | AQI Range | Health Impact | Recommended Action |",
        "| --- | --- | --- | --- |",
    ]
    for tier, info in ADVISORY.items():
        guide_md.append(f"| **{tier}** | {info[1]} | {info[2]} | {info[3]} |")
    st.markdown("\n".join(guide_md))

st.caption("CPCB AQI Severity Classifier · Powered by scikit-learn, LightGBM, Streamlit & Open-Meteo · Run `python train.py --csv data/aqi_raw.csv` to train on your downloaded AIKosh dataset.")
