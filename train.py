import argparse
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix
from lightgbm import LGBMClassifier

POLLUTANTS = ["PM2.5", "PM10", "NO2", "NH3", "SO2", "CO", "OZONE"]
ARTIFACTS_DIR = Path("artifacts")
ARTIFACTS_DIR.mkdir(exist_ok=True)


def cpcb_aqi_bucket(aqi: float) -> str:
    if aqi <= 50:
        return "Good"
    elif aqi <= 100:
        return "Satisfactory"
    elif aqi <= 200:
        return "Moderate"
    elif aqi <= 300:
        return "Poor"
    elif aqi <= 400:
        return "Very Poor"
    return "Severe"


def generate_demo_data(n_samples: int = 1200) -> pd.DataFrame:
    """Synthetic CPCB-like wide dataset for instant local testing."""
    rng = np.random.default_rng(42)
    base = rng.gamma(shape=2.0, scale=65.0, size=n_samples)
    df = pd.DataFrame({
        "PM2.5": np.clip(base * rng.uniform(0.6, 1.4, n_samples), 5, 500),
        "PM10": np.clip(base * rng.uniform(0.8, 1.8, n_samples), 10, 500),
        "NO2": np.clip(base * rng.uniform(0.15, 0.5, n_samples), 2, 300),
        "NH3": np.clip(base * rng.uniform(0.05, 0.25, n_samples), 1, 200),
        "SO2": np.clip(base * rng.uniform(0.05, 0.3, n_samples), 1, 200),
        "CO": np.clip(base * rng.uniform(0.1, 0.45, n_samples), 1, 200),
        "OZONE": np.clip(base * rng.uniform(0.1, 0.6, n_samples), 2, 300),
    })
    # Introduce realistic ~10% missing sensor readings
    for col in POLLUTANTS:
        mask = rng.random(n_samples) < 0.10
        df.loc[mask, col] = np.nan
    return df


def load_and_prepare(csv_path: Path) -> pd.DataFrame:
    raw = pd.read_csv(csv_path)
    cols = {c.lower().strip(): c for c in raw.columns}

    # Case 1: Standard CPCB/AIKosh long-format CSV
    if "pollutant_id" in cols and "pollutant_avg" in cols:
        p_id = cols["pollutant_id"]
        p_avg = cols["pollutant_avg"]
        raw[p_avg] = pd.to_numeric(raw[p_avg], errors="coerce")
        raw[p_id] = raw[p_id].astype(str).str.upper().str.strip()

        index_cols = [cols[c] for c in ["station", "last_update"] if c in cols]
        if not index_cols:
            index_cols = [cols[c] for c in ["city", "state"] if c in cols]

        wide = (
            raw.pivot_table(index=index_cols, columns=p_id, values=p_avg, aggfunc="mean")
            .reset_index(drop=True)
        )
    else:
        # Case 2: Already wide-format CSV
        wide = raw.rename(columns={c: c.upper().strip() for c in raw.columns})

    for p in POLLUTANTS:
        if p not in wide.columns:
            wide[p] = np.nan
        wide[p] = pd.to_numeric(wide[p], errors="coerce")

    wide = wide[POLLUTANTS].dropna(how="all")
    return wide


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=Path, default=Path("data/aqi_raw.csv"))
    parser.add_argument("--demo-data", action="store_true", help="Run with synthetic CPCB-like data")
    args = parser.parse_args()

    if args.demo_data:
        print("Using synthetic demo data...")
        df = generate_demo_data()
    else:
        if not args.csv.exists():
            raise FileNotFoundError(
                f"{args.csv} not found. Download it from AIKosh or run: python train.py --demo-data"
            )
        print(f"Loading {args.csv}...")
        df = load_and_prepare(args.csv)

    # CPCB overall AQI = max sub-index across available pollutants
    df["AQI_Proxy"] = df[POLLUTANTS].max(axis=1)
    df = df.dropna(subset=["AQI_Proxy"]).copy()
    df["Severity"] = df["AQI_Proxy"].apply(cpcb_aqi_bucket)

    # Drop classes with fewer than 2 samples so stratified split never crashes
    counts = df["Severity"].value_counts()
    valid_classes = counts[counts >= 2].index
    df = df[df["Severity"].isin(valid_classes)].copy()

    X = df[POLLUTANTS]
    le = LabelEncoder()
    y = le.fit_transform(df["Severity"])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    models = {
        "LogisticRegression": Pipeline([
            ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000, class_weight="balanced")),
        ]),
        "RandomForest": Pipeline([
            ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
            ("clf", RandomForestClassifier(
                n_estimators=200, random_state=42, class_weight="balanced", n_jobs=-1
            )),
        ]),
        "LightGBM": Pipeline([
            ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
            ("clf", LGBMClassifier(
                n_estimators=200, learning_rate=0.05, random_state=42,
                class_weight="balanced", n_jobs=-1, verbose=-1
            )),
        ]),
    }

    results = []
    best_name, best_f1, best_pipe = None, -1.0, None

    for name, pipe in models.items():
        pipe.fit(X_train, y_train)
        preds = pipe.predict(X_test)
        acc = accuracy_score(y_test, preds)
        f1 = f1_score(y_test, preds, average="macro")
        results.append({"Model": name, "Accuracy": round(acc, 4), "Macro_F1": round(f1, 4)})

        if f1 > best_f1:
            best_f1 = f1
            best_name = name
            best_pipe = pipe

    results_df = pd.DataFrame(results).sort_values("Macro_F1", ascending=False)
    print("\n=== Model Benchmark ===")
    print(results_df.to_string(index=False))

    # Detailed report for best model
    best_preds = best_pipe.predict(X_test)
    print(f"\nBest Model: {best_name}")
    print(classification_report(y_test, best_preds, target_names=le.classes_))

    # Save Confusion Matrix
    cm = confusion_matrix(y_test, best_preds)
    plt.figure(figsize=(7, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=le.classes_, yticklabels=le.classes_)
    plt.title(f"Confusion Matrix — {best_name}")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.savefig(ARTIFACTS_DIR / "confusion_matrix.png", dpi=150)
    plt.close()

    # Save Feature Importance (for tree models)
    clf = best_pipe.named_steps["clf"]
    if hasattr(clf, "feature_importances_"):
        imp = pd.Series(clf.feature_importances_, index=POLLUTANTS).sort_values()
        plt.figure(figsize=(7, 4))
        imp.plot(kind="barh", color="#2b6cb0")
        plt.title(f"Pollutant Importance — {best_name}")
        plt.xlabel("Importance")
        plt.tight_layout()
        plt.savefig(ARTIFACTS_DIR / "feature_importance.png", dpi=150)
        plt.close()

    # Save bundle for Streamlit
    joblib.dump(
        {"model": best_pipe, "label_encoder": le, "features": POLLUTANTS, "benchmark": results_df},
        ARTIFACTS_DIR / "aqi_model.joblib",
    )
    print(f"\nSaved model and plots to {ARTIFACTS_DIR.resolve()}")


if __name__ == "__main__":
    main()
