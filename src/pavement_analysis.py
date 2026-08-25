"""
Project 6: Pavement Deterioration Modelling & Maintenance Priority Analysis

Input:
    data/raw/nhdot_pavement_condition_2016_2024.csv

Outputs:
    results/tables/
    results/figures/
    data/matched_2024_current.csv
    data/ml_dataset.csv

Run:
    python src/pavement_analysis.py
"""

from pathlib import Path
import re
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


BASE = Path(__file__).resolve().parents[1]
INPUT = BASE / "data" / "raw" / "nhdot_pavement_condition_2016_2024.csv"
TABLES = BASE / "results" / "tables"
FIGURES = BASE / "results" / "figures"
DATA = BASE / "data"

TABLES.mkdir(parents=True, exist_ok=True)
FIGURES.mkdir(parents=True, exist_ok=True)


def normalize_section_id(value):
    if pd.isna(value) or not str(value).strip():
        return np.nan
    match = re.match(r"COND-CCR-\d{4}-(.+)", str(value))
    return match.group(1) if match else str(value)


def robust_normalize(series):
    low = series.quantile(0.01)
    high = series.quantile(0.99)
    if pd.isna(low) or high == low:
        return pd.Series(0.0, index=series.index)
    return ((series.clip(low, high) - low) / (high - low)).fillna(series.median())


def savefig(path):
    plt.tight_layout()
    plt.savefig(path, dpi=160)
    plt.close()


print("=" * 70)
print("PROJECT 6 — PAVEMENT DETERIORATION & MAINTENANCE PRIORITY")
print("=" * 70)

df = pd.read_csv(INPUT, low_memory=False)
print(f"Raw records: {len(df):,}")
print(f"Columns: {len(df.columns):,}")

df["SECTION_KEY"] = df["ELEMENTID"].map(normalize_section_id)

for col in ["IRI_DATE", "RUTTING_DATE", "CRACKING_PERCENT_DATE"]:
    df[col + "_DT"] = pd.to_datetime(df[col], unit="ms", errors="coerce")
    df.loc[df[col + "_DT"].dt.year < 2000, col + "_DT"] = pd.NaT

for col in ["IRI", "RUTTING", "CRACKING_PERCENT", "AADT"]:
    # NHDOT uses -1 for unavailable/invalid measurements.
    df[col] = df[col].where(df[col] >= 0, np.nan)


# ------------------------------------------------------------
# 1. Annual condition summary
# ------------------------------------------------------------

annual_rows = []

for year, group in df.groupby("DATA_YEAR", sort=False):
    annual_rows.append({
        "DATA_YEAR": year,
        "records": len(group),
        "valid_IRI": group["IRI"].notna().sum(),
        "mean_IRI": group["IRI"].mean(),
        "median_IRI": group["IRI"].median(),
        "mean_RUTTING": group["RUTTING"].mean(),
        "mean_CRACKING_PERCENT": group["CRACKING_PERCENT"].mean(),
        "mean_AADT": group["AADT"].mean(),
        "good_pct": (group["IRI_CONDITION"] == "Good").mean() * 100,
        "fair_pct": (group["IRI_CONDITION"] == "Fair").mean() * 100,
        "poor_pct": (group["IRI_CONDITION"] == "Poor").mean() * 100,
        "very_poor_pct": (group["IRI_CONDITION"] == "Very Poor").mean() * 100,
    })

annual = pd.DataFrame(annual_rows)
annual.to_csv(TABLES / "annual_condition_summary.csv", index=False)


# ------------------------------------------------------------
# 2. Current condition distribution
# ------------------------------------------------------------

current = df[df["DATA_YEAR"].astype(str) == "CURRENT"].copy()

condition = (
    current["IRI_CONDITION"]
    .value_counts(dropna=False)
    .rename_axis("Condition")
    .reset_index(name="Count")
)

condition["Percent"] = condition["Count"] / len(current) * 100
condition.to_csv(TABLES / "current_iri_condition_distribution.csv", index=False)


# ------------------------------------------------------------
# 3. 2024 → CURRENT matched sections
# ------------------------------------------------------------

cols = [
    "SECTION_KEY", "IRI", "RUTTING", "CRACKING_PERCENT", "AADT",
    "SURF_TYPE", "FUNCT_SYSTEM_DESCR", "NUM_LANES",
    "IRI_DATE_DT", "RUTTING_DATE_DT", "CRACKING_PERCENT_DATE_DT",
    "LENGTH_MI", "COUNTY_NAME"
]

old = df[df["DATA_YEAR"].astype(str) == "2024"][cols].copy()
new = current[cols].copy()

matched = old.merge(
    new,
    on="SECTION_KEY",
    suffixes=("_2024", "_CURRENT")
)

for metric in ["IRI", "RUTTING", "CRACKING_PERCENT"]:
    years = (
        matched[f"{metric}_DATE_DT_CURRENT"]
        - matched[f"{metric}_DATE_DT_2024"]
    ).dt.total_seconds() / (365.25 * 24 * 3600)

    matched[f"{metric}_YEARS"] = years
    matched[f"{metric}_RATE"] = (
        matched[f"{metric}_CURRENT"] - matched[f"{metric}_2024"]
    ) / years

    # Exclude implausibly short/long comparison intervals.
    matched.loc[
        (years < 0.5) | (years > 3.5) |
        ~np.isfinite(matched[f"{metric}_RATE"]),
        f"{metric}_RATE"
    ] = np.nan

matched.to_csv(DATA / "matched_2024_current.csv", index=False)

deterioration = pd.DataFrame([{
    "matched_sections": len(matched),
    "valid_iri_pairs": int(
        matched[["IRI_2024", "IRI_CURRENT"]].notna().all(axis=1).sum()
    ),
    "valid_rutting_pairs": int(
        matched[["RUTTING_2024", "RUTTING_CURRENT"]].notna().all(axis=1).sum()
    ),
    "valid_cracking_pairs": int(
        matched[
            ["CRACKING_PERCENT_2024", "CRACKING_PERCENT_CURRENT"]
        ].notna().all(axis=1).sum()
    ),
    "median_IRI_change": (
        matched["IRI_CURRENT"] - matched["IRI_2024"]
    ).median(),
    "median_IRI_rate": matched["IRI_RATE"].median(),
    "median_rutting_change": (
        matched["RUTTING_CURRENT"] - matched["RUTTING_2024"]
    ).median(),
    "median_cracking_change": (
        matched["CRACKING_PERCENT_CURRENT"]
        - matched["CRACKING_PERCENT_2024"]
    ).median(),
}])

deterioration.to_csv(
    TABLES / "deterioration_summary.csv",
    index=False
)


# ------------------------------------------------------------
# 4. Maintenance Priority Index
# ------------------------------------------------------------

priority = matched.copy()

priority["IRI_BAD"] = robust_normalize(priority["IRI_CURRENT"])
priority["RUT_BAD"] = robust_normalize(priority["RUTTING_CURRENT"])
priority["CRACK_BAD"] = robust_normalize(
    priority["CRACKING_PERCENT_CURRENT"]
)

priority["IRI_DET"] = robust_normalize(
    priority["IRI_RATE"].clip(lower=0)
)
priority["RUT_DET"] = robust_normalize(
    priority["RUTTING_RATE"].clip(lower=0)
)
priority["CRACK_DET"] = robust_normalize(
    priority["CRACKING_PERCENT_RATE"].clip(lower=0)
)

priority["MPI"] = (
    0.30 * priority["IRI_BAD"]
    + 0.20 * priority["RUT_BAD"]
    + 0.20 * priority["CRACK_BAD"]
    + 0.20 * priority["IRI_DET"]
    + 0.05 * priority["RUT_DET"]
    + 0.05 * priority["CRACK_DET"]
)

priority["PRIORITY"] = pd.cut(
    priority["MPI"],
    bins=[-np.inf, 0.25, 0.50, 0.75, np.inf],
    labels=["Low", "Moderate", "High", "Critical"]
)

route_map = (
    current[["SECTION_KEY", "ROUTE_ID"]]
    .drop_duplicates("SECTION_KEY")
)

priority = priority.merge(
    route_map,
    on="SECTION_KEY",
    how="left"
)

priority_columns = [
    "SECTION_KEY", "ROUTE_ID", "COUNTY_NAME_CURRENT",
    "FUNCT_SYSTEM_DESCR_CURRENT", "SURF_TYPE_CURRENT",
    "IRI_2024", "IRI_CURRENT",
    "RUTTING_2024", "RUTTING_CURRENT",
    "CRACKING_PERCENT_2024", "CRACKING_PERCENT_CURRENT",
    "AADT_CURRENT", "MPI", "PRIORITY"
]

priority[priority_columns].sort_values(
    "MPI", ascending=False
).head(5000).to_csv(
    TABLES / "maintenance_priority_top5000.csv",
    index=False
)

priority_distribution = (
    priority["PRIORITY"]
    .value_counts()
    .reindex(["Low", "Moderate", "High", "Critical"])
    .fillna(0)
    .astype(int)
)

priority_distribution.to_csv(
    TABLES / "maintenance_priority_distribution.csv",
    header=["Count"]
)


# ------------------------------------------------------------
# 5. Statistical correlations
# ------------------------------------------------------------

numeric = current[
    ["IRI", "RUTTING", "CRACKING_PERCENT", "AADT"]
].dropna()

numeric.corr(method="pearson").to_csv(
    TABLES / "current_correlation_matrix.csv"
)


# ------------------------------------------------------------
# 6. ML — predict current IRI
# ------------------------------------------------------------

features = [
    "IRI_2024",
    "RUTTING_2024",
    "CRACKING_PERCENT_2024",
    "AADT_2024",
    "NUM_LANES_2024",
    "SURF_TYPE_2024",
    "FUNCT_SYSTEM_DESCR_2024",
    "COUNTY_NAME_2024",
]

ml = priority[features + ["IRI_CURRENT"]].dropna()
ml.to_csv(DATA / "ml_dataset.csv", index=False)

X = ml[features]
y = ml["IRI_CURRENT"]

categorical = [
    "SURF_TYPE_2024",
    "FUNCT_SYSTEM_DESCR_2024",
    "COUNTY_NAME_2024",
]

numeric_features = [
    c for c in features if c not in categorical
]

preprocessor = ColumnTransformer([
    (
        "numeric",
        SimpleImputer(strategy="median"),
        numeric_features
    ),
    (
        "categorical",
        Pipeline([
            (
                "imputer",
                SimpleImputer(strategy="most_frequent")
            ),
            (
                "onehot",
                OneHotEncoder(handle_unknown="ignore")
            ),
        ]),
        categorical,
    ),
])

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

models = [
    ("Linear Regression", LinearRegression()),
    (
        "Random Forest",
        RandomForestRegressor(
            n_estimators=120,
            min_samples_leaf=2,
            n_jobs=-1,
            random_state=42
        ),
    ),
    (
        "Gradient Boosting",
        GradientBoostingRegressor(
            n_estimators=120,
            max_depth=3,
            learning_rate=0.05,
            random_state=42
        ),
    ),
]

model_rows = []
fitted = {}

for name, model in models:

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("model", model)
    ])

    pipeline.fit(X_train, y_train)
    prediction = pipeline.predict(X_test)

    model_rows.append({
        "Model": name,
        "MAE": mean_absolute_error(y_test, prediction),
        "RMSE": mean_squared_error(
            y_test, prediction
        ) ** 0.5,
        "R2": r2_score(y_test, prediction),
    })

    fitted[name] = (pipeline, prediction)

model_comparison = (
    pd.DataFrame(model_rows)
    .sort_values("RMSE")
)

model_comparison.to_csv(
    TABLES / "model_comparison.csv",
    index=False
)


# ------------------------------------------------------------
# 7. Random Forest feature importance
# ------------------------------------------------------------

rf = fitted["Random Forest"][0]
rf_model = rf.named_steps["model"]
feature_names = rf.named_steps[
    "preprocessor"
].get_feature_names_out()

importance = rf_model.feature_importances_

aggregated = {}

for name, value in zip(feature_names, importance):

    raw_name = name.split("__", 1)[-1]

    for feature in features:
        if (
            raw_name == feature
            or raw_name.startswith(feature + "_")
        ):
            aggregated[feature] = (
                aggregated.get(feature, 0)
                + value
            )
            break

importance_table = (
    pd.DataFrame({
        "Feature": list(aggregated.keys()),
        "Importance": list(aggregated.values())
    })
    .sort_values("Importance", ascending=False)
)

importance_table.to_csv(
    TABLES / "random_forest_feature_importance.csv",
    index=False
)


# ------------------------------------------------------------
# 8. Figures
# ------------------------------------------------------------

plt.figure(figsize=(9, 5))
plt.plot(
    annual["DATA_YEAR"].astype(str),
    annual["mean_IRI"],
    marker="o"
)
plt.xlabel("Dataset year")
plt.ylabel("Mean IRI")
plt.title("Mean Pavement Roughness by Dataset Year")
plt.xticks(rotation=45)
savefig(FIGURES / "01_mean_iri_by_year.png")

plt.figure(figsize=(8, 5))
plt.bar(
    condition["Condition"].astype(str),
    condition["Percent"]
)
plt.xlabel("IRI condition")
plt.ylabel("Percent")
plt.title("Current Pavement Condition Distribution")
plt.xticks(rotation=20)
savefig(FIGURES / "02_current_condition_distribution.png")

plt.figure(figsize=(8, 6))
plt.scatter(
    numeric["AADT"],
    numeric["IRI"],
    s=3,
    alpha=0.2
)
plt.xlabel("AADT")
plt.ylabel("IRI")
plt.title("Traffic Volume vs Pavement Roughness")
savefig(FIGURES / "03_aadt_vs_iri.png")

top = importance_table.head(8).sort_values("Importance")

plt.figure(figsize=(8, 5))
plt.barh(
    top["Feature"],
    top["Importance"]
)
plt.xlabel("Aggregated Random Forest importance")
plt.title("Features Used to Predict Current IRI")
savefig(FIGURES / "04_rf_feature_importance.png")

plt.figure(figsize=(8, 5))
plt.bar(
    priority_distribution.index.astype(str),
    priority_distribution.values
)
plt.xlabel("Maintenance priority")
plt.ylabel("Sections")
plt.title("Maintenance Priority Distribution")
savefig(FIGURES / "05_maintenance_priority_distribution.png")

best_prediction = fitted["Random Forest"][1]

plt.figure(figsize=(7, 7))
plt.scatter(
    y_test,
    best_prediction,
    s=3,
    alpha=0.2
)

minimum = min(y_test.min(), best_prediction.min())
maximum = max(y_test.max(), best_prediction.max())

plt.plot(
    [minimum, maximum],
    [minimum, maximum],
    "--"
)

plt.xlabel("Actual current IRI")
plt.ylabel("Predicted current IRI")
plt.title("Random Forest: Actual vs Predicted IRI")
savefig(FIGURES / "06_actual_vs_predicted_iri.png")


# ------------------------------------------------------------
# 9. Project summary
# ------------------------------------------------------------

best = model_comparison.iloc[0]

summary = {
    "raw_records": int(len(df)),
    "matched_2024_current_sections": int(len(matched)),
    "ml_observations": int(len(ml)),
    "best_model": best["Model"],
    "best_MAE": float(best["MAE"]),
    "best_RMSE": float(best["RMSE"]),
    "best_R2": float(best["R2"]),
    "maintenance_priority_counts": {
        str(k): int(v)
        for k, v in priority_distribution.items()
    },
}

with open(
    TABLES / "project_summary.json",
    "w",
    encoding="utf-8"
) as f:
    json.dump(summary, f, indent=2)

print("\n" + "=" * 70)
print("PROJECT 6 COMPLETE")
print("=" * 70)
print(f"Raw records: {len(df):,}")
print(f"2024 → Current matched sections: {len(matched):,}")
print(f"ML observations: {len(ml):,}")
print("\nModel comparison:")
print(model_comparison.to_string(index=False))
print("\nMaintenance priority:")
print(priority_distribution)
print("\nResults saved to:")
print(TABLES)
print(FIGURES)
