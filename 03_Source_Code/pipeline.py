"""Reproducible analysis pipeline for the health-centre district dataset."""

from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = PROJECT_ROOT / "01_Dataset" / "raw_dataset.csv"
DEFAULT_OUTPUTS = PROJECT_ROOT / "05_Model_Results"
DEFAULT_VISUALIZATIONS = PROJECT_ROOT / "04_Visualizations"
DEFAULT_CLEANED_DATA = PROJECT_ROOT / "01_Dataset" / "cleaned_dataset.csv"

ALIASES = {
    "state": ("state", "statename", "stateut", "stateunionterritory"),
    "district": ("district", "districtname"),
    "location": ("locationtype", "ruralurban", "ruralurbanstatus"),
    "facility_type": (
        "facilitytype",
        "facilitylevel",
        "typeofhealthfacility",
        "typeof facility",
        "healthfacilitytype",
        "facilitycategory",
    ),
    "latitude": ("latitude", "lat", "latitudein", "latitudedms"),
    "longitude": ("longitude", "lon", "long", "longitudedms"),
}

CLUSTER_FEATURES = [
    "Primary_Count",
    "Secondary_Referral_Count",
    "Pct_Rural",
    "Referral_Ratio",
    "SubCen_per_CHC",
]


def _header_key(value: Any) -> str:
    return re.sub(r"[^a-z0-9]", "", str(value).casefold())


def _resolve_columns(frame: pd.DataFrame) -> dict[str, str]:
    by_key = {_header_key(column): str(column) for column in frame.columns}
    resolved: dict[str, str] = {}
    for role, aliases in ALIASES.items():
        for alias in aliases:
            column = by_key.get(_header_key(alias))
            if column is not None:
                resolved[role] = column
                break

    missing = sorted({"state", "district", "location", "facility_type", "latitude", "longitude"} - resolved.keys())
    if missing:
        raise ValueError(
            "The CSV is missing columns needed for the analysis: "
            f"{', '.join(missing)}. Available columns: {', '.join(map(str, frame.columns))}"
        )
    return resolved


def parse_dms(value: Any) -> float:
    """Parse decimal degrees or common DMS strings, including 29.42.0418."""
    if pd.isna(value):
        return np.nan

    text = str(value).strip()
    if not text:
        return np.nan
    try:
        return float(text)
    except ValueError:
        pass

    direction = text[-1:].upper()
    sign = -1 if direction in {"S", "W"} or text.startswith("-") else 1
    text = text.rstrip("NnSsEeWw").replace("−", "-")
    if re.fullmatch(r"-?\d+(?:\.\d+){2,3}", text):
        parts = text.lstrip("-").split(".")
    else:
        parts = re.findall(r"\d+(?:\.\d+)?", text)
    if len(parts) == 4:
        seconds = float(f"{int(parts[2])}.{parts[3]}")
        parts = [parts[0], parts[1], str(seconds)]
    if len(parts) != 3:
        return np.nan

    degrees, minutes = float(parts[0]), float(parts[1])
    seconds_text = parts[2]
    if "." not in seconds_text and len(seconds_text) >= 3:
        seconds_text = f"{int(seconds_text[:-2] or '0')}.{seconds_text[-2:]}"
    seconds = float(seconds_text)
    if minutes >= 60 or seconds >= 60:
        return np.nan
    return sign * (degrees + minutes / 60 + seconds / 3600)


def load_dataset(path: str | Path = DEFAULT_DATA) -> pd.DataFrame:
    """Load the source CSV and report a useful error when it is not present."""
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(
            f"Dataset not found: {source}. Place geocode_health_centre.csv in the project's data folder."
        )
    return pd.read_csv(source, low_memory=False)


def prepare_data(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Deduplicate, omit high-null fields, parse coordinates and apply India filters."""
    columns = _resolve_columns(raw)
    duplicate_count = int(raw.duplicated().sum())
    frame = raw.drop_duplicates().copy()

    excluded = [
        column
        for column in frame.columns
        if _header_key(column) in {"facilityaddress", "ninn"}
    ]
    frame = frame.drop(columns=excluded, errors="ignore")

    frame["Latitude_Decimal"] = frame[columns["latitude"]].map(parse_dms)
    frame["Longitude_Decimal"] = frame[columns["longitude"]].map(parse_dms)
    location = frame[columns["location"]].astype("string").str.strip().str.casefold()
    valid_location = location.isin({"rural", "urban"})
    valid_coordinates = (
        frame["Latitude_Decimal"].between(6, 38)
        & frame["Longitude_Decimal"].between(68, 98)
    )
    valid = valid_location & valid_coordinates
    cleaned = frame.loc[valid].copy()
    cleaned["Location_Type_Clean"] = location.loc[valid].str.title()
    cleaned["Facility_Type_Clean"] = (
        cleaned[columns["facility_type"]].fillna("Unknown").astype(str).str.strip()
    )
    cleaned["State_Clean"] = cleaned[columns["state"]].fillna("Unknown").astype(str).str.strip()
    cleaned["District_Clean"] = cleaned[columns["district"]].fillna("Unknown").astype(str).str.strip()

    audit = {
        "input_rows": len(raw),
        "exact_duplicates_removed": duplicate_count,
        "excluded_columns": excluded,
        "rows_removed_by_filters": int((~valid).sum()),
        "retained_rows": len(cleaned),
        "districts": int(cleaned[["State_Clean", "District_Clean"]].drop_duplicates().shape[0]),
    }
    return cleaned, audit


def _facility_group(value: Any) -> str:
    text = re.sub(r"[^a-z0-9]+", " ", str(value).casefold()).strip()
    if re.search(r"\b(sc|sub cen(?:t(?:er|re)?)?|health sub cen(?:t(?:er|re)?)?)\b", text):
        return "Sub-centres"
    if re.search(r"\b(phc|primary health|urban primary)\b", text):
        return "PHCs"
    if re.search(r"\b(chc|community health)\b", text):
        return "CHCs"
    if re.search(r"\b(sdh|s t h|sub district|sub divisional)\b", text):
        return "Sub-district hospitals"
    if re.search(r"\b(dh|dis h|district hospital)\b", text):
        return "District hospitals"
    if re.search(r"\b(hwc|health and wellness)\b", text):
        return "Health and Wellness Centres"
    return "Other/Unclassified"


def aggregate_districts(cleaned: pd.DataFrame) -> pd.DataFrame:
    """Aggregate facilities by state and district and derive requested features."""
    frame = cleaned.copy()
    frame["Facility_Group"] = frame["Facility_Type_Clean"].map(_facility_group)
    frame["Is_Rural"] = frame["Location_Type_Clean"].eq("Rural").astype(int)
    frame["Is_Urban"] = frame["Location_Type_Clean"].eq("Urban").astype(int)
    groups = frame["Facility_Group"]
    frame["Primary_Facility"] = groups.eq("Sub-centres").astype(int)
    frame["Secondary_Facility"] = groups.isin(
        {"CHCs", "Sub-district hospitals", "District hospitals"}
    ).astype(int)
    frame["Is_SubCentre"] = groups.eq("Sub-centres").astype(int)
    frame["Is_CHC"] = groups.eq("CHCs").astype(int)

    keys = ["State_Clean", "District_Clean"]
    district = frame.groupby(keys, dropna=False).agg(
        Total_Facilities=("Facility_Group", "size"),
        Rural_Count=("Is_Rural", "sum"),
        Urban_Count=("Is_Urban", "sum"),
        Primary_Count=("Primary_Facility", "sum"),
        Secondary_Referral_Count=("Secondary_Facility", "sum"),
        SubCentre_Count=("Is_SubCentre", "sum"),
        CHC_Count=("Is_CHC", "sum"),
    )
    hierarchy = (
        frame.groupby(keys + ["Facility_Group"], dropna=False)
        .size()
        .unstack("Facility_Group", fill_value=0)
    )
    district = district.join(hierarchy, how="left").reset_index()
    district = district.rename(columns={"State_Clean": "State", "District_Clean": "District"})
    district["Pct_Rural"] = district["Rural_Count"].div(district["Total_Facilities"]).mul(100)
    district["Referral_Ratio"] = district["Secondary_Referral_Count"].div(
        district["Primary_Count"].replace(0, np.nan)
    )
    district["SubCen_per_CHC"] = district["SubCentre_Count"].div(
        district["CHC_Count"].replace(0, np.nan)
    )
    return district.sort_values(["State", "District"]).reset_index(drop=True)


def descriptive_statistics(districts: pd.DataFrame) -> pd.DataFrame:
    """Return descriptive statistics for district-scale counts and engineered features."""
    numeric = [
        column
        for column in (
            "Total_Facilities",
            "Rural_Count",
            "Urban_Count",
            *CLUSTER_FEATURES,
        )
        if column in districts.columns
    ]
    return districts[numeric].agg(["mean", "median", "var", "std", "min", "max"]).T.rename_axis(
        "Feature"
    )


def plot_eda(
    cleaned: pd.DataFrame,
    districts: pd.DataFrame,
    output_dir: str | Path = DEFAULT_VISUALIZATIONS,
) -> list[Path]:
    """Save four high-resolution EDA charts and return their paths."""
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")
    paths: list[Path] = []

    state_counts = cleaned.groupby("State_Clean").size().nlargest(10).sort_values()
    fig, ax = plt.subplots(figsize=(10, 6))
    state_counts.plot.barh(ax=ax, color="#2878B5")
    ax.set(title="Top 10 States by Geocoded Facility Count", xlabel="Facilities", ylabel="State")
    fig.tight_layout()
    path = output / "top_10_states.png"
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    paths.append(path)

    hierarchy = cleaned["Facility_Type_Clean"].map(_facility_group).value_counts()
    hierarchy = hierarchy.reindex(
        [
            "Sub-centres",
            "PHCs",
            "Health and Wellness Centres",
            "CHCs",
            "Sub-district hospitals",
            "District hospitals",
            "Other/Unclassified",
        ],
        fill_value=0,
    )
    fig, ax = plt.subplots(figsize=(10, 6))
    hierarchy.plot.bar(ax=ax, color="#43A047")
    ax.set_yscale("log")
    ax.set(title="Facility Hierarchy (log scale)", xlabel="Facility group", ylabel="Count (log scale)")
    ax.tick_params(axis="x", rotation=30)
    fig.tight_layout()
    path = output / "facility_hierarchy.png"
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    paths.append(path)

    fig, ax = plt.subplots(figsize=(9, 8))
    sns.scatterplot(
        data=cleaned,
        x="Longitude_Decimal",
        y="Latitude_Decimal",
        hue="Location_Type_Clean",
        alpha=0.28,
        s=9,
        linewidth=0,
        ax=ax,
    )
    ax.set(
        xlim=(68, 98),
        ylim=(6, 38),
        title="Geospatial Distribution of Health Facilities (India bounds)",
        xlabel="Longitude",
        ylabel="Latitude",
    )
    ax.set_aspect("equal", adjustable="box")
    fig.tight_layout()
    path = output / "india_geospatial_scatter.png"
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    paths.append(path)

    tiers = districts[["Total_Facilities", "Pct_Rural"]].copy()
    tier_labels = ["Small", "Medium", "Large"]
    tiers["District_Tier"] = pd.qcut(
        tiers["Total_Facilities"].rank(method="first"),
        q=3,
        labels=tier_labels,
    )
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.boxplot(data=tiers, x="District_Tier", y="Pct_Rural", color="#E69F00", ax=ax)
    ax.set(
        title="District Tiers: Rural Facility Share",
        xlabel="District tier (by total facilities)",
        ylabel="Rural facilities (%)",
    )
    fig.tight_layout()
    path = output / "district_tier_boxplots.png"
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    paths.append(path)
    return paths


def cluster_districts(
    districts: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Score K=2..7 and fit a standardized three-cluster K-Means model."""
    if len(districts) < 8:
        raise ValueError("At least 8 districts are needed to evaluate K-Means for K=2..7.")
    features = districts[CLUSTER_FEATURES].replace([np.inf, -np.inf], np.nan)
    features = features.fillna(features.median()).fillna(0)
    if len(features.drop_duplicates()) < 7:
        raise ValueError(
            "K-Means evaluation for K=2..7 requires at least 7 distinct district feature profiles."
        )
    scaler = StandardScaler()
    scaled = scaler.fit_transform(features)

    scores: list[dict[str, float | int]] = []
    for k in range(2, 8):
        model = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = model.fit_predict(scaled)
        scores.append(
            {
                "K": k,
                "Inertia": float(model.inertia_),
                "Silhouette": float(silhouette_score(scaled, labels)),
            }
        )
    evaluation = pd.DataFrame(scores)

    final_model = KMeans(n_clusters=3, random_state=42, n_init=10)
    clustered = districts.copy()
    clustered["Cluster_ID"] = final_model.fit_predict(scaled)
    profiles = clustered.groupby("Cluster_ID")[CLUSTER_FEATURES].mean()
    urban_cluster = profiles["Pct_Rural"].idxmin()
    remaining = profiles.drop(index=urban_cluster)
    deficient_cluster = remaining["Referral_Ratio"].idxmin()
    moderate_cluster = remaining.index.difference([deficient_cluster])[0]
    names = {
        urban_cluster: "Urban Hubs",
        moderate_cluster: "Moderate Rural",
        deficient_cluster: "Referral-Deficient Rural Districts",
    }
    clustered["Cluster_Name"] = clustered["Cluster_ID"].map(names)
    profile_table = clustered.groupby("Cluster_Name")[CLUSTER_FEATURES].mean()
    profile_table["District_Count"] = clustered.groupby("Cluster_Name").size()
    return evaluation, clustered, profile_table


def save_cluster_evaluation(evaluation: pd.DataFrame, output_dir: str | Path) -> Path:
    """Save the elbow and silhouette comparison as a high-resolution chart."""
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    sns.lineplot(data=evaluation, x="K", y="Inertia", marker="o", ax=axes[0])
    axes[0].set(title="Elbow Method", ylabel="Within-cluster sum of squares")
    sns.lineplot(data=evaluation, x="K", y="Silhouette", marker="o", ax=axes[1])
    axes[1].set(title="Silhouette Score", ylabel="Silhouette")
    fig.tight_layout()
    path = output / "kmeans_evaluation.png"
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_clusters(clustered: pd.DataFrame, output_dir: str | Path) -> Path:
    """Plot the K=3 district clusters: PCA view and rural share vs sub-centre count."""
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    features = clustered[CLUSTER_FEATURES].replace([np.inf, -np.inf], np.nan)
    features = features.fillna(features.median()).fillna(0)
    scaled = StandardScaler().fit_transform(features)
    pca = PCA(n_components=2, random_state=42)
    components = pca.fit_transform(scaled)
    plot_df = clustered.copy()
    plot_df["PC1"], plot_df["PC2"] = components[:, 0], components[:, 1]
    order = ["Moderate Rural", "Referral-Deficient Rural Districts", "Urban Hubs"]
    palette = {"Moderate Rural": "#1f77b4", "Referral-Deficient Rural Districts": "#ff7f0e", "Urban Hubs": "#2ca02c"}
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.8))
    sns.scatterplot(data=plot_df, x="PC1", y="PC2", hue="Cluster_Name", hue_order=order,
                    palette=palette, s=40, alpha=0.75, ax=axes[0])
    axes[0].set(
        title="K-Means Clusters (K=3) in PCA View",
        xlabel=f"PC1 ({pca.explained_variance_ratio_[0] * 100:.1f}% variance)",
        ylabel=f"PC2 ({pca.explained_variance_ratio_[1] * 100:.1f}% variance)",
    )
    axes[0].legend(title="Cluster", fontsize=8)
    sns.scatterplot(data=plot_df, x="Pct_Rural", y="Primary_Count", hue="Cluster_Name", hue_order=order,
                    palette=palette, s=40, alpha=0.75, ax=axes[1], legend=False)
    axes[1].set(
        title="Clusters by Rural Share and Sub-centre Count",
        xlabel="Rural facilities (%)",
        ylabel="Primary_Count (sub-centres)",
    )
    fig.tight_layout()
    path = output / "cluster_scatter.png"
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return path


def run_pipeline(
    data_path: str | Path = DEFAULT_DATA,
    output_dir: str | Path = DEFAULT_OUTPUTS,
    visualization_dir: str | Path = DEFAULT_VISUALIZATIONS,
    cleaned_data_path: str | Path = DEFAULT_CLEANED_DATA,
) -> dict[str, Any]:
    """Run all analysis stages and persist the district table and plots."""
    raw = load_dataset(data_path)
    cleaned, audit = prepare_data(raw)
    cleaned_path = Path(cleaned_data_path)
    cleaned_path.parent.mkdir(parents=True, exist_ok=True)
    cleaned.to_csv(cleaned_path, index=False)
    districts = aggregate_districts(cleaned)
    evaluation, clustered, profiles = cluster_districts(districts)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    visualizations = Path(visualization_dir)
    visualizations.mkdir(parents=True, exist_ok=True)
    summary_path = output / "district_summary.csv"
    clustered.to_csv(summary_path, index=False)
    evaluation_path = output / "evaluation_metrics.csv"
    evaluation.to_csv(evaluation_path, index=False)
    profiles_path = output / "cluster_profiles.csv"
    profiles.to_csv(profiles_path)
    plot_paths = plot_eda(cleaned, clustered, visualizations)
    evaluation_plot_path = save_cluster_evaluation(evaluation, visualizations)
    cluster_plot_path = plot_clusters(clustered, visualizations)
    stats = descriptive_statistics(clustered)

    k3_silhouette = evaluation.loc[evaluation["K"].eq(3), "Silhouette"].iloc[0]
    best = evaluation.loc[evaluation["Silhouette"].idxmax()]
    cluster_counts = clustered["Cluster_Name"].value_counts()
    result_lines = [
        "Geocoded Public Health Centres of India - model results",
        f"Input records: {audit['input_rows']:,}",
        f"Exact duplicates removed: {audit['exact_duplicates_removed']:,}",
        f"Rows removed by geographic/location filters: {audit['rows_removed_by_filters']:,}",
        f"Retained records: {audit['retained_rows']:,}",
        f"State-district groups: {len(clustered):,}",
        f"K=3 silhouette score: {k3_silhouette:.4f}",
        f"Highest tested silhouette: K={int(best['K'])}, score={best['Silhouette']:.4f}",
        "K=3 cluster counts:",
    ]
    result_lines.extend(
        f"  {name}: {int(count):,}" for name, count in cluster_counts.items()
    )
    (output / "model_results.txt").write_text(
        "\n".join(result_lines) + "\n", encoding="utf-8"
    )

    print("Preparation audit:")
    for key, value in audit.items():
        print(f"  {key}: {value}")
    print(f"\nDistricts aggregated: {len(clustered)}")
    print(f"District summary: {summary_path}")
    print("\nDescriptive statistics:")
    print(stats.round(4).to_string())
    print("\nK-Means evaluation (K=2..7):")
    print(evaluation.round(4).to_string(index=False))
    print(f"\nK=3 silhouette score: {k3_silhouette:.4f}")
    print("\nK=3 cluster profiles:")
    print(profiles.round(3).to_string())
    print("\nCharts:")
    for path in [*plot_paths, evaluation_plot_path, cluster_plot_path]:
        print(f"  {path}")
    return {
        "raw": raw,
        "cleaned": cleaned,
        "audit": audit,
        "districts": clustered,
        "statistics": stats,
        "evaluation": evaluation,
        "cluster_profiles": profiles,
        "plots": [*plot_paths, evaluation_plot_path, cluster_plot_path],
        "summary_path": summary_path,
        "evaluation_path": evaluation_path,
        "profiles_path": profiles_path,
        "cleaned_path": cleaned_path,
        "visualizations_dir": visualizations,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA, help="Input CSV path")
    parser.add_argument(
        "--output-dir", type=Path, default=DEFAULT_OUTPUTS, help="Model-results folder"
    )
    parser.add_argument(
        "--visualization-dir",
        type=Path,
        default=DEFAULT_VISUALIZATIONS,
        help="Visualization folder",
    )
    parser.add_argument(
        "--cleaned-data",
        type=Path,
        default=DEFAULT_CLEANED_DATA,
        help="Path for cleaned facility data",
    )
    args = parser.parse_args()
    run_pipeline(args.data, args.output_dir, args.visualization_dir, args.cleaned_data)


if __name__ == "__main__":
    main()
