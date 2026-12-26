from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import seaborn as sns


BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "Titanic-Dataset.csv"
OUTPUT_DIR = BASE_DIR / "outputs"
CHARTS_DIR = OUTPUT_DIR / "charts"

# Colorblind-safe Okabe-Ito inspired palette
NAVY = "#1B365D"
SLATE = "#4A6FA5"
BLUE = "#0072B2"
VERMILION = "#D55E00"
TEAL = "#009E73"
AMBER = "#E69F00"
GRAY = "#64748B"

SURVIVAL_PALETTE = {0: VERMILION, 1: BLUE}
SURVIVAL_LABEL_PALETTE = {"Did Not Survive (0)": VERMILION, "Survived (1)": BLUE}

TITLE_ORDER = ["Mrs", "Miss", "Master", "Rare", "Mr"]
AGE_GROUP_BINS = [0, 12, 18, 35, 60, 80]
AGE_GROUP_LABELS = [
    "Child (0-12)",
    "Teen (13-18)",
    "Young Adult (19-35)",
    "Adult (36-60)",
    "Senior (61-80)",
]
FARE_Q_LABELS = [
    "Q1 (<=7.91)",
    "Q2 (7.91-14.45)",
    "Q3 (14.45-31.00)",
    "Q4 (>31.00)",
]


def configure_plotting() -> None:
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.5,
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
            "legend.fontsize": 9.5,
            "grid.alpha": 0.35,
        }
    )


def load_and_audit(data_path: Path) -> pd.DataFrame:
    if not data_path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {data_path}. Place Titanic-Dataset.csv in the project root."
        )

    df = pd.read_csv(data_path)

    print("=" * 72)
    print("1. DATASET SCHEMA & MISSINGNESS AUDIT")
    print("=" * 72)
    print(f"Shape: {df.shape[0]} rows x {df.shape[1]} columns")
    print(f"Exact duplicate rows: {df.duplicated().sum()}")
    print("\nColumn Data Types & Non-Null Counts:")
    schema_df = pd.DataFrame(
        {
            "Dtype": df.dtypes.astype(str),
            "Non_Null": df.notna().sum(),
            "Missing": df.isna().sum(),
            "Missing_Pct": (df.isna().mean() * 100).round(2),
            "Unique": df.nunique(dropna=True),
        }
    )
    print(schema_df.to_string())

    print("\nAge Missingness by (Pclass, Sex) — demonstrates MAR skew toward 3rd class:")
    age_miss = (
        df.assign(Age_Missing=df["Age"].isna())
        .groupby(["Pclass", "Sex"], observed=False)["Age_Missing"]
        .agg(Missing_Count="sum", Total="count", Missing_Rate=lambda s: round(s.mean() * 100, 1))
        .reset_index()
        .sort_values("Missing_Rate", ascending=False)
    )
    print(age_miss.to_string(index=False))

    print("\nRows with Missing Embarked (n=2):")
    embarked_missing = df[df["Embarked"].isna()][
        ["PassengerId", "Survived", "Pclass", "Name", "Sex", "Ticket", "Fare", "Cabin"]
    ]
    print(embarked_missing.to_string(index=False))

    zero_fare = df[df["Fare"] == 0.0]
    print(f"\nZero-Fare Records Retained (Fare == 0.0): n = {len(zero_fare)}")
    print(
        zero_fare[
            ["PassengerId", "Survived", "Pclass", "Name", "Sex", "Age", "Ticket", "Embarked"]
        ].to_string(index=False)
    )

    return df


def engineer_features(raw_df: pd.DataFrame) -> pd.DataFrame:
    df = raw_df.copy()

    # Extract formal social title from passenger name and consolidate synonyms/rare titles
    raw_titles = df["Name"].str.extract(r",\s*([^\.]+)\.", expand=False).str.strip()
    title_map = {"Mlle": "Miss", "Ms": "Miss", "Mme": "Mrs"}
    normalized_titles = raw_titles.replace(title_map)
    common_titles = {"Mr", "Miss", "Mrs", "Master"}
    df["TitleGroup"] = normalized_titles.where(normalized_titles.isin(common_titles), "Rare")

    df["FamilySize"] = df["SibSp"] + df["Parch"] + 1
    df["IsAlone"] = (df["FamilySize"] == 1).astype(int)

    # Cabin strings are 77.10% missing; preserve missingness signal instead of imputing strings
    df["HasCabin"] = df["Cabin"].notna().astype(int)
    df["Deck"] = df["Cabin"].str[0].fillna("Unknown")

    # Bin non-null Age directly so missing ages are not distorted by imputation in group statistics
    df["AgeGroup"] = pd.cut(
        df["Age"],
        bins=AGE_GROUP_BINS,
        labels=AGE_GROUP_LABELS,
        include_lowest=True,
    )

    df["FareQ"] = pd.qcut(df["Fare"], q=4, labels=FARE_Q_LABELS)

    # Fill the two missing Embarked rows with mode 'S' in a separate column, keeping raw Embarked intact
    embarked_mode = df["Embarked"].mode().iloc[0]
    df["Embarked_Clean"] = df["Embarked"].fillna(embarked_mode)

    # Group-median imputation by (Pclass, Sex) avoids shifting 3rd-class ages upward toward the global median (28.0)
    group_medians = df.groupby(["Pclass", "Sex"])["Age"].transform("median")
    df["Age_Imputed"] = df["Age"].fillna(group_medians)

    global_age_median = df["Age"].median()
    print("\n" + "=" * 72)
    print("2. FEATURE ENGINEERING & IMPUTATION DIAGNOSTICS")
    print("=" * 72)
    print(f"Global Age Median: {global_age_median:.2f} (not used for imputation to avoid 3rd-class bias)")
    print("Group Medians Used for Age_Imputed (Pclass, Sex):")
    print(df.groupby(["Pclass", "Sex"])["Age"].median().unstack().round(2).to_string())
    print(f"Embarked mode used for Embarked_Clean: '{embarked_mode}'")

    return df


def summarize_group(df: pd.DataFrame, group_col: str, factor_name: str, order: list | None = None) -> pd.DataFrame:
    subset = df.dropna(subset=[group_col])
    grouped = (
        subset.groupby(group_col, observed=False)["Survived"]
        .agg(Total="count", Survived="sum")
        .reset_index()
    )
    grouped["Did_Not_Survive"] = grouped["Total"] - grouped["Survived"]
    grouped["Survival_Rate_Pct"] = (grouped["Survived"] / grouped["Total"] * 100).round(2)
    grouped = grouped.rename(columns={group_col: "Category"})
    grouped["Category"] = grouped["Category"].astype(str)
    if order is not None:
        order_map = {str(k): i for i, k in enumerate(order)}
        grouped = grouped.sort_values("Category", key=lambda s: s.map(order_map))
    grouped.insert(0, "Factor", factor_name)
    return grouped[["Factor", "Category", "Total", "Survived", "Did_Not_Survive", "Survival_Rate_Pct"]]


def build_summary_tables(df: pd.DataFrame) -> pd.DataFrame:
    overall = pd.DataFrame(
        [
            {
                "Factor": "Overall",
                "Category": "All Passengers",
                "Total": int(len(df)),
                "Survived": int(df["Survived"].sum()),
                "Did_Not_Survive": int((df["Survived"] == 0).sum()),
                "Survival_Rate_Pct": round(df["Survived"].mean() * 100, 2),
            }
        ]
    )

    pclass_sex_df = df.assign(
        Pclass_Sex=df["Pclass"].astype(str) + " Class - " + df["Sex"].str.title()
    )
    pclass_sex_order = [
        "1 Class - Female",
        "1 Class - Male",
        "2 Class - Female",
        "2 Class - Male",
        "3 Class - Female",
        "3 Class - Male",
    ]

    embarked_with_nan = df.assign(Embarked_Raw=df["Embarked"].fillna("NaN"))

    tables = [
        overall,
        summarize_group(df, "Sex", "Sex", order=["female", "male"]),
        summarize_group(df, "Pclass", "Pclass", order=[1, 2, 3]),
        summarize_group(pclass_sex_df, "Pclass_Sex", "Pclass x Sex", order=pclass_sex_order),
        summarize_group(embarked_with_nan, "Embarked_Raw", "Embarked", order=["C", "Q", "S", "NaN"]),
        summarize_group(df, "TitleGroup", "TitleGroup", order=TITLE_ORDER),
        summarize_group(df, "FamilySize", "FamilySize"),
        summarize_group(df, "IsAlone", "IsAlone", order=[0, 1]),
        summarize_group(df, "HasCabin", "HasCabin", order=[1, 0]),
        summarize_group(df, "AgeGroup", "AgeGroup (n=714)", order=AGE_GROUP_LABELS),
        summarize_group(df, "FareQ", "FareQ", order=FARE_Q_LABELS),
    ]
    summary_df = pd.concat(tables, ignore_index=True)

    print("\n" + "=" * 72)
    print("3. SURVIVAL SUMMARY TABLES")
    print("=" * 72)
    print(summary_df.to_string(index=False))

    print("\nAge Statistics by Survived (non-null n=714):")
    age_stats = df.dropna(subset=["Age"]).groupby("Survived")["Age"].agg(["count", "mean", "median", "std", "min", "max"]).round(2)
    print(age_stats.to_string())

    print("\nFare Statistics by Survived (n=891):")
    fare_stats = df.groupby("Survived")["Fare"].agg(["count", "mean", "median", "std", "min", "max"]).round(2)
    print(fare_stats.to_string())

    print("\nFare Mean & Median by Pclass:")
    fare_pclass = df.groupby("Pclass")["Fare"].agg(["count", "mean", "median"]).round(2)
    print(fare_pclass.to_string())

    print("\nClass Composition (%) by Embarked Port (confounding check):")
    emb_pclass = pd.crosstab(df["Embarked"].fillna("NaN"), df["Pclass"], normalize="index").mul(100).round(2)
    print(emb_pclass.to_string())

    return summary_df


def run_hypothesis_tests(df: pd.DataFrame) -> pd.DataFrame:
    results = []

    chi_features = [
        ("TitleGroup", df, "Strongest categorical association with survival"),
        ("Sex", df, "Large survival gap between female (74.20%) and male (18.89%) passengers"),
        ("Pclass", df, "Higher ticket class strongly associated with higher survival"),
        ("HasCabin", df, "Recorded cabin indicator strongly associated with survival"),
        ("IsAlone", df, "Passengers traveling with family survived at higher rates than solo travelers"),
        ("Embarked", df.dropna(subset=["Embarked"]), "Port differences statistically significant; confounded by Pclass mix"),
    ]

    for feature, subset, interpretation in chi_features:
        ct = pd.crosstab(subset[feature], subset["Survived"])
        chi2, p_val, dof, _ = stats.chi2_contingency(ct)
        results.append(
            {
                "Feature": feature,
                "Test": "Chi-Square",
                "Sample_Size": int(len(subset)),
                "Statistic": round(float(chi2), 2),
                "DOF": str(int(dof)),
                "P_Value": float(p_val),
                "P_Value_Formatted": f"{p_val:.3e}" if p_val < 0.001 else f"{p_val:.4f}",
                "Significant_at_0_05": "Yes" if p_val < 0.05 else "No",
                "Interpretation": interpretation,
            }
        )

    # Mann-Whitney U tests use non-null distributions; non-parametric due to right-skewed Fare and non-normal Age
    fare_surv = df.loc[df["Survived"] == 1, "Fare"]
    fare_dead = df.loc[df["Survived"] == 0, "Fare"]
    u_fare, p_fare = stats.mannwhitneyu(fare_surv, fare_dead, alternative="two-sided")
    results.append(
        {
            "Feature": "Fare",
            "Test": "Mann-Whitney U",
            "Sample_Size": int(len(df)),
            "Statistic": round(float(u_fare), 1),
            "DOF": "-",
            "P_Value": float(p_fare),
            "P_Value_Formatted": f"{p_fare:.3e}",
            "Significant_at_0_05": "Yes" if p_fare < 0.05 else "No",
            "Interpretation": "Survivors paid significantly higher fares (median 26.00 vs 10.50)",
        }
    )

    age_valid = df.dropna(subset=["Age"])
    age_surv = age_valid.loc[age_valid["Survived"] == 1, "Age"]
    age_dead = age_valid.loc[age_valid["Survived"] == 0, "Age"]
    u_age, p_age = stats.mannwhitneyu(age_surv, age_dead, alternative="two-sided")
    results.append(
        {
            "Feature": "Age",
            "Test": "Mann-Whitney U",
            "Sample_Size": int(len(age_valid)),
            "Statistic": round(float(u_age), 1),
            "DOF": "-",
            "P_Value": float(p_age),
            "P_Value_Formatted": f"{p_age:.4f}",
            "Significant_at_0_05": "Yes" if p_age < 0.05 else "No",
            "Interpretation": "Not significant overall; effect concentrated in children (0-12) and seniors (61-80)",
        }
    )

    tests_df = pd.DataFrame(results)
    print("\n" + "=" * 72)
    print("4. STATISTICAL HYPOTHESIS TESTS (alpha = 0.05)")
    print("=" * 72)
    print(
        tests_df[
            ["Feature", "Test", "Sample_Size", "Statistic", "DOF", "P_Value_Formatted", "Significant_at_0_05"]
        ].to_string(index=False)
    )
    return tests_df


def plot_01_missingness_and_overall(raw_df: pd.DataFrame, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))

    # Audit strictly the original 12 columns so engineered AgeGroup does not duplicate Age missingness
    miss = raw_df.isna().sum()
    miss = miss[miss > 0].sort_values(ascending=True)
    miss_pct = (miss / len(raw_df)) * 100

    ax0 = axes[0]
    bars = ax0.barh(miss.index, miss_pct.values, color=[SLATE, AMBER, VERMILION], height=0.52)
    for bar, count, pct in zip(bars, miss.values, miss_pct.values):
        ax0.text(
            bar.get_width() + 1.5,
            bar.get_y() + bar.get_height() / 2,
            f"{count} ({pct:.2f}%)",
            va="center",
            ha="left",
            fontsize=9.5,
            fontweight="bold",
            color="#1E293B",
        )
    ax0.set_xlim(0, 96)
    ax0.set_xlabel("Missing Values (% of n=891)")
    ax0.set_title("Missingness by Column (n=891)")
    sns.despine(ax=ax0, top=True, right=True)

    ax1 = axes[1]
    counts = raw_df["Survived"].value_counts().reindex([0, 1])
    labels = ["Did Not Survive (0)", "Survived (1)"]
    pcts = (counts / len(raw_df)) * 100
    bars1 = ax1.bar(labels, counts.values, color=[VERMILION, BLUE], width=0.52)
    for bar, count, pct in zip(bars1, counts.values, pcts.values):
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 14,
            f"{count} ({pct:.2f}%)",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
            color="#1E293B",
        )
    ax1.set_ylim(0, 645)
    ax1.set_ylabel("Passenger Count")
    ax1.set_title("Overall Passenger Survival Breakdown (n=891)")
    sns.despine(ax=ax1, top=True, right=True)

    fig.tight_layout(w_pad=3.0)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_02_sex_and_pclass(df: pd.DataFrame, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.9))

    ax0 = axes[0]
    plot_df = (
        df.groupby(["Pclass", "Sex"])["Survived"]
        .agg(Rate=lambda s: s.mean() * 100, Survived="sum", Total="count")
        .reset_index()
    )
    plot_df["Pclass_Label"] = plot_df["Pclass"].map({1: "1st Class", 2: "2nd Class", 3: "3rd Class"})
    plot_df["Sex_Label"] = plot_df["Sex"].str.title()

    sns.barplot(
        data=plot_df,
        x="Pclass_Label",
        y="Rate",
        hue="Sex_Label",
        hue_order=["Female", "Male"],
        palette={"Female": BLUE, "Male": VERMILION},
        errorbar=None,
        ax=ax0,
    )
    for container in ax0.containers:
        labels = [f"{bar.get_height():.1f}%" for bar in container]
        ax0.bar_label(container, labels=labels, padding=3, fontsize=9, fontweight="bold")

    ax0.set_ylim(0, 112)
    ax0.set_xlabel("Passenger Class")
    ax0.set_ylabel("Survival Rate (%)")
    ax0.set_title("Survival Rate by Class and Sex (n=891)")
    ax0.legend(title="Sex", frameon=True, loc="upper right")
    sns.despine(ax=ax0, top=True, right=True)

    ax1 = axes[1]
    rate_pivot = df.pivot_table(index="Pclass", columns="Sex", values="Survived", aggfunc="mean") * 100
    surv_pivot = df.pivot_table(index="Pclass", columns="Sex", values="Survived", aggfunc="sum")
    cnt_pivot = df.pivot_table(index="Pclass", columns="Sex", values="Survived", aggfunc="count")

    rate_pivot = rate_pivot[["female", "male"]]
    surv_pivot = surv_pivot[["female", "male"]]
    cnt_pivot = cnt_pivot[["female", "male"]]

    annot_labels = pd.DataFrame(index=rate_pivot.index, columns=rate_pivot.columns, dtype=object)
    for r in rate_pivot.index:
        for c in rate_pivot.columns:
            annot_labels.loc[r, c] = (
                f"{rate_pivot.loc[r, c]:.2f}%\n({int(surv_pivot.loc[r, c])}/{int(cnt_pivot.loc[r, c])})"
            )

    sns.heatmap(
        rate_pivot,
        annot=annot_labels,
        fmt="",
        cmap="YlGnBu",
        vmin=0,
        vmax=100,
        linewidths=1.0,
        linecolor="white",
        cbar_kws={"label": "Survival Rate (%)"},
        annot_kws={"fontsize": 10, "fontweight": "bold"},
        ax=ax1,
    )
    ax1.set_xticklabels(["Female", "Male"], rotation=0)
    ax1.set_yticklabels(["1st Class", "2nd Class", "3rd Class"], rotation=0)
    ax1.set_xlabel("Sex")
    ax1.set_ylabel("Passenger Class")
    ax1.set_title("Pclass x Sex Survival Heatmap: Rate (k/n), n=891")

    fig.tight_layout(w_pad=3.0)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_03_age_and_fare(df: pd.DataFrame, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.9))

    ax0 = axes[0]
    age_df = df.dropna(subset=["Age"]).copy()
    age_df["Outcome"] = age_df["Survived"].map({0: "Did Not Survive (0)", 1: "Survived (1)"})

    sns.histplot(
        data=age_df,
        x="Age",
        hue="Outcome",
        hue_order=["Did Not Survive (0)", "Survived (1)"],
        palette=SURVIVAL_LABEL_PALETTE,
        bins=24,
        kde=True,
        alpha=0.42,
        edgecolor="white",
        ax=ax0,
    )
    surv_age_mean = age_df.loc[age_df["Survived"] == 1, "Age"].mean()
    dead_age_mean = age_df.loc[age_df["Survived"] == 0, "Age"].mean()
    ax0.axvline(surv_age_mean, color=BLUE, linestyle="--", linewidth=1.4)
    ax0.axvline(dead_age_mean, color=VERMILION, linestyle=":", linewidth=1.6)
    legend_handles = [
        Patch(facecolor=VERMILION, alpha=0.5, edgecolor="white", label="Did Not Survive (0)"),
        Patch(facecolor=BLUE, alpha=0.5, edgecolor="white", label="Survived (1)"),
        Line2D([0], [0], color=VERMILION, linestyle=":", linewidth=1.6, label=f"Non-Survived Mean ({dead_age_mean:.2f})"),
        Line2D([0], [0], color=BLUE, linestyle="--", linewidth=1.4, label=f"Survived Mean ({surv_age_mean:.2f})"),
    ]
    ax0.set_xlabel("Age (Years)")
    ax0.set_ylabel("Passenger Count")
    ax0.set_title("Age Distribution by Survival (Non-Null n=714)")
    ax0.legend(handles=legend_handles, frameon=True, fontsize=8.3, loc="upper right")
    sns.despine(ax=ax0, top=True, right=True)

    ax1 = axes[1]
    # log1p scaling compresses extreme high fares (up to 512.33) while preserving zero-fare rows at 0.0
    fare_df = df.assign(
        LogFare=np.log1p(df["Fare"]),
        Pclass_Label=df["Pclass"].map({1: "1st Class", 2: "2nd Class", 3: "3rd Class"}),
        Outcome=df["Survived"].map({0: "Did Not Survive (0)", 1: "Survived (1)"}),
    )
    sns.boxplot(
        data=fare_df,
        x="Pclass_Label",
        y="LogFare",
        order=["1st Class", "2nd Class", "3rd Class"],
        hue="Outcome",
        hue_order=["Did Not Survive (0)", "Survived (1)"],
        palette=SURVIVAL_LABEL_PALETTE,
        width=0.6,
        fliersize=3.2,
        ax=ax1,
    )
    ax1.set_xlabel("Passenger Class")
    ax1.set_ylabel("log(1 + Fare)")
    ax1.set_title("Fare Distribution (log1p Scale) by Class & Survival (n=891)")
    ax1.legend(title="", frameon=True, fontsize=8.5, loc="upper right")
    sns.despine(ax=ax1, top=True, right=True)

    fig.tight_layout(w_pad=3.0)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_04_title_and_family(df: pd.DataFrame, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.9))

    ax0 = axes[0]
    title_stats = (
        df.groupby("TitleGroup")["Survived"]
        .agg(Rate=lambda s: s.mean() * 100, Survived="sum", Total="count")
        .reindex(TITLE_ORDER)
        .reset_index()
    )
    bar_colors = [BLUE, TEAL, SLATE, AMBER, VERMILION]
    bars = ax0.barh(title_stats["TitleGroup"], title_stats["Rate"], color=bar_colors, height=0.58)
    ax0.invert_yaxis()
    for bar, row in zip(bars, title_stats.itertuples()):
        ax0.text(
            bar.get_width() + 1.5,
            bar.get_y() + bar.get_height() / 2,
            f"{row.Rate:.2f}% ({row.Survived}/{row.Total})",
            va="center",
            ha="left",
            fontsize=9.2,
            fontweight="bold",
            color="#1E293B",
        )
    ax0.set_xlim(0, 108)
    ax0.set_xlabel("Survival Rate (%)")
    ax0.set_ylabel("Title Group")
    ax0.set_title("Survival Rate by Extracted Social Title (n=891)")
    sns.despine(ax=ax0, top=True, right=True)

    ax1 = axes[1]
    fam_stats = (
        df.groupby("FamilySize")["Survived"]
        .agg(Rate=lambda s: s.mean() * 100, Survived="sum", Total="count")
        .reset_index()
    )
    fam_colors = [
        TEAL if 2 <= fs <= 4 else (SLATE if fs == 1 else VERMILION)
        for fs in fam_stats["FamilySize"]
    ]
    x_pos = np.arange(len(fam_stats))
    bars1 = ax1.bar(x_pos, fam_stats["Rate"], color=fam_colors, width=0.65)
    ax1.set_xticks(x_pos)
    ax1.set_xticklabels(fam_stats["FamilySize"].astype(str))
    for bar, row in zip(bars1, fam_stats.itertuples()):
        y_text = bar.get_height() + 2.0
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            y_text,
            f"{row.Rate:.1f}%\n(n={row.Total})",
            ha="center",
            va="bottom",
            fontsize=8.2,
            fontweight="bold",
            color="#1E293B",
        )
    ax1.axvspan(0.55, 3.45, color=TEAL, alpha=0.09, zorder=0)
    ax1.text(2.0, 91, "Sweet Spot: Family Size 2-4", ha="center", va="center", fontsize=8.8, color=TEAL, fontweight="bold")
    ax1.set_ylim(0, 100)
    ax1.set_xlabel("Family Size (SibSp + Parch + 1)")
    ax1.set_ylabel("Survival Rate (%)")
    ax1.set_title("Survival Rate by Family Size (n=891)")
    sns.despine(ax=ax1, top=True, right=True)

    fig.tight_layout(w_pad=3.0)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_05_cabin_and_embarked(df: pd.DataFrame, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.9))

    ax0 = axes[0]
    cabin_stats = (
        df.groupby("HasCabin")["Survived"]
        .agg(Rate=lambda s: s.mean() * 100, Survived="sum", Total="count")
        .reindex([1, 0])
        .reset_index()
    )
    cabin_labels = ["Cabin Recorded\n(HasCabin=1)", "Cabin Missing\n(HasCabin=0)"]
    bars0 = ax0.bar(cabin_labels, cabin_stats["Rate"], color=[BLUE, GRAY], width=0.48)
    for bar, row in zip(bars0, cabin_stats.itertuples()):
        ax0.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 2.0,
            f"{row.Rate:.2f}%\n({row.Survived}/{row.Total})",
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold",
            color="#1E293B",
        )
    ax0.set_ylim(0, 84)
    ax0.set_ylabel("Survival Rate (%)")
    ax0.set_title("Survival by Cabin Record Availability (n=891)")
    sns.despine(ax=ax0, top=True, right=True)

    ax1 = axes[1]
    emb_df = df.dropna(subset=["Embarked"])
    emb_stats = (
        emb_df.groupby("Embarked")["Survived"]
        .agg(Rate=lambda s: s.mean() * 100, Survived="sum", Total="count")
        .reindex(["C", "Q", "S"])
        .reset_index()
    )
    first_class_share = (
        emb_df.groupby("Embarked")["Pclass"].apply(lambda s: (s == 1).mean() * 100).reindex(["C", "Q", "S"])
    )
    port_names = ["Cherbourg (C)", "Queenstown (Q)", "Southampton (S)"]
    bars1 = ax1.bar(port_names, emb_stats["Rate"], color=[BLUE, AMBER, SLATE], width=0.52)
    for bar, row, fc_share in zip(bars1, emb_stats.itertuples(), first_class_share.values):
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 2.0,
            f"{row.Rate:.2f}% ({row.Survived}/{row.Total})\n1st Class: {fc_share:.1f}%",
            ha="center",
            va="bottom",
            fontsize=8.6,
            fontweight="bold",
            color="#1E293B",
        )
    ax1.set_ylim(0, 76)
    ax1.set_ylabel("Survival Rate (%)")
    ax1.set_title("Survival by Embarkation Port (Non-Null n=889; 2 NaN = 100%)")
    sns.despine(ax=ax1, top=True, right=True)

    fig.tight_layout(w_pad=3.0)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_06_fare_quartile_and_agegroup(df: pd.DataFrame, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.9))

    ax0 = axes[0]
    fare_stats = (
        df.groupby("FareQ", observed=False)["Survived"]
        .agg(Rate=lambda s: s.mean() * 100, Survived="sum", Total="count")
        .reindex(FARE_Q_LABELS)
        .reset_index()
    )
    q_colors = [VERMILION, AMBER, SLATE, BLUE]
    bars0 = ax0.bar(fare_stats["FareQ"].astype(str), fare_stats["Rate"], color=q_colors, width=0.56)
    for bar, row in zip(bars0, fare_stats.itertuples()):
        ax0.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 1.8,
            f"{row.Rate:.2f}%\n({row.Survived}/{row.Total})",
            ha="center",
            va="bottom",
            fontsize=8.8,
            fontweight="bold",
            color="#1E293B",
        )
    ax0.set_ylim(0, 75)
    ax0.set_xlabel("Fare Quartile")
    ax0.set_ylabel("Survival Rate (%)")
    ax0.set_title("Survival Rate Across Fare Quartiles (n=891)")
    ax0.tick_params(axis="x", labelsize=8.8)
    sns.despine(ax=ax0, top=True, right=True)

    ax1 = axes[1]
    age_stats = (
        df.dropna(subset=["AgeGroup"])
        .groupby("AgeGroup", observed=False)["Survived"]
        .agg(Rate=lambda s: s.mean() * 100, Survived="sum", Total="count")
        .reindex(AGE_GROUP_LABELS)
        .reset_index()
    )
    age_colors = [TEAL, BLUE, SLATE, SLATE, VERMILION]
    short_labels = ["Child\n(0-12)", "Teen\n(13-18)", "Young Adult\n(19-35)", "Adult\n(36-60)", "Senior\n(61-80)"]
    bars1 = ax1.bar(short_labels, age_stats["Rate"], color=age_colors, width=0.58)
    for bar, row in zip(bars1, age_stats.itertuples()):
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 1.8,
            f"{row.Rate:.2f}%\n({row.Survived}/{row.Total})",
            ha="center",
            va="bottom",
            fontsize=8.8,
            fontweight="bold",
            color="#1E293B",
        )
    ax1.set_ylim(0, 75)
    ax1.set_xlabel("Age Group")
    ax1.set_ylabel("Survival Rate (%)")
    ax1.set_title("Non-Linear Survival Pattern by Age Group (n=714)")
    sns.despine(ax=ax1, top=True, right=True)

    fig.tight_layout(w_pad=3.0)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)

    configure_plotting()
    raw_df = load_and_audit(DATA_PATH)
    df = engineer_features(raw_df)
    summary_df = build_summary_tables(df)
    tests_df = run_hypothesis_tests(df)

    plot_01_missingness_and_overall(raw_df, CHARTS_DIR / "01_missingness_and_overall_survival.png")
    plot_02_sex_and_pclass(df, CHARTS_DIR / "02_survival_by_sex_and_pclass.png")
    plot_03_age_and_fare(df, CHARTS_DIR / "03_survival_by_age_and_fare.png")
    plot_04_title_and_family(df, CHARTS_DIR / "04_survival_by_title_and_family.png")
    plot_05_cabin_and_embarked(df, CHARTS_DIR / "05_survival_by_cabin_and_embarked.png")
    plot_06_fare_quartile_and_agegroup(df, CHARTS_DIR / "06_fare_quartile_and_agegroup_survival.png")

    df.to_csv(OUTPUT_DIR / "cleaned_titanic.csv", index=False)
    summary_df.to_csv(OUTPUT_DIR / "survival_summary_tables.csv", index=False)
    tests_df.to_csv(OUTPUT_DIR / "hypothesis_tests_summary.csv", index=False)

    print("\n" + "=" * 72)
    print("5. ARTIFACTS EXPORTED")
    print("=" * 72)
    print(f"- {OUTPUT_DIR / 'cleaned_titanic.csv'}")
    print(f"- {OUTPUT_DIR / 'survival_summary_tables.csv'}")
    print(f"- {OUTPUT_DIR / 'hypothesis_tests_summary.csv'}")
    for chart_file in sorted(CHARTS_DIR.glob("*.png")):
        print(f"- {chart_file}")


if __name__ == "__main__":
    main()
