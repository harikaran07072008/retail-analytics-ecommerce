"""End-to-End Retail & E-Commerce Analytics Pipeline on the UCI Online Retail Dataset."""

from collections import Counter
from itertools import combinations
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


BASE_DIR = Path(__file__).resolve().parent
XLSX_PATH = BASE_DIR / "Online_Retail.xlsx"
RAW_CSV_PATH = BASE_DIR / "online_retail_raw.csv"
CLEAN_CSV_PATH = BASE_DIR / "online_retail_cleaned.csv"
OUTPUT_DIR = BASE_DIR / "outputs"


def load_raw_data() -> pd.DataFrame:
    """Load dataset, caching Excel -> CSV so subsequent runs complete in seconds."""
    if RAW_CSV_PATH.exists():
        df = pd.read_csv(RAW_CSV_PATH, parse_dates=["InvoiceDate"], dtype={"InvoiceNo": str, "StockCode": str})
    else:
        df = pd.read_excel(XLSX_PATH)
        df.to_csv(RAW_CSV_PATH, index=False)
    print(f"Raw shape: {df.shape}")
    return df


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Audit and clean transactions: drop missing customers, cancellations, and non-positive values."""
    cleaned = df.copy()
    cleaned["InvoiceNo"] = cleaned["InvoiceNo"].astype(str)
    cleaned["StockCode"] = cleaned["StockCode"].astype(str)

    cleaned = cleaned.dropna(subset=["CustomerID"])
    cleaned = cleaned[~cleaned["InvoiceNo"].str.startswith("C")]
    cleaned = cleaned[(cleaned["Quantity"] > 0) & (cleaned["UnitPrice"] > 0)]
    cleaned = cleaned.drop_duplicates().copy()

    cleaned["CustomerID"] = cleaned["CustomerID"].astype(int)
    cleaned["InvoiceDate"] = pd.to_datetime(cleaned["InvoiceDate"])
    cleaned["Revenue"] = cleaned["Quantity"] * cleaned["UnitPrice"]
    cleaned["YearMonth"] = cleaned["InvoiceDate"].dt.to_period("M")

    cleaned.to_csv(CLEAN_CSV_PATH, index=False)
    print(f"Cleaned shape: {cleaned.shape} (removed {len(df) - len(cleaned):,} rows)")
    return cleaned


def compute_kpis_and_trends(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Calculate headline KPIs, monthly trends, and top products/countries."""
    total_revenue = df["Revenue"].sum()
    total_orders = df["InvoiceNo"].nunique()
    unique_customers = df["CustomerID"].nunique()
    aov = total_revenue / total_orders

    kpis = pd.DataFrame(
        [
            {"Metric": "Total Revenue", "Value": round(total_revenue, 2)},
            {"Metric": "Total Orders", "Value": total_orders},
            {"Metric": "Unique Customers", "Value": unique_customers},
            {"Metric": "Average Order Value (AOV)", "Value": round(aov, 2)},
        ]
    )
    print("\n=== Headline KPIs ===")
    print(kpis.to_string(index=False))

    monthly = (
        df.groupby("YearMonth")
        .agg(Revenue=("Revenue", "sum"), Orders=("InvoiceNo", "nunique"), Customers=("CustomerID", "nunique"))
        .reset_index()
    )
    monthly["MonthStr"] = monthly["YearMonth"].astype(str)

    fig, axes = plt.subplots(2, 1, figsize=(11, 7), sharex=True)
    axes[0].plot(monthly["MonthStr"], monthly["Revenue"] / 1000, marker="o", color="steelblue", lw=2)
    axes[0].set_title("Monthly E-Commerce Revenue (Thousands)")
    axes[0].set_ylabel("Revenue (k)")
    axes[0].grid(alpha=0.3)

    axes[1].bar(monthly["MonthStr"], monthly["Orders"], color="darkorange", alpha=0.85)
    axes[1].set_title("Monthly Order Volume")
    axes[1].set_ylabel("Orders")
    axes[1].tick_params(axis="x", rotation=45)
    axes[1].grid(axis="y", alpha=0.3)

    plt.tight_layout()
    fig.savefig(OUTPUT_DIR / "monthly_revenue_trend.png", dpi=150)
    plt.close(fig)

    top_countries = (
        df.groupby("Country")["Revenue"].sum().sort_values(ascending=False).head(10).reset_index()
    )
    top_products = (
        df.groupby(["StockCode", "Description"])
        .agg(Revenue=("Revenue", "sum"), UnitsSold=("Quantity", "sum"))
        .sort_values("Revenue", ascending=False)
        .head(10)
        .reset_index()
    )

    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    top_countries.sort_values("Revenue").plot(
        kind="barh", x="Country", y="Revenue", ax=axes[0], legend=False, color="teal"
    )
    axes[0].set_title("Top 10 Countries by Revenue")
    axes[0].set_xlabel("Revenue")

    top_products.assign(Label=top_products["Description"].str.slice(0, 32)).sort_values("Revenue").plot(
        kind="barh", x="Label", y="Revenue", ax=axes[1], legend=False, color="crimson"
    )
    axes[1].set_title("Top 10 Products by Revenue")
    axes[1].set_xlabel("Revenue")
    axes[1].set_ylabel("")

    plt.tight_layout()
    fig.savefig(OUTPUT_DIR / "top_countries_products.png", dpi=150)
    plt.close(fig)

    return kpis, monthly.drop(columns=["YearMonth"]), top_products


def perform_rfm_segmentation(df: pd.DataFrame) -> pd.DataFrame:
    """Compute Recency, Frequency, Monetary scores and assign customer segments."""
    snapshot_date = df["InvoiceDate"].max() + pd.Timedelta(days=1)
    rfm = df.groupby("CustomerID").agg(
        Recency=("InvoiceDate", lambda s: (snapshot_date - s.max()).days),
        Frequency=("InvoiceNo", "nunique"),
        Monetary=("Revenue", "sum"),
    )

    rfm["R_Score"] = pd.qcut(rfm["Recency"].rank(method="first"), 5, labels=[5, 4, 3, 2, 1]).astype(int)
    rfm["F_Score"] = pd.qcut(rfm["Frequency"].rank(method="first"), 5, labels=[1, 2, 3, 4, 5]).astype(int)
    rfm["M_Score"] = pd.qcut(rfm["Monetary"].rank(method="first"), 5, labels=[1, 2, 3, 4, 5]).astype(int)
    rfm["RFM_Score"] = rfm["R_Score"] + rfm["F_Score"] + rfm["M_Score"]

    def assign_segment(row: pd.Series) -> str:
        r, f = row["R_Score"], row["F_Score"]
        if r >= 4 and f >= 4:
            return "Champions"
        if r >= 3 and f >= 3:
            return "Loyal Customers"
        if r >= 4 and f <= 2:
            return "Recent / Potential"
        if r <= 2 and f >= 3:
            return "At Risk"
        return "Hibernating"

    rfm["Segment"] = rfm.apply(assign_segment, axis=1)
    rfm.to_csv(BASE_DIR / "rfm_segments.csv")

    seg_summary = (
        rfm.groupby("Segment")
        .agg(Customers=("Monetary", "count"), AvgRecency=("Recency", "mean"), TotalRevenue=("Monetary", "sum"))
        .sort_values("TotalRevenue", ascending=False)
        .reset_index()
    )
    print("\n=== RFM Customer Segments ===")
    print(seg_summary.to_string(index=False))

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    seg_summary.sort_values("Customers").plot(
        kind="barh", x="Segment", y="Customers", ax=axes[0], legend=False, color="slateblue"
    )
    axes[0].set_title("Customer Count by RFM Segment")

    seg_summary.sort_values("TotalRevenue").plot(
        kind="barh", x="Segment", y="TotalRevenue", ax=axes[1], legend=False, color="seagreen"
    )
    axes[1].set_title("Total Revenue by RFM Segment")

    plt.tight_layout()
    fig.savefig(OUTPUT_DIR / "rfm_segments.png", dpi=150)
    plt.close(fig)
    return seg_summary


def perform_cohort_analysis(df: pd.DataFrame) -> pd.DataFrame:
    """Build monthly customer retention cohort matrix and save heatmap."""
    cohort_df = df[["CustomerID", "InvoiceDate"]].copy()
    cohort_df["OrderMonth"] = cohort_df["InvoiceDate"].dt.to_period("M")
    cohort_df["CohortMonth"] = cohort_df.groupby("CustomerID")["OrderMonth"].transform("min")

    year_diff = cohort_df["OrderMonth"].dt.year - cohort_df["CohortMonth"].dt.year
    month_diff = cohort_df["OrderMonth"].dt.month - cohort_df["CohortMonth"].dt.month
    cohort_df["CohortIndex"] = year_diff * 12 + month_diff + 1

    cohort_counts = (
        cohort_df.groupby(["CohortMonth", "CohortIndex"])["CustomerID"]
        .nunique()
        .unstack(fill_value=0)
    )
    retention = cohort_counts.divide(cohort_counts[1], axis=0) * 100
    retention.index = retention.index.astype(str)

    fig, ax = plt.subplots(figsize=(12, 7))
    sns.heatmap(retention.round(1), annot=True, fmt=".0f", cmap="YlGnBu", vmin=0, vmax=60, ax=ax)
    ax.set_title("Monthly Customer Retention (%) by Acquisition Cohort")
    ax.set_xlabel("Months Since First Purchase")
    ax.set_ylabel("Cohort Month")
    plt.tight_layout()
    fig.savefig(OUTPUT_DIR / "cohort_retention_heatmap.png", dpi=150)
    plt.close(fig)
    return retention.round(2)


def perform_market_basket(df: pd.DataFrame) -> pd.DataFrame:
    """Find top co-purchased product pairs using Support, Confidence, and Lift."""
    baskets = (
        df[df["Country"] == "United Kingdom"]
        .groupby("InvoiceNo")["Description"]
        .apply(lambda s: sorted(set(s.dropna().astype(str).str.strip())))
    )
    baskets = [items for items in baskets if 2 <= len(items) <= 20]
    total_baskets = len(baskets)

    item_counts: Counter[str] = Counter()
    pair_counts: Counter[tuple[str, str]] = Counter()
    for items in baskets:
        item_counts.update(items)
        pair_counts.update(combinations(items, 2))

    rows = []
    for (a, b), ab_count in pair_counts.most_common(100):
        support_ab = ab_count / total_baskets
        support_a = item_counts[a] / total_baskets
        support_b = item_counts[b] / total_baskets
        confidence_a_to_b = ab_count / item_counts[a]
        lift = support_ab / (support_a * support_b)
        rows.append(
            {
                "Item_A": a,
                "Item_B": b,
                "Co_Occurrences": ab_count,
                "Support": round(support_ab, 4),
                "Confidence_A_to_B": round(confidence_a_to_b, 4),
                "Lift": round(lift, 2),
            }
        )

    pairs_df = pd.DataFrame(rows).sort_values(["Lift", "Co_Occurrences"], ascending=False).head(15)
    pairs_df.to_csv(BASE_DIR / "market_basket_pairs.csv", index=False)
    print("\n=== Top Market Basket Product Pairs (by Lift) ===")
    print(pairs_df.head(5).to_string(index=False))
    return pairs_df


def export_excel_report(
    kpis: pd.DataFrame,
    monthly: pd.DataFrame,
    top_products: pd.DataFrame,
    rfm_summary: pd.DataFrame,
    retention: pd.DataFrame,
    basket_pairs: pd.DataFrame,
) -> None:
    """Export all analytics tables to a multi-sheet Excel management report."""
    report_path = BASE_DIR / "retail_analytics_report.xlsx"
    with pd.ExcelWriter(report_path, engine="openpyxl") as writer:
        kpis.to_excel(writer, sheet_name="KPI_Summary", index=False)
        monthly.to_excel(writer, sheet_name="Monthly_Trends", index=False)
        top_products.to_excel(writer, sheet_name="Top_Products", index=False)
        rfm_summary.to_excel(writer, sheet_name="RFM_Segments", index=False)
        retention.to_excel(writer, sheet_name="Cohort_Retention")
        basket_pairs.to_excel(writer, sheet_name="Market_Basket_Pairs", index=False)
    print(f"\nExported Excel report: {report_path}")


def main() -> None:
    plt.style.use("ggplot")
    OUTPUT_DIR.mkdir(exist_ok=True)
    raw_df = load_raw_data()
    clean_df = clean_data(raw_df)
    kpis, monthly, top_products = compute_kpis_and_trends(clean_df)
    rfm_summary = perform_rfm_segmentation(clean_df)
    retention = perform_cohort_analysis(clean_df)
    basket_pairs = perform_market_basket(clean_df)
    export_excel_report(kpis, monthly, top_products, rfm_summary, retention, basket_pairs)
    print(f"All charts saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
