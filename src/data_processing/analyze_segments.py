import pandas as pd
import numpy as np
import os


def analyze_segments():
    print("Loading data...")
    segments_path = "data/processed/user_segments.csv"
    if not os.path.exists(segments_path):
        print(f"Error: {segments_path} not found.")
        return

    df_segments = pd.read_csv(segments_path)
    print("Segments loaded.")

    print("\n--- 1. Descriptive Statistics by Segment ---")
    cols_to_analyze = [
        "Monetary",
        "Recency",
        "Frequency",
        "AvgReviewScore",
        "FreightRatio",
    ]

    missing_cols = [col for col in cols_to_analyze if col not in df_segments.columns]
    if missing_cols:
        print(f"Warning: Missing columns in segments data: {missing_cols}")
        cols_to_analyze = [col for col in cols_to_analyze if col in df_segments.columns]

    stats = df_segments.groupby("Segment")[cols_to_analyze].agg(
        ["mean", "median", "std"]
    )
    print(stats)

    print("\n--- 2. Category Preferences by Segment ---")

    try:
        customers = pd.read_csv("data_raw/olist_customers_dataset.csv")
        orders = pd.read_csv("data_raw/olist_orders_dataset.csv")
        order_items = pd.read_csv("data_raw/olist_order_items_dataset.csv")
        products = pd.read_csv("data_raw/olist_products_dataset.csv")
        translations = pd.read_csv("data_raw/product_category_name_translation.csv")
        merged = df_segments.merge(
            customers[["customer_id", "customer_unique_id"]],
            on="customer_unique_id",
            how="left",
        )

        merged = merged.merge(
            orders[["order_id", "customer_id"]], on="customer_id", how="left"
        )
        merged = merged.merge(
            order_items[["order_id", "product_id", "price"]], on="order_id", how="left"
        )
        merged = merged.merge(
            products[["product_id", "product_category_name"]],
            on="product_id",
            how="left",
        )
        merged = merged.merge(translations, on="product_category_name", how="left")
        merged["product_category_name_english"] = merged[
            "product_category_name_english"
        ].fillna(merged["product_category_name"])
        category_counts = (
            merged.groupby(["Segment", "product_category_name_english"])
            .size()
            .reset_index(name="count")
        )

        for segment in ["High Value", "Mid Value", "Low Value"]:
            print(f"\nTop 5 Categories for {segment} Segment:")
            segment_cats = (
                category_counts[category_counts["Segment"] == segment]
                .sort_values("count", ascending=False)
                .head(5)
            )
            print(segment_cats[["product_category_name_english", "count"]])

    except Exception as e:
        print(f"Error analyzing category preferences: {e}")

    print("\n--- 3. Price Sensitivity Proxy ---")

    try:
        if "merged" in locals():
            print(
                "\nAverage Item Price by Segment (Lower might indicate price sensitivity):"
            )
            avg_price = merged.groupby("Segment")["price"].agg(
                ["mean", "median", "std"]
            )
            print(avg_price)

            print(
                "\nFreight Ratio Analysis (Higher ratio might indicate lower willingness to pay for shipping):"
            )
            freight_stats = df_segments.groupby("Segment")["FreightRatio"].agg(
                ["mean", "median"]
            )
            print(freight_stats)

        else:
            print(
                "Could not perform deep price sensitivity analysis due to missing merged data."
            )
            print("\nFreight Ratio (Proxy for Shipping Sensitivity):")
            print(
                df_segments.groupby("Segment")["FreightRatio"].agg(["mean", "median"])
            )

            print("\nMonetary / Frequency (Proxy for Avg Spend per Transaction):")
            df_segments["AvgSpendPerTx"] = df_segments["Monetary"] / df_segments[
                "Frequency"
            ].replace(0, 1)
            print(
                df_segments.groupby("Segment")["AvgSpendPerTx"].agg(["mean", "median"])
            )

    except Exception as e:
        print(f"Error in price sensitivity analysis: {e}")


if __name__ == "__main__":
    analyze_segments()
