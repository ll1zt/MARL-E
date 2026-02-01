import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt

PROCESSED_DATA_PATH = "data/processed/user_segments.csv"
RAW_DATA_PATH = "data_raw"


def load_data():
    print("Loading data for analysis...")
    segments = pd.read_csv(PROCESSED_DATA_PATH)

    items = pd.read_csv(os.path.join(RAW_DATA_PATH, "olist_order_items_dataset.csv"))
    products = pd.read_csv(os.path.join(RAW_DATA_PATH, "olist_products_dataset.csv"))
    customers = pd.read_csv(os.path.join(RAW_DATA_PATH, "olist_customers_dataset.csv"))
    orders = pd.read_csv(os.path.join(RAW_DATA_PATH, "olist_orders_dataset.csv"))

    return segments, items, products, customers, orders


def analyze_segment_profiles(segments):
    print("\n--- Deep Dive: Segment Profiles ---")

    profile = (
        segments.groupby("Segment")
        .agg(
            {
                "Monetary": ["mean", "median", "min", "max", "std"],
                "Recency": ["mean", "median"],
                "Frequency": ["mean"],
                "AvgReviewScore": ["mean"],
                "FreightRatio": ["mean"],
            }
        )
        .round(2)
    )

    print("Segment Statistics:")
    print(profile.to_string())
    return profile


def analyze_category_distribution(segments, items, products, customers, orders):
    print("\n--- Cross-Analysis: Segments x Categories ---")

    cust_orders = customers.merge(orders[["order_id", "customer_id"]], on="customer_id")
    order_items = cust_orders.merge(
        items[["order_id", "product_id", "price"]], on="order_id"
    )
    item_prods = order_items.merge(
        products[["product_id", "product_category_name"]], on="product_id"
    )

    full_df = item_prods.merge(
        segments[["customer_unique_id", "Segment"]],
        on="customer_unique_id",
        how="inner",
    )

    top_cats = full_df["product_category_name"].value_counts().head(5).index.tolist()
    df_top = full_df[full_df["product_category_name"].isin(top_cats)]

    cat_seg_dist = (
        pd.crosstab(
            df_top["product_category_name"], df_top["Segment"], normalize="index"
        )
        * 100
    )
    print("\nSegment Distribution per Category (% of orders in category):")
    print(cat_seg_dist.round(1))

    avg_price = (
        df_top.groupby(["product_category_name", "Segment"])["price"].mean().unstack()
    )
    print("\nAverage Item Price Paid per Segment per Category:")
    print(avg_price.round(1))

    cv_price = (
        df_top.groupby(["product_category_name", "Segment"])["price"]
        .apply(lambda x: x.std() / x.mean())
        .unstack()
    )
    print("\nPrice Variation (CV) per Segment per Category:")
    print(cv_price.round(2))

    return cat_seg_dist, avg_price


def main():
    segments, items, products, customers, orders = load_data()

    analyze_segment_profiles(segments)
    analyze_category_distribution(segments, items, products, customers, orders)


if __name__ == "__main__":
    main()
