import pandas as pd
import numpy as np
import os
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

RAW_DATA_PATH = "data_raw"
PROCESSED_DATA_PATH = "data/processed"
OUTPUT_FILE = "user_segments.csv"


def load_data():
    """Load necessary Olist datasets."""
    print("Loading datasets...")
    try:
        orders = pd.read_csv(os.path.join(RAW_DATA_PATH, "olist_orders_dataset.csv"))
        items = pd.read_csv(
            os.path.join(RAW_DATA_PATH, "olist_order_items_dataset.csv")
        )
        products = pd.read_csv(
            os.path.join(RAW_DATA_PATH, "olist_products_dataset.csv")
        )
        reviews = pd.read_csv(
            os.path.join(RAW_DATA_PATH, "olist_order_reviews_dataset.csv")
        )
        customers = pd.read_csv(
            os.path.join(RAW_DATA_PATH, "olist_customers_dataset.csv")
        )
        print("Datasets loaded successfully.")
        return orders, items, products, reviews, customers
    except FileNotFoundError as e:
        print(f"Error loading data: {e}")
        print(f"Current working directory: {os.getcwd()}")
        raise


def get_top_categories(items, products, top_n=5):
    """Identify top N active categories by order volume."""
    print(f"Identifying top {top_n} categories...")
    merged = items.merge(
        products[["product_id", "product_category_name"]], on="product_id", how="left"
    )

    category_counts = merged["product_category_name"].value_counts()
    top_categories = category_counts.head(top_n).index.tolist()

    print(f"Top {top_n} categories: {top_categories}")
    return top_categories


def prepare_customer_features(
    orders, items, products, reviews, customers, top_categories
):
    """Clean data and engineer features for segmentation."""
    print("Preparing customer features...")

    df = orders.merge(items, on="order_id", how="inner")
    df = df.merge(
        products[["product_id", "product_category_name"]], on="product_id", how="left"
    )
    avg_reviews = reviews.groupby("order_id")["review_score"].mean().reset_index()
    df = df.merge(avg_reviews, on="order_id", how="left")
    df = df.merge(
        customers[["customer_id", "customer_unique_id"]], on="customer_id", how="left"
    )

    df = df[df["order_status"] == "delivered"]

    df_filtered = df[df["product_category_name"].isin(top_categories)].copy()

    print(f"Data filtered for top categories. Shape: {df_filtered.shape}")
    df_filtered["order_purchase_timestamp"] = pd.to_datetime(
        df_filtered["order_purchase_timestamp"]
    )
    max_date = df_filtered["order_purchase_timestamp"].max()
    user_features = (
        df_filtered.groupby("customer_unique_id")
        .agg(
            {
                "order_id": "nunique",  # Frequency (Orders)
                "price": "sum",  # Monetary (Total Spend)
                "freight_value": "sum",  # Total Freight
                "review_score": "mean",  # Average Satisfaction
                "order_purchase_timestamp": lambda x: (
                    max_date - x.max()
                ).days,  # Recency (days since last purchase)
            }
        )
        .reset_index()
    )

    user_features.columns = [
        "customer_unique_id",
        "Frequency",
        "Monetary",
        "TotalFreight",
        "AvgReviewScore",
        "Recency",
    ]
    user_features["FreightRatio"] = user_features["TotalFreight"] / (
        user_features["Monetary"] + user_features["TotalFreight"]
    )
    user_features["FreightRatio"] = user_features["FreightRatio"].fillna(0)
    global_avg_review = df["review_score"].mean()
    user_features["AvgReviewScore"] = user_features["AvgReviewScore"].fillna(
        global_avg_review
    )

    print(f"Features engineered for {len(user_features)} unique customers.")
    return user_features


def perform_segmentation(user_features, n_clusters=3):
    """Perform K-Means clustering to create High/Mid/Low value segments."""
    print(f"Performing K-Means clustering with k={n_clusters}...")

    features_for_clustering = user_features[
        ["Recency", "Frequency", "Monetary", "AvgReviewScore", "FreightRatio"]
    ].copy()

    features_for_clustering["Monetary"] = np.log1p(features_for_clustering["Monetary"])
    features_for_clustering["Recency"] = np.log1p(features_for_clustering["Recency"])

    scaler = StandardScaler()
    scaled_features = scaler.fit_transform(features_for_clustering)

    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    user_features["Cluster"] = kmeans.fit_predict(scaled_features)
    cluster_stats = (
        user_features.groupby("Cluster")["Monetary"].mean().sort_values(ascending=False)
    )

    label_map = {}
    labels = ["High Value", "Mid Value", "Low Value"]

    for i, cluster_id in enumerate(cluster_stats.index):
        if i < len(labels):
            label_map[cluster_id] = labels[i]
        else:
            label_map[cluster_id] = "Other"

    user_features["Segment"] = user_features["Cluster"].map(label_map)

    print("Segmentation complete.")
    print(user_features["Segment"].value_counts())

    return user_features


def save_data(df, path):
    """Save processed data."""
    if not os.path.exists(os.path.dirname(path)):
        os.makedirs(os.path.dirname(path))

    df.to_csv(path, index=False)
    print(f"Data saved to {path}")


def main():
    orders, items, products, reviews, customers = load_data()

    top_categories = get_top_categories(items, products)

    user_features = prepare_customer_features(
        orders, items, products, reviews, customers, top_categories
    )

    labeled_users = perform_segmentation(user_features)

    save_path = os.path.join(PROCESSED_DATA_PATH, OUTPUT_FILE)
    save_data(labeled_users, save_path)

    print("\nSegment Summary (Means):")
    print(
        labeled_users.groupby("Segment")[
            ["Recency", "Frequency", "Monetary", "AvgReviewScore", "FreightRatio"]
        ].mean()
    )


if __name__ == "__main__":
    main()
