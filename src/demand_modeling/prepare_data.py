import pandas as pd
import numpy as np
import os
import random

SEGMENTS_PATH = "data/processed/user_segments.csv"
RAW_DATA_PATH = "data_raw"
OUTPUT_PATH = "data/processed/demand_train_data.csv"

NEGATIVE_SAMPLE_RATIO = 4
TOP_CATEGORIES = [
    "cama_mesa_banho",
    "beleza_saude",
    "esporte_lazer",
    "moveis_decoracao",
    "informatica_acessorios",
]


def load_data():
    print("Loading datasets...")
    segments = pd.read_csv(SEGMENTS_PATH)
    items = pd.read_csv(os.path.join(RAW_DATA_PATH, "olist_order_items_dataset.csv"))
    products = pd.read_csv(os.path.join(RAW_DATA_PATH, "olist_products_dataset.csv"))
    customers = pd.read_csv(os.path.join(RAW_DATA_PATH, "olist_customers_dataset.csv"))
    orders = pd.read_csv(os.path.join(RAW_DATA_PATH, "olist_orders_dataset.csv"))
    return segments, items, products, customers, orders


def prepare_inventory(items, products):
    """
    Creates a pool of available products per category with their median prices.
    This represents the 'market' the user sees.
    """
    print("Preparing product inventory...")
    item_prods = items.merge(
        products[["product_id", "product_category_name"]], on="product_id"
    )

    item_prods = item_prods[item_prods["product_category_name"].isin(TOP_CATEGORIES)]
    inventory = (
        item_prods.groupby(["product_category_name", "product_id"])["price"]
        .median()
        .reset_index()
    )

    inventory_dict = {}
    for cat in TOP_CATEGORIES:
        cat_items = inventory[inventory["product_category_name"] == cat]
        inventory_dict[cat] = list(zip(cat_items["product_id"], cat_items["price"]))

    return inventory_dict


def generate_samples(segments, items, products, customers, orders, inventory_dict):
    print("Generating training samples (Positive + Negative)...")

    ord_cust = orders[["order_id", "customer_id"]].merge(
        customers[["customer_id", "customer_unique_id"]], on="customer_id"
    )

    ord_seg = ord_cust.merge(
        segments[["customer_unique_id", "Segment"]], on="customer_unique_id"
    )

    ord_items = ord_seg.merge(items[["order_id", "product_id", "price"]], on="order_id")

    full_df = ord_items.merge(
        products[["product_id", "product_category_name"]], on="product_id"
    )

    full_df = full_df[full_df["product_category_name"].isin(TOP_CATEGORIES)]

    dataset = []

    records = full_df.to_dict("records")

    for row in records:
        category = row["product_category_name"]
        segment = row["Segment"]
        real_price = row["price"]

        dataset.append(
            {
                "is_purchase": 1,
                "price": real_price,
                "segment": segment,
                "category": category,
                "product_id": row["product_id"],
            }
        )

        if category in inventory_dict:
            options = inventory_dict[category]
            if len(options) > NEGATIVE_SAMPLE_RATIO:
                negatives = random.sample(options, NEGATIVE_SAMPLE_RATIO)
            else:
                negatives = options

            for neg_prod_id, neg_price in negatives:
                dataset.append(
                    {
                        "is_purchase": 0,
                        "price": neg_price,
                        "segment": segment,
                        "category": category,
                        "product_id": neg_prod_id,
                    }
                )

    return pd.DataFrame(dataset)


def main():
    segments, items, products, customers, orders = load_data()

    inventory_dict = prepare_inventory(items, products)

    train_df = generate_samples(
        segments, items, products, customers, orders, inventory_dict
    )

    print(f"Dataset generated with {len(train_df)} samples.")
    print(train_df["is_purchase"].value_counts())

    train_df.to_csv(OUTPUT_PATH, index=False)
    print(f"Saved to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
