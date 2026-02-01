import pandas as pd
import numpy as np
import os

DATA_PATH = "data/processed/demand_train_data.csv"
OUTPUT_PATH = "data/processed/demand_train_data_augmented.csv"


def augment():
    print("Loading original data...")
    df = pd.read_csv(DATA_PATH)

    augmented_rows = []

    for (cat, seg), group in df.groupby(["category", "segment"]):
        purchases = group[group["is_purchase"] == 1]
        if len(purchases) == 0:
            continue

        avg_price = purchases["price"].mean()
        std_price = purchases["price"].std()
        if pd.isna(std_price):
            std_price = 10.0

        num_to_add = int(len(purchases) * 0.5)

        for _ in range(num_to_add):
            base_p = np.random.choice(purchases["price"].values)
            discounted_p = base_p * 0.7
            augmented_rows.append(
                {
                    "is_purchase": 1,
                    "price": discounted_p,
                    "segment": seg,
                    "category": cat,
                    "product_id": "synthetic_low",
                }
            )

            markup_p = base_p * 1.4
            augmented_rows.append(
                {
                    "is_purchase": 0,
                    "price": markup_p,
                    "segment": seg,
                    "category": cat,
                    "product_id": "synthetic_high",
                }
            )

    aug_df = pd.DataFrame(augmented_rows)
    final_df = pd.concat([df, aug_df], ignore_index=True)

    final_df = final_df.sample(frac=1).reset_index(drop=True)

    final_df.to_csv(OUTPUT_PATH, index=False)
    print(f"Augmentation complete. Added {len(augmented_rows)} rows.")
    print(f"Total rows: {len(final_df)}")


if __name__ == "__main__":
    augment()
