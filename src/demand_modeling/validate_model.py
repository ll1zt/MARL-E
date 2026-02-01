import pandas as pd
import numpy as np
import lightgbm as lgb
import joblib
import matplotlib.pyplot as plt
import os

# Paths
MODEL_PATH = "models/demand_model/lgb_demand_model.pkl"


def plot_demand_curves():
    print("Loading model...")
    if not os.path.exists(MODEL_PATH):
        print("Model not found!")
        return

    bst = joblib.load(MODEL_PATH)

    prices = np.linspace(10, 500, 100)
    segments = ["High Value", "Mid Value", "Low Value"]
    target_category = "informatica_acessorios"

    print(f"Generating demand curves for category: {target_category}...")

    plt.figure(figsize=(10, 6))

    for seg in segments:
        test_df = pd.DataFrame(
            {
                "price": prices,
                "segment": [seg] * len(prices),
                "category": [target_category] * len(prices),
            }
        )

        test_df["segment"] = test_df["segment"].astype("category")
        test_df["category"] = test_df["category"].astype("category")

        probs = bst.predict(test_df)

        plt.plot(prices, probs, label=f"{seg}")

    plt.title(f"Estimated Demand Probability by Segment ({target_category})")
    plt.xlabel("Price ($)")
    plt.ylabel("Purchase Probability")
    plt.legend()
    plt.grid(True, alpha=0.3)

    output_file = "demand_curve_validation.png"
    plt.savefig(output_file)
    print(f"Demand curve plot saved to {output_file}")

    print("\n--- Validation Check: Probability at $100 vs $300 ---")
    for seg in segments:
        test_points = pd.DataFrame(
            {
                "price": [100, 300],
                "segment": [seg, seg],
                "category": [target_category, target_category],
            }
        )
        test_points["segment"] = test_points["segment"].astype("category")
        test_points["category"] = test_points["category"].astype("category")

        p = bst.predict(test_points)
        print(
            f"[{seg}] P($100)={p[0]:.4f} -> P($300)={p[1]:.4f} (Drop: {((p[0] - p[1]) / p[0] * 100):.1f}%)"
        )


if __name__ == "__main__":
    plot_demand_curves()
