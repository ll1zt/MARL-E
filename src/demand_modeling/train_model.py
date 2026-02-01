import pandas as pd
import numpy as np
import lightgbm as lgb
import joblib
import os
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, accuracy_score

# Paths
DATA_PATH = "data/processed/demand_train_data_augmented.csv"
MODEL_DIR = "models/demand_model"


def train_category_models():
    print("Loading training data...")
    df = pd.read_csv(DATA_PATH)

    categories = df["category"].unique()
    print(f"Found {len(categories)} categories: {categories}")

    if not os.path.exists(MODEL_DIR):
        os.makedirs(MODEL_DIR)

    results = []

    for cat in categories:
        print(f"\n--- Training Demand Model for Category: {cat} ---")

        cat_df = df[df["category"] == cat].copy()

        cat_df["segment"] = cat_df["segment"].astype("category")

        features = ["price", "segment"]
        target = "is_purchase"

        X = cat_df[features]
        y = cat_df[target]

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )

        train_data = lgb.Dataset(
            X_train, label=y_train, categorical_feature=["segment"]
        )
        test_data = lgb.Dataset(X_test, label=y_test, categorical_feature=["segment"])

        params = {
            "objective": "binary",
            "metric": "auc",
            "boosting_type": "gbdt",
            "learning_rate": 0.05,
            "num_leaves": 31,
            "feature_fraction": 0.9,
            "bagging_fraction": 0.8,
            "bagging_freq": 5,
            "verbose": -1,
        }

        bst = lgb.train(
            params,
            train_data,
            num_boost_round=1000,
            valid_sets=[test_data],
            callbacks=[lgb.early_stopping(stopping_rounds=50)],
        )

        y_pred_prob = bst.predict(X_test, num_iteration=bst.best_iteration)
        y_pred = (y_pred_prob > 0.5).astype(int)

        auc = roc_auc_score(y_test, y_pred_prob)
        acc = accuracy_score(y_test, y_pred)

        print(f"[{cat}] AUC Score: {auc:.4f}")
        print(f"[{cat}] Accuracy: {acc:.4f}")

        results.append({"category": cat, "auc": auc, "accuracy": acc})

        model_name = f"demand_model_{cat}.pkl"
        model_path = os.path.join(MODEL_DIR, model_name)
        joblib.dump(bst, model_path)
        print(f"Model saved to {model_path}")

    print("\n=== Training Summary ===")
    for res in results:
        print(
            f"Category: {res['category']:<25} | AUC: {res['auc']:.4f} | Acc: {res['accuracy']:.4f}"
        )


if __name__ == "__main__":
    train_category_models()
