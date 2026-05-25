"""
Sample buggy ML pipeline -- contains all 6 bug categories
for testing the AST-Guided LLM Code Review Framework.

Expected findings:
1. None-dereference: os.environ.get(), re.search()
2. Division-by-zero: len() on potentially empty list
3. Index out-of-bounds: [-1] on potentially empty list
4. Data leakage: fit_transform before split
5. Shape mismatch: reshape with wrong dims (if torch imported)
6. Resource leak: open() without context manager
"""

import os
import re
import json
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score


# -- Bug 1: None-dereference ------------------------------

def load_config():
    """os.environ.get() returns None if key missing."""
    api_key = os.environ.get("ML_API_KEY")
    base_url = api_key.strip()  # BUG: api_key could be None

    config_text = open("config.txt").read()  # BUG: also a resource leak
    match = re.search(r'"version":\s*"(\d+\.\d+)"', config_text)
    version = match.group(1)  # BUG: match could be None if pattern not found

    return {"api_key": base_url, "version": version}


# -- Bug 2: Division-by-zero ------------------------------

def compute_metrics(predictions, labels):
    """Division by zero if filtered list is empty."""
    errors = [p - l for p, l in zip(predictions, labels) if abs(p - l) > 0.5]
    mean_error = sum(errors) / len(errors)  # BUG: len(errors) could be 0

    # Also: using count from query that could be 0
    positive_count = sum(1 for l in labels if l > 0)
    positive_rate = len(labels) / positive_count  # BUG: positive_count could be 0

    return mean_error, positive_rate


# -- Bug 3: Index out-of-bounds ---------------------------

def get_best_model(results):
    """Index error on empty results."""
    sorted_results = sorted(results, key=lambda x: x["score"], reverse=True)
    best = sorted_results[0]  # BUG: could be empty if results is empty
    worst = sorted_results[-1]  # BUG: same issue

    # Hardcoded index
    top_3 = [sorted_results[i] for i in range(3)]  # BUG: may not have 3 elements

    return best, worst, top_3


# -- Bug 4: Data leakage ---------------------------------

def train_model(df):
    """Classic data leakage: fit_transform on full data before split."""
    # BUG: Fitting scaler on ALL data (including future test data)
    scaler = StandardScaler()
    df["feature_a_scaled"] = scaler.fit_transform(df[["feature_a"]])
    df["feature_b_scaled"] = scaler.fit_transform(df[["feature_b"]])

    # BUG: Label encoding on full dataset
    le = LabelEncoder()
    df["category_encoded"] = le.fit_transform(df["category"])

    # Now splitting -- but damage is done, scaler was fit on test data too
    X = df[["feature_a_scaled", "feature_b_scaled", "category_encoded"]]
    y = df["target"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

    model = LogisticRegression()
    model.fit(X_train, y_train)
    preds = model.predict(X_test)

    # This accuracy is INFLATED due to data leakage
    acc = accuracy_score(y_test, preds)
    print(f"Accuracy: {acc:.2%}")  # Will show artificially high number

    return model


# -- Bug 5: Shape mismatch (commented torch import) ------

def process_embeddings(embeddings, weights):
    """Matrix dimension issues."""
    # Assuming embeddings is (batch, seq_len, hidden_dim)
    # and weights is (hidden_dim, num_classes)

    # This is OK if dimensions match
    output = np.matmul(embeddings, weights)

    # BUG: Reshape that doesn't preserve element count
    reshaped = embeddings.reshape(-1, 3, 224)  # Should be (batch, 3, 224, 224) for images

    return output, reshaped


# -- Bug 6: Resource leak --------------------------------

def export_results(results, output_path):
    """Resource leak -- no context manager."""
    f = open(output_path, "w")  # BUG: no 'with', no close()
    json.dump(results, f, indent=2)
    # f.close() -- forgot this!
    # If json.dump raises, file handle is leaked

    # Also: reading without context manager
    log_file = open("experiment.log", "a")  # BUG: another leak
    log_file.write(f"Exported {len(results)} results\n")
    # log_file.close() -- forgot this too!


# -- Main ------------------------------------------------

if __name__ == "__main__":
    config = load_config()
    df = pd.read_csv("data.csv")
    model = train_model(df)
    preds = model.predict(df[["feature_a_scaled", "feature_b_scaled", "category_encoded"]])
    metrics = compute_metrics(preds, df["target"].values)
    export_results({"metrics": metrics}, "output.json")
