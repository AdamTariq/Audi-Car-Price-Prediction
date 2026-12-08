"""Train baseline regressors and evaluate on seen data (Section 4)."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score

ROOT = Path(__file__).resolve().parent
NUM = ["year", "mileage", "tax", "mpg", "engineSize"]
CAT = ["model", "transmission", "fuelType"]

def load_data():
    df = pd.read_csv(ROOT / "audi_sample.csv")
    df["model"] = df["model"].str.strip()
    # Zero displacement is treated as unknown rather than a genuine engine size.
    df["engineSize"] = df["engineSize"].replace(0, np.nan)
    return train_test_split(df.drop(columns="price"), df.price,
                            test_size=0.2, random_state=42)

def make_pipeline(estimator, scale=False):
    numerical = Pipeline([("impute", SimpleImputer(strategy="median")),
                          ("scale", StandardScaler() if scale else "passthrough")])
    categorical = OneHotEncoder(handle_unknown="ignore", drop="first" if scale else None)
    prep = ColumnTransformer([("numeric", numerical, NUM), ("category", categorical, CAT)])
    return Pipeline([("preprocess", prep), ("model", estimator)])

def baseline_models():
    return {
        "Linear Regression": make_pipeline(LinearRegression(), scale=True),
        "Decision Tree": make_pipeline(DecisionTreeRegressor(random_state=42)),
        "Random Forest": make_pipeline(RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=2))
    }

def metrics(y, pred):
    return {"MAE": mean_absolute_error(y, pred), "RMSE": root_mean_squared_error(y, pred),
            "R2": r2_score(y, pred)}

def main():
    X_train, _, y_train, _ = load_data()
    out = ROOT / "modelling"
    out.mkdir(exist_ok=True)
    results = []
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), sharex=True, sharey=True)
    upper = y_train.max()
    for ax, (name, model) in zip(axes, baseline_models().items()):
        model.fit(X_train, y_train)
        pred = model.predict(X_train)
        results.append({"Model": name, **metrics(y_train, pred)})
        ax.scatter(y_train, pred, s=6, alpha=.28, color="#34769b")
        ax.plot([0, upper], [0, upper], "--", color="#555555", linewidth=1)
        ax.set(title=name, xlabel="Actual price (£)")
        ax.ticklabel_format(style="plain")
    axes[0].set_ylabel("Predicted price (£)")
    fig.suptitle("Actual versus predicted prices — training data")
    fig.tight_layout()
    fig.savefig(out / "figure_6_training_predictions.png", dpi=200)
    plt.close(fig)
    scores = pd.DataFrame(results)
    scores.to_csv(out / "training_metrics.csv", index=False)
    print(scores.to_string(index=False))

if __name__ == "__main__":
    main()
