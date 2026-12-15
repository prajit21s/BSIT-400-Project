
import pandas as pd
import joblib

from sklearn.linear_model import LinearRegression

from config import (
    SPEED_COL,
    TRAIN_RATIO,
    OUTPUT_DIR,
    MODELS_DIR
)

from data_cleaning import clean_dataset
from numerical_features import create_numerical_features
from evaluation import calculate_metrics


FEATURE_SETS = {
    "Speed Only": [
        SPEED_COL
    ],

    "Speed + Differentiation": [
        SPEED_COL,
        "dv_dt"
    ],

    "Speed + Integration": [
        SPEED_COL,
        "cum_int_speed_dt"
    ],

    "All Features": [
        SPEED_COL,
        "dv_dt",
        "cum_int_speed_dt"
    ]
}


def run_linear_regression(df=None):

    if df is None:
        df = clean_dataset()
        df = create_numerical_features(df)

    df = df.copy()

    # Calculate change in speed
    df["target_speed_change"] = (
        df["target_next_speed"] - df[SPEED_COL]
    )

    # Chronological train/test split
    split_index = int(len(df) * TRAIN_RATIO)

    train = df.iloc[:split_index]
    test = df.iloc[split_index:]

    y_test = test["target_next_speed"]

    results = []
    coefficients = []

    predictions_df = pd.DataFrame({
        "time_seconds": test["time_seconds"].values,
        "Actual": y_test.values,
        "Persistence": test[SPEED_COL].values
    })

    print("\nLINEAR REGRESSION")
    print("-----------------")
    print("Training records:", len(train))
    print("Testing records:", len(test))

    # Two prediction approaches
    approaches = {
        "Direct": "target_next_speed",
        "Speed Change": "target_speed_change"
    }

    for approach, target in approaches.items():

        for name, features in FEATURE_SETS.items():

            model = LinearRegression()

            # Train model
            model.fit(
                train[features],
                train[target]
            )

            predictions = model.predict(
                test[features]
            )

            # Reconstruct next speed for change prediction
            if approach == "Speed Change":

                predictions = (
                    test[SPEED_COL].values + predictions
                )

            # Evaluate model
            metrics = calculate_metrics(
                y_test,
                predictions
            )

            results.append({
                "Algorithm": "Linear Regression",
                "Approach": approach,
                "Features": name,
                **metrics
            })

            # Store predictions
            column_name = f"{approach} | {name}"

            predictions_df[column_name] = predictions

            # Store regression coefficients
            for feature, coefficient in zip(
                features, model.coef_
            ):

                coefficients.append({
                    "Approach": approach,
                    "Feature Set": name,
                    "Feature": feature,
                    "Coefficient": coefficient
                })

            coefficients.append({
                "Approach": approach,
                "Feature Set": name,
                "Feature": "Intercept",
                "Coefficient": model.intercept_
            })

            # Save trained model
            filename = (
                f"linear_{approach}_{name}"
                .lower()
                .replace(" ", "_")
                .replace("+", "plus")
            )

            joblib.dump(
                model,
                MODELS_DIR / f"{filename}.joblib"
            )

            print(f"\nApproach: {approach}")
            print(f"Features: {name}")
            print("MAE:", metrics["MAE"])
            print("RMSE:", metrics["RMSE"])
            print("R2:", metrics["R2"])

    # Save evaluation results
    results_df = pd.DataFrame(results)

    results_df.to_csv(
        OUTPUT_DIR / "linear_regression_metrics.csv",
        index=False
    )

    predictions_df.to_csv(
        OUTPUT_DIR / "linear_regression_predictions.csv",
        index=False
    )

    pd.DataFrame(coefficients).to_csv(
        OUTPUT_DIR / "linear_regression_coefficients.csv",
        index=False
    )

    print("\nLINEAR REGRESSION RESULTS")
    print("-------------------------")
    print(results_df.to_string(index=False))

    return results_df


if __name__ == "__main__":
    run_linear_regression()
