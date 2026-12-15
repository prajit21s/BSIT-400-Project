
import pandas as pd
import joblib

from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance

from config import (
    SPEED_COL,
    TRAIN_RATIO,
    RANDOM_STATE,
    N_ESTIMATORS,
    OUTPUT_DIR,
    MODELS_DIR
)

from evaluation import calculate_metrics
from linear_regression import FEATURE_SETS


def run_final_comparison(df, linear_results):

    df = df.copy()

    df["target_speed_change"] = (
        df["target_next_speed"] - df[SPEED_COL]
    )

    # Use identical chronological split
    split_index = int(len(df) * TRAIN_RATIO)

    train = df.iloc[:split_index]
    test = df.iloc[split_index:]

    y_test = test["target_next_speed"]

    results = []
    importance_records = []

    predictions_df = pd.DataFrame({
        "time_seconds": test["time_seconds"].values,
        "Actual": y_test.values
    })

    # Persistence baseline
    baseline = test[SPEED_COL].values

    predictions_df["Persistence"] = baseline

    results.append({
        "Algorithm": "Persistence Baseline",
        "Approach": "Direct",
        "Features": "Speed Only",
        **calculate_metrics(y_test, baseline)
    })

    approaches = {
        "Direct": "target_next_speed",
        "Speed Change": "target_speed_change"
    }

    # Random Forest experiments
    for approach, target in approaches.items():

        for name, features in FEATURE_SETS.items():

            model = RandomForestRegressor(
                n_estimators=N_ESTIMATORS,
                random_state=RANDOM_STATE,
                min_samples_leaf=2,
                n_jobs=-1
            )

            model.fit(
                train[features],
                train[target]
            )

            predictions = model.predict(
                test[features]
            )

            if approach == "Speed Change":

                predictions = (
                    test[SPEED_COL].values + predictions
                )

            metrics = calculate_metrics(
                y_test,
                predictions
            )

            results.append({
                "Algorithm": "Random Forest",
                "Approach": approach,
                "Features": name,
                **metrics
            })

            prediction_name = (
                f"RF | {approach} | {name}"
            )

            predictions_df[prediction_name] = predictions

            # Save trained model
            filename = (
                f"rf_{approach}_{name}"
                .lower()
                .replace(" ", "_")
                .replace("+", "plus")
            )

            joblib.dump(
                model,
                MODELS_DIR / f"{filename}.joblib"
            )

            # Internal Random Forest feature importance
            for feature, importance in zip(
                features,
                model.feature_importances_
            ):

                importance_records.append({
                    "Approach": approach,
                    "Feature Set": name,
                    "Feature": feature,
                    "Importance": importance
                })

            # Permutation importance for direct full model
            if approach == "Direct" and name == "All Features":

                perm = permutation_importance(
                    model,
                    test[features],
                    y_test,
                    n_repeats=20,
                    random_state=RANDOM_STATE,
                    scoring="neg_mean_absolute_error",
                    n_jobs=-1
                )

                importance_df = pd.DataFrame({
                    "Feature": features,
                    "Importance": perm.importances_mean,
                    "Std": perm.importances_std
                })

                importance_df.to_csv(
                    OUTPUT_DIR / "feature_importance.csv",
                    index=False
                )

                joblib.dump(
                    model,
                    MODELS_DIR / "random_forest_model.joblib"
                )

            print(
                f"Random Forest | {approach} | {name}"
            )

            print(metrics)

    # Add Linear Regression results
    rf_results = pd.DataFrame(results)

    final_results = pd.concat(
        [rf_results, linear_results],
        ignore_index=True
    )

    # Sort results by MAE
    final_results = final_results.sort_values(
        by="MAE",
        ascending=True
    ).reset_index(drop=True)

    final_results.insert(
        0,
        "Rank",
        range(1, len(final_results) + 1)
    )

    # Load Linear Regression predictions
    linear_predictions = pd.read_csv(
        OUTPUT_DIR / "linear_regression_predictions.csv"
    )

    if len(linear_predictions) != len(predictions_df):
        raise ValueError("Prediction lengths do not match.")

    # Confirm both experiments use the same test records
    import numpy as np

    np.testing.assert_allclose(
        linear_predictions["time_seconds"],
        predictions_df["time_seconds"]
    )

    np.testing.assert_allclose(
        linear_predictions["Actual"],
        predictions_df["Actual"]
    )

    for column in linear_predictions.columns:

        if column not in [
            "time_seconds",
            "Actual",
            "Persistence"
        ]:

            predictions_df[f"LR | {column}"] = (
                linear_predictions[column].values
            )

    # Save complete results
    final_results.to_csv(
        OUTPUT_DIR / "final_model_comparison.csv",
        index=False
    )

    predictions_df.to_csv(
        OUTPUT_DIR / "final_predictions.csv",
        index=False
    )

    pd.DataFrame(importance_records).to_csv(
        OUTPUT_DIR / "rf_internal_importance.csv",
        index=False
    )

    # Calculate improvement over persistence baseline
    baseline_mae = rf_results.iloc[0]["MAE"]

    final_results["MAE_Improvement_Percent"] = (
        (baseline_mae - final_results["MAE"])
        / baseline_mae * 100
    ).round(4)

    final_results.to_csv(
        OUTPUT_DIR / "final_model_comparison.csv",
        index=False
    )

    # Print results
    print("\nFINAL MODEL COMPARISON")
    print("======================")

    print(final_results.to_string(index=False))

    print("\nBEST OBSERVED RESULT")
    print("====================")

    print(final_results.iloc[0].to_string())

    print("\nAll model results saved.")

    return final_results, predictions_df
