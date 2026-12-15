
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


def run_experiments(df):

    # Chronological train/test split
    split_index = int(len(df) * TRAIN_RATIO)

    train = df.iloc[:split_index]
    test = df.iloc[split_index:]

    y_train = train["target_next_speed"]
    y_test = test["target_next_speed"]

    print("\nMODEL TRAINING")
    print("--------------")
    print("Training records:", len(train))
    print("Testing records:", len(test))

    results = []

    # Persistence baseline
    baseline_prediction = test[SPEED_COL].values

    baseline_metrics = calculate_metrics(
        y_test,
        baseline_prediction
    )

    results.append({
        "Model": "Persistence Baseline",
        **baseline_metrics
    })

    final_model = None
    final_predictions = None

    # Train four Random Forest experiments
    for name, features in FEATURE_SETS.items():

        print("\nTraining:", name)

        X_train = train[features]
        X_test = test[features]

        model = RandomForestRegressor(
            n_estimators=N_ESTIMATORS,
            random_state=RANDOM_STATE,
            min_samples_leaf=2,
            n_jobs=-1
        )

        model.fit(X_train, y_train)

        predictions = model.predict(X_test)

        metrics = calculate_metrics(
            y_test,
            predictions
        )

        results.append({
            "Model": name,
            **metrics
        })

        print("MAE:", metrics["MAE"])
        print("RMSE:", metrics["RMSE"])
        print("R2:", metrics["R2"])

        # Save final model
        if name == "All Features":

            final_model = model

            final_predictions = pd.DataFrame({

                "time_seconds": test["time_seconds"].values,

                "current_speed": test[SPEED_COL].values,

                "actual_next_speed": y_test.values,

                "predicted_next_speed": predictions

            })

            joblib.dump(
                model,
                MODELS_DIR / "random_forest_model.joblib"
            )

    # Save predictions
    final_predictions.to_csv(
        OUTPUT_DIR / "predictions.csv",
        index=False
    )

    # Calculate permutation feature importance
    features = FEATURE_SETS["All Features"]

    importance_result = permutation_importance(
        final_model,
        test[features],
        y_test,
        n_repeats=20,
        random_state=RANDOM_STATE,
        scoring="neg_mean_absolute_error",
        n_jobs=-1
    )

    importance_df = pd.DataFrame({

        "Feature": features,

        "Importance": importance_result.importances_mean,

        "Std": importance_result.importances_std

    })

    importance_df = importance_df.sort_values(
        "Importance",
        ascending=False
    )

    importance_df.to_csv(
        OUTPUT_DIR / "feature_importance.csv",
        index=False
    )

    return results, final_predictions, importance_df


if __name__ == "__main__":

    from data_cleaning import clean_dataset
    from numerical_features import create_numerical_features

    data = clean_dataset()

    data = create_numerical_features(data)

    results, predictions, importance = run_experiments(data)

    print("\nFEATURE IMPORTANCE")
    print(importance)