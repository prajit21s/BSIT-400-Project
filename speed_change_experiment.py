
import pandas as pd

from sklearn.ensemble import RandomForestRegressor

from config import (
    SPEED_COL,
    TRAIN_RATIO,
    RANDOM_STATE,
    N_ESTIMATORS,
    OUTPUT_DIR
)

from data_cleaning import clean_dataset
from numerical_features import create_numerical_features
from evaluation import calculate_metrics


def run_speed_change_experiment():

    # Load and prepare dataset
    df = clean_dataset()
    df = create_numerical_features(df)

    # Calculate speed change
    df["target_speed_change"] = (
        df["target_next_speed"] - df[SPEED_COL]
    )

    # Chronological split
    split_index = int(len(df) * TRAIN_RATIO)

    train = df.iloc[:split_index]
    test = df.iloc[split_index:]

    y_train = train["target_speed_change"]
    y_test = test["target_next_speed"]

    # Feature combinations
    feature_sets = {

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

    results = []

    # Persistence baseline
    baseline = test[SPEED_COL].values

    results.append({
        "Model": "Persistence Baseline",
        **calculate_metrics(y_test, baseline)
    })

    predictions_data = {
        "Actual": y_test.values,
        "Persistence": baseline
    }

    # Train Random Forest models
    for name, features in feature_sets.items():

        print("\nTraining:", name)

        model = RandomForestRegressor(
            n_estimators=N_ESTIMATORS,
            random_state=RANDOM_STATE,
            min_samples_leaf=2,
            n_jobs=-1
        )

        # Train using speed change
        model.fit(
            train[features],
            y_train
        )

        predicted_change = model.predict(
            test[features]
        )

        # Reconstruct predicted next speed
        predicted_speed = (
            test[SPEED_COL].values + predicted_change
        )

        # Evaluate reconstructed speed
        metrics = calculate_metrics(
            y_test,
            predicted_speed
        )

        results.append({
            "Model": name,
            **metrics
        })

        predictions_data[name] = predicted_speed

        print("MAE:", metrics["MAE"])
        print("RMSE:", metrics["RMSE"])
        print("R2:", metrics["R2"])

    # Save results
    results_df = pd.DataFrame(results)

    results_df.to_csv(
        OUTPUT_DIR / "speed_change_metrics.csv",
        index=False
    )

    predictions_df = pd.DataFrame(
        predictions_data
    )

    predictions_df.to_csv(
        OUTPUT_DIR / "speed_change_predictions.csv",
        index=False
    )

    print("\nSPEED CHANGE MODEL COMPARISON")
    print("-----------------------------")

    print(results_df.to_string(index=False))

    print("\nResults saved successfully.")


if __name__ == "__main__":

    run_speed_change_experiment()
