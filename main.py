
import pandas as pd

from config import OUTPUT_DIR, SPEED_COL

from data_cleaning import clean_dataset

from numerical_features import (
    create_numerical_features
)

from linear_regression import (
    run_linear_regression
)

from final_model_comparison import (
    run_final_comparison
)

from final_visualization import (
    create_final_visualizations
)

from evaluation import create_plots


def main():

    print("=" * 50)
    print("NUMERICAL METHODS AND MACHINE LEARNING PROJECT")
    print("=" * 50)

    # STEP 1: Dataset cleaning

    print("\nSTEP 1: DATASET CLEANING")

    clean_df = clean_dataset()

    # STEP 2: Numerical methods

    print("\nSTEP 2: NUMERICAL FEATURE ENGINEERING")

    feature_df = create_numerical_features(
        clean_df
    )

    # Save numerical features
    feature_df.to_csv(
        OUTPUT_DIR / "numerical_features.csv",
        index=False
    )

    print("\nFirst five numerical feature records:")

    print(
        feature_df[[
            "time_seconds",
            SPEED_COL,
            "dv_dt",
            "cum_int_speed_dt",
            "target_next_speed"
        ]].head().to_string(index=False)
    )

    # STEP 3: Linear Regression

    print("\nSTEP 3: LINEAR REGRESSION")

    linear_results = run_linear_regression(
        feature_df
    )

    # STEP 4: Random Forest and combined evaluation

    print("\nSTEP 4: RANDOM FOREST AND MODEL COMPARISON")

    results, predictions = run_final_comparison(
        feature_df,
        linear_results
    )

    # STEP 5: Original numerical method graphs

    print("\nSTEP 5: NUMERICAL METHOD VISUALIZATIONS")

    split_index = int(len(feature_df) * 0.80)
    test = feature_df.iloc[split_index:]

    original_predictions = pd.DataFrame({

        "time_seconds": test["time_seconds"].values,

        "current_speed": test[SPEED_COL].values,

        "actual_next_speed": predictions["Actual"].values,

        "predicted_next_speed": predictions[
            "RF | Direct | All Features"
        ].values
    })

    original_predictions.to_csv(
        OUTPUT_DIR / "predictions.csv",
        index=False
    )

    importance = pd.read_csv(
        OUTPUT_DIR / "feature_importance.csv"
    )

    create_plots(
        clean_df,
        feature_df,
        original_predictions,
        importance
    )

    # STEP 6: Final model comparison graphs

    print("\nSTEP 6: FINAL MODEL VISUALIZATIONS")

    create_final_visualizations()

    # STEP 7: Project summary

    print("\n" + "=" * 50)
    print("FINAL PROJECT SUMMARY")
    print("=" * 50)

    print("Clean dataset records:", len(clean_df))
    print("Usable feature records:", len(feature_df))
    print("Numerical methods: 2")
    print("ML algorithms: 2")
    print("Evaluation configurations:", len(results))

    print("\nNumerical methods:")
    print("1. Backward Difference")
    print("2. Cumulative Trapezoidal Rule")

    print("\nMachine learning models:")
    print("1. Random Forest Regression")
    print("2. Linear Regression")

    print("\nBenchmark:")
    print("Persistence Baseline")

    print("\nBEST OBSERVED MODEL RESULT")
    print(results.iloc[0].to_string())

    print("\nAll models, metrics and graphs saved.")

    print("=" * 50)
    print("PROJECT EXECUTION COMPLETED")
    print("=" * 50)


if __name__ == "__main__":
    main()
