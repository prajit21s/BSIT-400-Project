
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from config import OUTPUT_DIR, PLOTS_DIR


def create_final_visualizations():

    results = pd.read_csv(
        OUTPUT_DIR / "final_model_comparison.csv"
    )

    predictions = pd.read_csv(
        OUTPUT_DIR / "final_predictions.csv"
    )

    results["Label"] = (
        results["Algorithm"] + " | "
        + results["Approach"] + " | "
        + results["Features"]
    )

    # 1. Compare evaluation metrics
    for metric in ["MAE", "RMSE", "R2"]:

        ascending = metric != "R2"

        ordered = results.sort_values(
            metric,
            ascending=ascending
        )

        plt.figure(figsize=(13, 9))

        plt.barh(
            ordered["Label"],
            ordered[metric]
        )

        plt.gca().invert_yaxis()

        for i, value in enumerate(ordered[metric]):

            plt.text(
                value,
                i,
                f" {value:.4f}",
                va="center",
                fontsize=9
            )

        plt.xlabel(metric)
        plt.title(f"Final Model Comparison - {metric}")
        plt.margins(x=0.12)
        plt.grid(axis="x", alpha=0.3)
        plt.tight_layout()

        plt.savefig(
            PLOTS_DIR / f"final_{metric.lower()}_comparison.png",
            dpi=300
        )

        plt.close()

    # 2. Compare both algorithms using the same configuration
    # Fixed configuration: Speed Change + Differentiation
    rf_column = (
        "RF | Speed Change | Speed + Differentiation"
    )

    lr_column = (
        "LR | Speed Change | Speed + Differentiation"
    )

    plt.figure(figsize=(13, 6))

    plt.plot(
        predictions["Actual"],
        label="Actual Speed",
        linewidth=2
    )

    plt.plot(
        predictions["Persistence"],
        label="Persistence",
        linestyle="--",
        alpha=0.8
    )

    plt.plot(
        predictions[rf_column],
        label="Random Forest",
        alpha=0.8
    )

    plt.plot(
        predictions[lr_column],
        label="Linear Regression",
        alpha=0.8
    )

    plt.xlabel("Test Sample (Chronological Order)")
    plt.ylabel("Speed")
    plt.title(
        "Next-Speed Prediction Comparison\n"
        "Speed + Differentiation, Speed-Change Target"
    )

    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        PLOTS_DIR / "final_prediction_comparison.png",
        dpi=300
    )

    plt.close()

    # 3. Calculate residuals
    actual = predictions["Actual"]

    residuals = pd.DataFrame({

        "Persistence": (
            actual - predictions["Persistence"]
        ),

        "Random Forest": (
            actual - predictions[rf_column]
        ),

        "Linear Regression": (
            actual - predictions[lr_column]
        )
    })

    residuals.to_csv(
        OUTPUT_DIR / "final_residuals.csv",
        index=False
    )

    # Residual graph
    plt.figure(figsize=(13, 6))

    for column in residuals.columns:

        plt.plot(
            residuals[column],
            label=column,
            alpha=0.8
        )

    plt.axhline(
        y=0,
        linestyle="--",
        color="black"
    )

    plt.xlabel("Test Sample")
    plt.ylabel("Residual (Actual - Predicted)")
    plt.title("Prediction Error Comparison")

    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        PLOTS_DIR / "final_residual_comparison.png",
        dpi=300
    )

    plt.close()

    # Residual statistics
    summary = []

    for column in residuals.columns:

        values = residuals[column]

        summary.append({
            "Model": column,
            "Mean Error": values.mean(),
            "Std Error": values.std(),
            "MAE": np.abs(values).mean(),
            "Maximum Absolute Error": np.abs(values).max()
        })

    summary_df = pd.DataFrame(summary)

    summary_df.to_csv(
        OUTPUT_DIR / "residual_summary.csv",
        index=False
    )

    print("\nRESIDUAL ANALYSIS")
    print("=================")
    print(summary_df.to_string(index=False))

    print("\nFinal comparison graphs saved successfully.")


if __name__ == "__main__":
    create_final_visualizations()
