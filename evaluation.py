
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

from config import (
    SPEED_COL,
    OUTPUT_DIR,
    PLOTS_DIR
)


def calculate_metrics(actual, predicted):

    mae = mean_absolute_error(actual, predicted)

    rmse = np.sqrt(
        mean_squared_error(actual, predicted)
    )

    r2 = r2_score(actual, predicted)

    return {
        "MAE": round(mae, 4),
        "RMSE": round(rmse, 4),
        "R2": round(r2, 4)
    }


def save_metrics(results):

    df = pd.DataFrame(results)

    df.to_csv(
        OUTPUT_DIR / "metrics.csv",
        index=False
    )

    print("\nMODEL COMPARISON")
    print("----------------")
    print(df.to_string(index=False))


def create_plots(clean_df, feature_df, predictions, importance):

    # 1. Speed vs Time
    plt.figure(figsize=(10, 5))

    plt.plot(
        clean_df["time_seconds"],
        clean_df[SPEED_COL]
    )

    plt.xlabel("Time (seconds)")
    plt.ylabel("Speed")
    plt.title("Vehicle Speed vs Time")
    plt.grid(True)

    plt.tight_layout()

    plt.savefig(PLOTS_DIR / "speed_time.png")
    plt.close()


    # 2. Acceleration vs Time
    plt.figure(figsize=(10, 5))

    plt.plot(
        feature_df["time_seconds"],
        feature_df["dv_dt"]
    )

    plt.xlabel("Time (seconds)")
    plt.ylabel("Rate of Change of Speed")
    plt.title("Numerical Differentiation")
    plt.grid(True)

    plt.tight_layout()

    plt.savefig(PLOTS_DIR / "acceleration_time.png")
    plt.close()


    # 3. Cumulative Integration vs Time
    plt.figure(figsize=(10, 5))

    plt.plot(
        feature_df["time_seconds"],
        feature_df["cum_int_speed_dt"]
    )

    plt.xlabel("Time (seconds)")
    plt.ylabel("Cumulative Speed-Time Integral")
    plt.title("Numerical Integration")
    plt.grid(True)

    plt.tight_layout()

    plt.savefig(PLOTS_DIR / "cumulative_integration.png")
    plt.close()


    # 4. Actual vs Predicted Speed
    plt.figure(figsize=(10, 5))

    plt.plot(
        predictions["actual_next_speed"].values,
        label="Actual Speed"
    )

    plt.plot(
        predictions["predicted_next_speed"].values,
        label="Predicted Speed"
    )

    plt.xlabel("Test Sample")
    plt.ylabel("Speed")
    plt.title("Actual vs Predicted Speed")
    plt.legend()
    plt.grid(True)

    plt.tight_layout()

    plt.savefig(PLOTS_DIR / "actual_vs_predicted.png")
    plt.close()


    # 5. Feature Importance
    plt.figure(figsize=(9, 5))

    plt.barh(
        importance["Feature"],
        importance["Importance"]
    )

    plt.xlabel("Permutation Importance")
    plt.ylabel("Features")
    plt.title("Feature Importance")

    plt.tight_layout()

    plt.savefig(PLOTS_DIR / "feature_importance.png")
    plt.close()


    print("\nAll graphs saved successfully.")
