
import pandas as pd

from config import SPEED_COL


def numerical_differentiation(df):

    df = df.copy()

    # Change in speed
    dv = df[SPEED_COL].diff()

    # Change in time
    dt = df["time_seconds"].diff()

    # Backward difference
    df["dv_dt"] = dv / dt

    return df


def numerical_integration(df):

    df = df.copy()

    # Time interval
    dt = df["time_seconds"].diff()

    # Average speed between two observations
    average_speed = (
        df[SPEED_COL] + df[SPEED_COL].shift(1)
    ) / 2

    # Trapezoidal integration
    interval_area = average_speed * dt

    # Cumulative integration
    df["cum_int_speed_dt"] = (
        interval_area.fillna(0).cumsum()
    )

    return df


def create_numerical_features(df):

    # Apply numerical differentiation
    df = numerical_differentiation(df)

    # Apply numerical integration
    df = numerical_integration(df)

    # Create next-step prediction target
    df["target_next_speed"] = (
        df[SPEED_COL].shift(-1)
    )

    # Remove rows with unavailable values
    df = df.dropna(
        subset=[
            "dv_dt",
            "cum_int_speed_dt",
            "target_next_speed"
        ]
    )

    df = df.reset_index(drop=True)

    print("\nNUMERICAL METHODS SUMMARY")
    print("-------------------------")
    print("Usable records:", len(df))
    print("Differentiation: Backward Difference")
    print("Integration: Cumulative Trapezoidal Rule")

    return df


if __name__ == "__main__":

    from data_cleaning import clean_dataset

    data = clean_dataset()

    result = create_numerical_features(data)

    print(result.head())
