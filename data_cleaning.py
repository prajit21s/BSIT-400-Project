
import pandas as pd

from config import (
    INPUT_FILE,
    OUTPUT_DIR,
    TIMESTAMP_COL,
    SPEED_COL,
    TIME_SCALE_TO_SECONDS
)


def convert_timestamp(series):

    # Check whether timestamps are numeric
    numeric_time = pd.to_numeric(series, errors="coerce")

    if numeric_time.notna().all():

        return (
            numeric_time - numeric_time.iloc[0]
        ) * TIME_SCALE_TO_SECONDS

    # Otherwise, try datetime conversion
    datetime_time = pd.to_datetime(
        series, errors="coerce", utc=True
    )

    if datetime_time.notna().all():

        return (
            datetime_time - datetime_time.iloc[0]
        ).dt.total_seconds()

    raise ValueError("Invalid timestamp format.")


def clean_dataset():

    df = pd.read_csv(INPUT_FILE)

    # Remove unnecessary spaces from column names
    df.columns = df.columns.str.strip()

    # Check required columns
    required = [TIMESTAMP_COL, SPEED_COL]

    for col in required:
        if col not in df.columns:
            raise ValueError(
                f"Column '{col}' not found. "
                f"Available columns: {df.columns.tolist()}"
            )

    # Convert speed into numeric values
    df[SPEED_COL] = pd.to_numeric(
        df[SPEED_COL], errors="coerce"
    )

    # Convert timestamps into seconds
    df["time_seconds"] = convert_timestamp(
        df[TIMESTAMP_COL]
    )

    # Remove missing timestamps and speed values
    df = df.dropna(
        subset=["time_seconds", SPEED_COL]
    )

    # Arrange records chronologically
    df = df.sort_values("time_seconds")

    # Remove duplicate timestamps
    df = df.drop_duplicates(
        subset=["time_seconds"],
        keep="first"
    )

    # Check time intervals
    intervals = df["time_seconds"].diff().dropna()

    if (intervals <= 0).any():
        raise ValueError(
            "Timestamps must be strictly increasing."
        )

    if len(df) > 1000:
        raise ValueError(
            "Dataset exceeds the 1000-row limit."
        )

    # Save cleaned dataset
    output_file = OUTPUT_DIR / "cleaned_dataset.csv"

    df.to_csv(output_file, index=False)

    print("\nDATASET CLEANING SUMMARY")
    print("------------------------")
    print("Total clean records:", len(df))
    print("Missing values:", df[required].isnull().sum().sum())
    print("Duplicate timestamps:", 0)
    print("Minimum time interval:", intervals.min())
    print("Maximum time interval:", intervals.max())
    print("Median time interval:", intervals.median())
    print("Saved to:", output_file)

    return df


if __name__ == "__main__":
    clean_dataset()
