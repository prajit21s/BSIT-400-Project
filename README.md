# Vehicle Speed Prediction Using Numerical Methods and Machine Learning

## 1. Project Overview

This project investigates whether numerical differentiation and numerical integration improve short-term vehicle speed prediction using GPS telemetry. Two machine learning algorithms, Random Forest Regression and Linear Regression, are evaluated against a persistence baseline using chronological observations.

## 2. Objectives

- Apply backward finite differences and cumulative trapezoidal integration to extract numerical features from discrete vehicle speed measurements.
- Compare Linear Regression and Random Forest Regression using different feature combinations and prediction targets, evaluated against persistence using MAE, RMSE and R².

## 3. Dataset

Original file: `ISCON_PDPU+1_12_02_2018_08_47_22.txt` (vehicle telemetry log supplied for the project).

| Property | Value |
|---|---:|
| Original records (reported during preprocessing) | 1,565 |
| Selected continuous subset | 600 |
| Original columns | 5 |
| Missing values after cleaning | 0 |
| Duplicate timestamps after cleaning | 0 |
| Usable supervised samples | 598 |
| Training samples | 478 |
| Testing samples | 120 |
| Separate validation samples | 0 |
| Minimum sampling interval | 1 second |
| Median sampling interval | 1 second |
| Maximum sampling interval | 2 seconds |

The five original columns are `Latitude`, `Longitude`, `Accuracy`, `Speed` and `Time`. The timestamp is recorded in Unix milliseconds. Only `Speed` and `Time` are used to construct the prediction features; the other columns are retained in the dataset but excluded from model inputs. The original publisher, dataset license and physical speed unit have not been independently verified.

The input required by the current pipeline is the already selected 600-row CSV at `dataset/clean_dataset.csv`. The pipeline does not automatically parse the full original TXT file or recreate the original subset selection.

## 4. Numerical Methods

### Backward Difference

The rate of change of speed at observation i is approximated by:

```text
a[i] = (v[i] - v[i-1]) / (t[i] - t[i-1])
```

This method uses only current and previous observations. A centered difference using the next speed was excluded because it would introduce target leakage in next-step prediction.

### Cumulative Trapezoidal Integration

```text
I[0] = 0
I[i] = I[i-1] + (v[i] + v[i-1]) / 2 * (t[i] - t[i-1])
```

The integral represents accumulated speed over time. It should not be described as distance in metres unless the speed unit is confirmed to be metres per second.

## 5. Machine Learning Methodology

- **Model 1: Random Forest Regression** — 300 trees, `random_state=42`, `min_samples_leaf=2`, `n_jobs=-1`.
- **Model 2: Linear Regression** — ordinary least squares with an intercept, using scikit-learn defaults.
- **Benchmark: Persistence** — predicts the next observed speed as the current speed; no training is required.

Both algorithms are trained using four feature combinations:

1. Current speed only.
2. Speed and backward difference (`dv_dt`).
3. Speed and cumulative integration (`cum_int_speed_dt`).
4. All three features.

Two target formulations are evaluated: direct next-speed prediction and speed-change prediction, where the predicted change is added to current speed to reconstruct the next speed. This yields 16 trained configurations and one persistence benchmark. Ordinary least squares gives equivalent reconstructed predictions for both targets when current speed is included as a predictor and an intercept is fitted.

Timestamps are converted to elapsed seconds, records are sorted chronologically, duplicate timestamps are removed, and features are calculated using observed time intervals. No categorical encoding or feature scaling is applied. The first row has no backward difference and the last row has no next-speed label, leaving 598 samples. The first 478 supervised samples are used for training and the remaining 120 for rolling one-step-ahead evaluation. Each prediction assumes current speed is available. The forecast horizon is the next observation, not a fixed one-second interval.

## 6. Project Structure

```text
Numerical_Methods_Project/
├── README.md
├── requirements.txt
├── config.py
├── data_cleaning.py
├── numerical_features.py
├── random_forest.py
├── speed_change_experiment.py
├── linear_regression.py
├── final_model_comparison.py
├── evaluation.py
├── final_visualization.py
├── main.py
├── verify_results.py                  # Optional verification script, if added
├── dataset/
│   ├── clean_dataset.csv
│   └── ISCON_PDPU+1_12_02_2018_08_47_22.txt
└── outputs/                           # Generated during execution
    ├── cleaned_dataset.csv
    ├── numerical_features.csv
    ├── final_model_comparison.csv
    ├── final_predictions.csv
    ├── linear_regression_metrics.csv
    ├── linear_regression_predictions.csv
    ├── linear_regression_coefficients.csv
    ├── feature_importance.csv
    ├── rf_internal_importance.csv
    ├── final_residuals.csv
    ├── residual_summary.csv
    ├── predictions.csv
    ├── models/
    └── plots/
```

Earlier standalone experiment files are retained for reproducibility. `main.py` runs the final combined implementation; the earlier scripts do not need to be run separately.

## 7. Installation and Execution

Python 3.12 was used in the reported local implementation. Open a terminal in the project directory.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

On Windows PowerShell, activate the environment with `.venv\Scripts\Activate.ps1` instead.

Required packages: `pandas`, `numpy`, `scikit-learn`, `matplotlib` and `joblib`.

Confirm that `dataset/clean_dataset.csv` exists and that `config.py` contains:

```python
INPUT_FILE = DATASET_DIR / "clean_dataset.csv"
TIMESTAMP_COL = "Time"
SPEED_COL = "Speed"
TIME_SCALE_TO_SECONDS = 0.001
TRAIN_RATIO = 0.80
RANDOM_STATE = 42
N_ESTIMATORS = 300
```

Run the complete pipeline:

```bash
python main.py
```

The pipeline creates output directories, cleans the dataset, calculates numerical features, trains both algorithms, evaluates the models, saves fitted estimators and generates plots.

View the combined results:

```bash
python -c "import pandas as pd; print(pd.read_csv('outputs/final_model_comparison.csv').to_string(index=False))"
```

On macOS, open the generated figures with `open outputs/plots`.

## 8. Experimental Results

The following point estimates are from the successful final execution reported by the project team. Linear Regression results for the two equivalent target formulations are listed once.

| Algorithm | Target | Features | MAE | RMSE | R² |
|---|---|---|---:|---:|---:|
| Persistence | Direct | Speed | 0.6852 | 1.0280 | 0.9611 |
| Linear Regression | Both | Speed | 0.6920 | **1.0256** | **0.9613** |
| Linear Regression | Both | Speed + differentiation | **0.6813** | 1.0608 | 0.9586 |
| Linear Regression | Both | Speed + integration | 0.7179 | 1.0353 | 0.9606 |
| Linear Regression | Both | All features | 0.7001 | 1.0672 | 0.9581 |
| Random Forest | Direct | Speed | 0.8678 | 1.1576 | 0.9507 |
| Random Forest | Direct | Speed + differentiation | 0.7765 | 1.0974 | 0.9557 |
| Random Forest | Direct | Speed + integration | 0.8735 | 1.1595 | 0.9506 |
| Random Forest | Direct | All features | 0.8032 | 1.1095 | 0.9547 |
| Random Forest | Speed change | Speed | 0.8634 | 1.1600 | 0.9505 |
| Random Forest | Speed change | Speed + differentiation | 0.7309 | 1.0449 | 0.9599 |
| Random Forest | Speed change | Speed + integration | 1.4100 | 1.6028 | 0.9055 |
| Random Forest | Speed change | All features | 1.0587 | 1.3303 | 0.9349 |

MAE and RMSE are expressed in the original speed units; lower is better. R² is dimensionless; higher is better.

### Findings

- Linear Regression with differentiation achieves the lowest observed MAE, 0.6813, an improvement of approximately 0.57% over persistence. Its RMSE and R² are worse than persistence, so overall superiority is not established.
- Speed-only Linear Regression achieves the lowest RMSE and highest R², but its MAE is worse than persistence.
- Every Random Forest configuration performs worse than persistence on all three metrics.
- Adding differentiation reduces MAE relative to the corresponding speed-only configuration for both algorithms. Adding cumulative integration alone increases MAE in both algorithms and both target formulations.
- Permutation importance for the direct, all-feature Random Forest was 4.989708 for speed, 0.05118825 for differentiation and effectively zero for integration. These values represent changes in MAE after feature permutation, not percentages.

## 9. Generated Visualizations

The final pipeline generates ten PNG figures in `outputs/plots/`:

- `speed_time.png`
- `acceleration_time.png`
- `cumulative_integration.png`
- `actual_vs_predicted.png`
- `feature_importance.png`
- `final_mae_comparison.png`
- `final_rmse_comparison.png`
- `final_r2_comparison.png`
- `final_prediction_comparison.png`
- `final_residual_comparison.png`

The final prediction and residual comparison figures use speed-change prediction with speed and differentiation for both trained algorithms, alongside persistence. The original prediction and importance plots refer to the direct all-feature Random Forest configuration.

## 10. Reproducibility and Limitations

- Preserve the exact 600-row input CSV, source scripts and output files. Exact original subset boundaries and the raw-to-CSV extraction procedure should be documented if available.
- The training/test split is chronological and Random Forest uses seed 42. Exact installed package versions have not been recorded in the supplied execution output. Capture them with `python -m pip freeze > environment-lock.txt` after reproducing the results.
- The same 120 test samples were examined repeatedly; no independent validation set or external journey was used. Results are exploratory comparisons rather than independent confirmation of the selected model.
- Outlier counts and physical speed units remain unverified. The implemented pipeline does not perform a documented outlier-removal procedure.
- The dataset represents one telemetry recording and cannot establish generalization to other journeys.
- Confidence intervals have not yet been verified. If the optional `verify_results.py` script has been added, run `python verify_results.py` to calculate moving-block bootstrap intervals from the saved predictions and inspect the generated interval CSVs. These intervals would quantify conditional evaluation uncertainty, not remove model-selection bias.
- The small observed MAE improvement should not be interpreted as statistically significant without appropriate uncertainty analysis.

## 11. References

- Altaç, Z. (2025). *Numerical methods for scientists and engineers: With pseudocodes*. CRC Press. https://doi.org/10.1201/9781003474944
- Breiman, L. (2001). Random forests. *Machine Learning, 45*, 5–32. https://doi.org/10.1023/A:1010933404324
- scikit-learn developers. (n.d.). RandomForestRegressor. https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestRegressor.html
- scikit-learn developers. (n.d.). LinearRegression. https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LinearRegression.html
- scikit-learn developers. (n.d.). Regression metrics. https://scikit-learn.org/stable/modules/model_evaluation.html#regression-metrics
- Project-supplied telemetry recording: `ISCON_PDPU+1_12_02_2018_08_47_22.txt`. Original publisher and license unverified.

## 12. Conclusion

Numerical differentiation provides useful predictive information in this experiment, while cumulative integration does not improve average absolute prediction error. Linear Regression with differentiation is the preferred observed configuration by MAE, but the marginal improvement and conflicting metrics do not justify claiming a reliable advantage over persistence. The principal contribution is the comparative evaluation of numerical features and two trained regression algorithms on discrete telemetry data.
