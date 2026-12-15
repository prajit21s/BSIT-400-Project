# BSIT 400 – Numerical Methods and Machine Learning Project

## Overview

This Python project investigates next-step speed prediction using time-series speed measurements, numerical feature engineering and machine learning. It compares linear regression and random forest regression against a persistence baseline to evaluate the usefulness of numerical features.

## Objectives

- Prepare and clean time-series speed data.
- Apply backward difference to estimate the rate of change of speed.
- Apply the cumulative trapezoidal rule to integrate speed over time.
- Train and compare regression models for next-step speed prediction.
- Generate evaluation results, predictions and visualizations.

## Dataset

The input file is `dataset/clean_dataset.csv`. The configured columns are `Time` and `Speed`. Time is recorded in milliseconds and converted to seconds before numerical calculations. The project uses a chronological 80/20 training/testing split. Random forest is configured with 300 trees and a random seed of 42.

## Methods

- **Backward difference:** estimates the speed derivative using successive observations: `(v[i] - v[i-1]) / (t[i] - t[i-1])`.
- **Cumulative trapezoidal rule:** approximates the integral of speed by accumulating `(v[i] + v[i-1]) * (t[i] - t[i-1]) / 2`.
- **Linear regression:** provides a linear predictive model.
- **Random forest regression:** combines decision trees to model nonlinear relationships.
- **Persistence baseline:** uses the current speed as the next-step prediction for comparison.

## Project structure

```text
BSIT-400-Project/
├── dataset/
│   └── clean_dataset.csv
├── outputs/
│   ├── plots/
│   └── models/
├── config.py
├── data_cleaning.py
├── numerical_features.py
├── linear_regression.py
├── random_forest.py
├── evaluation.py
├── final_model_comparison.py
├── final_visualization.py
├── speed_change_experiment.py
├── verify_results.py
├── main.py
├── requirements.txt
├── .gitignore
└── README.md
```

## Installation

Clone the repository and enter the project directory:

```bash
git clone https://github.com/prajit21s/BSIT-400-Project.git
cd BSIT-400-Project
```

Create and activate a virtual environment (macOS/Linux):

```bash
python3 -m venv .venv
source .venv/bin/activate
```

On Windows PowerShell, use `python -m venv .venv` followed by `.\.venv\Scripts\Activate.ps1` instead.

Install the required packages:

```bash
pip install -r requirements.txt
```

## Running the project

```bash
python main.py
```

The main program cleans the dataset, creates numerical features, trains the models, compares their performance, produces visualizations and prints a project summary.

## Outputs and evaluation

Generated artifacts are stored in `outputs/`, including numerical features, predictions, feature importance, model artifacts and plots. The program reports the best observed model configuration based on its comparison results. Consult the generated results for the actual performance figures.

## Limitations

Next-step prediction accuracy depends on the quality and sampling of the input time series. A model evaluated on this dataset may not generalize to other operating conditions. The persistence baseline provides an important reference when assessing the benefits of more complex models.

## Academic purpose

Developed for the BSIT 400 Numerical Methods course as an academic demonstration of numerical differentiation, numerical integration, regression and machine learning evaluation using Python.
