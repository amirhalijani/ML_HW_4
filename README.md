# Linear Regression and K-Fold Cross-Validation
### A Comparative Study on Abalone and Parkinson's Telemonitoring

This repository contains a Jupyter Notebook project exploring Linear Regression on two real-world datasets and comparing a baseline model with a coefficient-thresholded variant. The experiments evaluate K-Fold Cross-Validation for **K = 5 through 15**, using Mean Squared Error (MSE) as the primary metric.

> **Important experimental note:** The notebook implements the adopted interpretation of the assignment's 30% coefficient rule as setting coefficients satisfying `abs(coef) > 0.30 * min(abs(coef))` to zero. Under this rule, the experiments observed that all fitted coefficients were set to zero in each evaluated fold. This is a highly aggressive rule and should be interpreted as the specific implementation tested—not as a general recommendation for feature selection.

## Project Objectives

- Load and inspect the Abalone and Parkinsons Telemonitoring datasets.
- Perform exploratory data analysis (EDA), including descriptive statistics, target and feature distributions, correlations, and outlier inspection.
- Build preprocessing pipelines and Linear Regression models.
- Evaluate baseline performance and residual behavior.
- Compare K-Fold Cross-Validation results across K values from 5 to 15.
- Analyze fitted regression coefficients and apply the specified coefficient-thresholding procedure.
- Compare original and modified models using validation MSE and visualize the results.
- Discuss methodological limitations and interpret findings.

## Datasets and Prediction Tasks

| Dataset | Regression target | Feature preparation |
|---|---|---|
| Abalone | `Rings` | One-hot encoding of categorical `Sex`; numerical feature imputation and standardization |
| Parkinsons Telemonitoring | `motor_UPDRS` | Exclude participant identifier `subject#`; numerical feature imputation and standardization |
| Parkinsons Telemonitoring | `total_UPDRS` | Exclude participant identifier `subject#`; numerical feature imputation and standardization |

Dataset dimensions reported by the notebook:

- **Abalone:** 4,177 observations; 8 original input features and one target.
- **Parkinsons Telemonitoring:** 5,875 observations; 19 input features after excluding `subject#`; two target variables evaluated separately.

The datasets are fetched through the `ucimlrepo` package (UCI Machine Learning Repository).

## Methodology

1. **Environment setup and data acquisition**
2. **Dataset overview and data-quality checks**
3. **Exploratory Data Analysis**
4. **Preprocessing pipelines**
   - Median imputation
   - StandardScaler for numerical features
   - OneHotEncoder for Abalone's categorical feature
5. **Baseline Linear Regression**
6. **K-Fold Cross-Validation**
   - K values: 5, 6, ..., 15
   - Shuffling enabled with a fixed random seed
   - MSE recorded for each fold and summarized by mean and standard deviation
7. **Coefficient analysis**
   - Coefficient distributions and magnitudes
   - Largest coefficients and descriptive statistics
8. **Coefficient thresholding**
   - Apply the notebook's 30%-based rule to fitted coefficients
9. **Fold-wise comparison**
   - Fit on each training fold, then modify coefficients and evaluate on its validation fold
   - Avoids using validation-fold data to fit the regression coefficients
10. **Final comparison, visualizations, and limitations**

## Results from the Executed Notebook

The notebook's best mean Cross-Validation MSE for each task is summarized below. “Modified” refers to the thresholded model under the rule implemented in the notebook.

| Task | Best K (Original) | Original Best MSE | Best K (Modified) | Modified Best MSE | MSE Change |
|---|---:|---:|---:|---:|---:|
| Abalone — Rings | 9 | 4.884939 | 8 | 10.398047 | +112.86% |
| Parkinsons — motor_UPDRS | 6 | 56.113954 | 5 | 66.081986 | +17.76% |
| Parkinsons — total_UPDRS | 6 | 94.812823 | 6 | 114.497449 | +20.76% |

**Result:** The original Linear Regression model achieved lower best Cross-Validation MSE in all three prediction tasks. The coefficient-thresholded model increased error in every task.

The thresholding summary in the executed notebook reports that **100% of coefficients were modified and 0% retained** for all three tasks. This explains the substantial loss in predictive performance and is a key finding to discuss critically.

## Baseline Training Results

The notebook also reports training-set baseline metrics (these are training results, not cross-validation estimates):

| Task | Training MSE | Training RMSE | Training R² |
|---|---:|---:|---:|
| Abalone — Rings | 4.8027 | 2.1915 | 0.5379 |
| Parkinsons — motor_UPDRS | 55.7120 | 7.4640 | 0.1568 |
| Parkinsons — total_UPDRS | 94.2668 | 9.7091 | 0.1765 |

Use the Cross-Validation results for model comparison and generalization-oriented discussion; training metrics are included as descriptive baseline diagnostics.

## Repository Contents

```text
.
├── ML_HW_4.ipynb       # Full analysis, modeling, evaluation, plots, and conclusions
└── README.md            # Project overview, methodology, results, and instructions
```

## Requirements

The notebook uses common Python data-science packages, including:

- Python 3
- `ucimlrepo`
- `numpy`
- `pandas`
- `matplotlib`
- `seaborn`
- `scikit-learn`

Install dependencies with:

```bash
pip install ucimlrepo numpy pandas matplotlib seaborn scikit-learn
```

## How to Run

1. Clone or download the repository.
2. Install the required packages.
3. Open `ML_HW_4.ipynb` in Jupyter Notebook or JupyterLab.
4. Run the notebook cells from top to bottom.
5. The notebook retrieves the datasets using `ucimlrepo`; an internet connection may be required for the initial download.

## Interpretation and Limitations

- The assignment's 30% coefficient condition is ambiguous; this notebook uses the explicit rule described above. The interpretation should be checked against the instructor's intended definition if clarification is available.
- The implemented rule compares each coefficient magnitude to 30% of the smallest magnitude. Since this threshold is below the minimum nonzero coefficient magnitude, it can eliminate nearly all or all coefficients. It is not equivalent to removing only small coefficients.
- Coefficient magnitude is not automatically a reliable feature-importance measure, especially when predictors are correlated.
- Random record-level K-Fold on Parkinsons may place measurements from the same participant in both training and validation folds. Therefore, it does not directly estimate performance on entirely unseen participants; group-based validation would be a useful additional experiment.
- The best K values are selected from the tested range and split configuration; they should not be treated as universally optimal.

## Conclusion

This project demonstrates a full regression workflow from dataset inspection and preprocessing to cross-validation, coefficient analysis, and model comparison. Its main empirical finding is that the adopted coefficient-thresholding rule worsened validation performance across all evaluated tasks, showing that reducing coefficients indiscriminately can remove important predictive information.

## Author

Student project — Machine Learning course assignment.
