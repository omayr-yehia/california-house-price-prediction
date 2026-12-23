# California House Price Prediction

Predicting median house values in California districts with Linear Regression, Random Forest and XGBoost.

## Overview

This is a supervised regression project that estimates the median house value of a district from features such as income, house age, location and occupancy. It compares a simple linear model with two tree-based ensembles.

## Dataset

[California Housing](https://scikit-learn.org/stable/datasets/real_world.html#california-housing-dataset), loaded with `sklearn.datasets.fetch_california_housing`. It is based on the 1990 U.S. census.

- **Size:** 20,640 districts, 8 original features, no missing values
- **Target:** `MedHouseVal`, the median house value in units of $100,000

## Workflow

1. **Data exploration:** previewed the data, checked data types and reviewed summary statistics.
2. **Feature engineering:** added `MedInc_sq` (median income squared) and left out `AveBedrms`.
3. **Data splitting:** 70% training and 30% testing (`random_state=42`).
4. **Scaling:** standardized features with `StandardScaler`, fitted on the training data only.
5. **Modeling:** trained Linear Regression, Random Forest (120 trees) and XGBoost (default settings).
6. **Evaluation:** compared RMSE and R² on the test set.

## Results

| Model | RMSE | Approx. RMSE in dollars | R² |
|---|---|---|---|
| Linear Regression | 0.73 | $73,000 | 0.598 |
| Random Forest | 0.50 | $50,000 | 0.808 |
| **XGBoost** | **0.46** | **$46,000** | **0.837** |

XGBoost performed best. The Random Forest has no fixed random seed, so its scores may vary slightly between runs.

## Key Insights

- Median income is the strongest predictor in both tree-based models.
- Average occupancy is the next most important feature in both.
- Latitude and longitude have the largest coefficients in the linear model, so location matters too.
- The tree-based models score much higher than Linear Regression, which suggests the relationships are not purely linear.

## Conclusion

XGBoost gave the best results, explaining about 84% of the variation in median house values on the test set. The remaining error is likely due in part to limitations of the data:

- It comes from the 1990 census, so it does not reflect current prices.
- House values are capped at about $500,000, which hides differences among expensive districts.
- Each row is a district summary rather than an individual house.
- Details such as house condition and school quality are not included.

Model choice and tuning also affect performance, as the gap between Linear Regression and XGBoost shows.

## Tech Stack

Python, NumPy, pandas, scikit-learn, XGBoost, Jupyter Notebook

## Getting Started

```bash
git clone https://github.com/omayrgk-cyber/california-house-price-prediction.git
cd california-house-price-prediction
pip install -r requirements.txt
jupyter notebook model.ipynb
```

The dataset downloads automatically the first time you run the notebook, so an internet connection is needed.

## Project Structure

```
├── model.ipynb
├── requirements.txt
└── README.md
```

## Future Improvements

- Use cross-validation for a more reliable comparison.
- Tune the Random Forest and XGBoost hyperparameters.
- Add visualizations of the data and prediction errors.
- Collect newer and more detailed housing data.

## Author

**Omayr Yehia Ahmad** · [GitHub](https://github.com/omayrgk-cyber)
