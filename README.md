# Bengaluru House Price Prediction

A beginner machine learning project that predicts house prices in Bengaluru using linear regression.

## Dataset

`Bengaluru_House_Data.csv` has 13,320 property listings, including area type, location, size, total square feet, bathrooms, balconies and price (in lakh rupees).

Source: [Bengaluru House Price Data on Kaggle](https://www.kaggle.com/datasets/amitabhajoy/bengaluru-house-price-data)

## Approach

1. Removed duplicate rows and rows with missing or invalid key values.
2. Converted square-foot ranges (such as `2100 - 2850`) to their average.
3. Extracted BHK from the `size` column.
4. Grouped locations with 10 or fewer listings into `other`.
5. Removed unrealistic homes and price-per-square-foot outliers, leaving 9,867 rows.
6. One-hot encoded location and area type, and filled missing numbers with the median.
7. Trained a linear regression model using a scikit-learn pipeline.

## Results (5-fold cross-validation)

| Metric | Score |
|---|---|
| R² | 0.81 |
| Mean absolute error | ₹19.7 lakh |

## Limitations

- Outlier filtering used price, including for rows later used for testing, so performance on new unfiltered listings is likely to be lower.
- Predictions reflect this dataset, not current market prices.

## How to run

1. Install the libraries: `pip install numpy pandas matplotlib seaborn scikit-learn notebook`
2. Keep the CSV in the same folder as the notebook.
3. Open the notebook and run all cells.

## Tools

Python, pandas, NumPy, Matplotlib, Seaborn, scikit-learn

## Future work

- Compare Ridge, Lasso and random forest models.
- Build a Streamlit web app for predictions.
