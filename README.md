# House Price Prediction

A regression project predicting house sale prices using the classic Kaggle "House Prices" train/test dataset.

## What it does
- Loads `train.csv`, `test.csv`, and `sample_submission.csv`
- Selects a small set of features (`GrLivArea`, `BedroomAbvGr`, `FullBath`) to predict `SalePrice`
- Trains a `LinearRegression` model
- Evaluates predictions against the sample submission with MAE, MSE, and R²

## Tech Stack
- Python
- pandas, numpy
- scikit-learn (`LinearRegression`)
- matplotlib

## Project Structure
```
house_pricing/
├── model.py                 # Training + evaluation script
├── train.csv
├── test.csv
└── sample_submission.csv
```

## Getting Started
```bash
git clone https://github.com/maria-kangsi19/house_pricing.git
cd house_pricing
pip install pandas numpy scikit-learn matplotlib
python model.py
```

## Notes
This is an intentionally simple baseline (3 features, plain linear regression) — a good next step would be adding more features and trying gradient boosting models for higher accuracy.
