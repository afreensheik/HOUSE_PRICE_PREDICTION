# House Price Prediction Using Regression Algorithms

A beginner-friendly Machine Learning project that predicts median house values using regression algorithms and presents the results in a Streamlit web application.

## Important dataset note

This project uses the **California Housing dataset** provided by scikit-learn. The target is median house value expressed in units of **$100,000**. This dataset represents California census block groups; it does **not** represent Indian cities or current Indian property prices. Predictions are educational estimates, not financial advice or live valuations.

## Features

- Predict a house-value estimate from eight input features.
- Compare Linear Regression, Ridge Regression, Decision Tree and Random Forest.
- Evaluate models using R², MAE and RMSE.
- View a model-comparison chart.
- Explore dataset information in the About tab.

## Project structure

```text
house_price_prediction/
├── app.py
├── train_model.py
├── requirements.txt
├── README.md
├── .gitignore
├── data/
│   └── california_housing.csv       # created after training
└── models/
    ├── linear_regression.joblib     # created after training
    ├── ridge_regression.joblib      # created after training
    ├── decision_tree.joblib         # created after training
    ├── random_forest.joblib         # created after training
    ├── model_metrics.csv             # created after training
    ├── feature_names.json            # created after training
    └── best_model.json               # created after training
```

## Requirements

- Python 3.9 or later
- Internet connection for the first dataset download

## Run locally (Windows)

1. Download or clone this repository.
2. Open Command Prompt in the project folder.
3. Create and activate a virtual environment (recommended):

   ```bash
   py -m venv .venv
   .venv\Scripts\activate
   ```

4. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

5. Train and save the models:

   ```bash
   python train_model.py
   ```

6. Start the web app:

   ```bash
   streamlit run app.py
   ```

7. Open the local URL shown in the terminal (usually http://localhost:8501).

The dataset is downloaded and cached by scikit-learn on first training. Keep the generated `models/` files in the repository so the app can load them without retraining. The app also loads the dataset to show dataset details, so the first app launch may need internet access.

## Algorithms

- **Linear Regression:** fits a linear relationship between input features and target.
- **Ridge Regression:** linear regression with L2 regularization.
- **Decision Tree Regression:** learns decision rules by splitting feature values.
- **Random Forest Regression:** combines predictions from multiple decision trees.

## Evaluation metrics

- **R²:** goodness-of-fit measure; closer to 1 is generally better.
- **MAE:** average absolute prediction error; lower is better.
- **RMSE:** square root of average squared error; lower is better.

Errors are measured in the dataset target units ($100,000), not dollars.

## GitHub submission checklist

- [ ] Run `python train_model.py` successfully.
- [ ] Confirm all model files and `data/california_housing.csv` were created.
- [ ] Run `streamlit run app.py` and test a prediction.
- [ ] Check the README and dataset limitation note.
- [ ] Upload the complete project to a public GitHub repository (unless the company specifies private).
- [ ] Share the repository URL with the company.

## Responsible use

This is an academic demonstration. It should not be used to determine actual property prices, make purchases, or provide financial advice.
