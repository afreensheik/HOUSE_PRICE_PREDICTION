# 🏡 House Price Prediction Using Machine Learning

A machine learning web application that predicts median house values using multiple regression algorithms. Built with **Python, Scikit-learn, Pandas, Matplotlib, and Streamlit**.

## 📌 Project Overview

This project uses the California Housing dataset to predict median house values based on various housing and demographic features.

It provides an interactive dashboard where users can:
- Enter housing-related information.
- Predict median house values using different regression algorithms.
- Compare model performance.
- Explore evaluation metrics and visualizations.

## ✨ Features

- Interactive Streamlit dashboard.
- House value prediction using four regression algorithms.
- Model performance comparison.
- Data visualization and performance insights.
- Pre-trained machine learning models.
- Custom dashboard design with a house-themed background.

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Programming language |
| Streamlit | Web application |
| Scikit-learn | Machine learning |
| Pandas | Data processing |
| Matplotlib | Data visualization |
| Joblib | Model serialization |

## 🤖 Machine Learning Algorithms

The project implements four regression algorithms:

1. Linear Regression
2. Ridge Regression
3. Decision Tree Regression
4. Random Forest Regression

## 📊 Model Performance

| Algorithm | R² Score | MAE | RMSE |
|---|---:|---:|---:|
| Random Forest | 0.8048 | 0.3277 | 0.5057 |
| Decision Tree | 0.6713 | 0.4267 | 0.6563 |
| Ridge Regression | 0.5758 | 0.5332 | 0.7456 |
| Linear Regression | 0.5758 | 0.5332 | 0.7456 |

**Best Performing Model:** Random Forest Regression

The Random Forest model achieved the highest R² score among the four algorithms.

## 📂 Project Structure

```text
House_Price_Prediction/
│
├── app.py
├── train_model.py
├── requirements.txt
├── Run_Project.bat
├── README.md
├── .gitignore
├── house_bg.jpg
│
├── data/
│
└── models/
    ├── random_forest.joblib
    ├── decision_tree.joblib
    ├── linear_regression.joblib
    ├── ridge_regression.joblib
    ├── best_model.json
    ├── model_metrics.csv
    └── features_names.json
```

## ⚙️ Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/afreensheik/HOUSE_PRICE_PREDICTION.git
```

### 2. Navigate to the project folder

```bash
cd HOUSE_PRICE_PREDICTION
```

### 3. Create a virtual environment

```bash
python -m venv venv
```

### 4. Activate the virtual environment

**Windows:**

```bash
venv\Scripts\activate
```

### 5. Install dependencies

```bash
pip install -r requirements.txt
```

### 6. Run the application

```bash
streamlit run app.py
```

The application will open in your browser at:

`http://localhost:8501`

## 📈 Evaluation Metrics

The models are evaluated using:

- **R² Score:** Measures how much variation in the target variable is explained by the model.
- **MAE:** Measures the average absolute prediction error.
- **RMSE:** Measures prediction error while giving larger errors more weight.

## 📚 Dataset

This project uses the **California Housing dataset**, which contains housing and demographic information collected from California census block groups.

The dataset includes features such as:
- Median Income
- House Age
- Average Rooms
- Average Bedrooms
- Population
- Average Occupancy
- Latitude
- Longitude

**Note:** The predictions represent median house values from the California Housing benchmark dataset. They are not estimates of current property prices in India.

## 🎯 Project Objective

The objective is to understand and implement regression-based machine learning techniques, compare their performance, and develop an interactive application for house value prediction.

## 👩‍💻 Author

**Afreen Sheik**

GitHub: [@afreensheik](https://github.com/afreensheik)

---

⭐ If you find this project interesting, consider giving the repository a star!

## 📸 Application Screenshots

### 1. Dashboard
![Dashboard](./screenshots/dashboard.png)

### 2. House Price Prediction
![Prediction Result](./screenshots/prediction_result.png)

### 3. Model Comparison
![Model Comparison](./screenshots/model_comparison.png)
