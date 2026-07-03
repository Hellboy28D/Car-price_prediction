# 🚗 Car Price Prediction using Machine Learning

A Machine Learning project that predicts the selling price of used cars based on multiple vehicle features such as manufacturing year, kilometers driven, fuel type, transmission type, ownership details, and seller information.

This project demonstrates a complete machine learning workflow from raw data preprocessing to model training, evaluation, and prediction visualization.

---

## 📌 Project Overview

The used car market contains many factors that influence vehicle pricing. Determining a fair price manually can be difficult because the price depends on multiple variables.

This project uses Machine Learning algorithms to analyze historical car data and predict estimated selling prices.

The project includes:

- Data preprocessing
- Missing value analysis
- Categorical feature encoding
- Train/Test data splitting
- Linear Regression
- Lasso Regression
- Model evaluation using R² score
- Data visualization with Matplotlib

---

## 🛠 Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Scikit-Learn

---

## 📂 Project Structure

```text
Car-price_prediction/
│
├── src/
│   ├── preprocess.py
│   ├── train.py
│   ├── predict.py
│   └── utils.py
│
├── car_dataset.csv
├── README.md
├── .gitignore
└── requirements.txt

⚙️ Workflow

1. Data Collection

The dataset contains:

* Car Name
* Manufacturing Year
* Selling Price
* Kilometers Driven
* Fuel Type
* Seller Type
* Transmission
* Ownership Details

⸻

2. Data Preprocessing

Data preprocessing steps performed:

* Dataset inspection
* Null value detection
* Handling categorical variables
* One-hot encoding
* Feature selection📊 Model Evaluation

Performance evaluated using:

* R² Score

Results:

Linear Regression

Training R² Score:
0.458
Testing R² Score:
0.534

Lasso Regression

Training R² Score:
0.458
Testing R² Score:
0.534

📈 Visualization

Actual Price vs Predicted Price graph:

Features:

* Scatter plot comparison
* Ideal prediction line
* Model performance visualization

Future Improvements

Potential improvements:

* Random Forest Regression
* XGBoost
* Hyperparameter tuning
* Feature engineering
* Web application deployment
* Streamlit interface

⸻

Learning Outcomes

Through this project I learned:

* Data preprocessing techniques
* Feature encoding
* Machine learning model implementation
* Model evaluation methods
* Data visualization
* Git and GitHub project management

Author

Divakr Dayas

GitHub:
https://github.com/Hellboy28D
