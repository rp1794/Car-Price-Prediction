# Car Price Prediction using Machine Learning

A Machine Learning web application that predicts the selling price of a used car based on various features such as company, model, manufacturing year, fuel type, and kilometers driven.

The project demonstrates an end-to-end machine learning workflow including data preprocessing, model training, evaluation, and deployment using Flask.

---

# Features

- Predicts used car prices instantly
- User-friendly web interface built with Flask
- Data preprocessing and cleaning
- Linear Regression model for prediction
- Responsive UI
- Easy to run locally

---

# Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Flask
- HTML
- CSS

---

# Project Structure

Car-Price-Prediction/

- app.py
- model_training.py
- LinearRegressionModel.pkl
- cleaned_car.csv
- quikr_car.csv
- requirements.txt
- README.md

─ static/
   ─ css/
     ─ style.css

─ templates/
      ─ index.html



---

#  Dataset

The project uses a dataset containing used car information such as:

- Company
- Model
- Year
- Fuel Type
- Kilometers Driven
- Price

The dataset is cleaned before training the model.

---

#  Machine Learning Workflow

1. Load Dataset
2. Data Cleaning
3. Feature Engineering
4. Data Preprocessing
5. Train-Test Split
6. Model Training using Linear Regression
7. Model Evaluation
8. Save Model using Pickle
9. Deploy with Flask

---

#  Model

Algorithm Used:

- Linear Regression

Evaluation Metrics:

- R² Score
- Mean Absolute Error (MAE)
- Mean Squared Error (MSE)

---

# 🚀 How to Run

## Step 1: Clone Repository


git clone https://github.com/rp1794/Car-Price-Prediction.git


---

## Step 2: Go to Project Folder

cd Car-Price-Prediction


---

## Step 3: Install Dependencies


pip install -r requirements.txt


---

## Step 4: Run the Flask Application


python app.py


---

## Step 5: Open in Browser

http://127.0.0.1:5000/


---

# Future Improvements

- Support multiple ML algorithms
- Hyperparameter tuning
- Add input validation
- Improve UI design


---

# Author

Riya
M.Sc. Artificial Intelligence & Machine Learning