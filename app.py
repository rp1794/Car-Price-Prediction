from flask import Flask, render_template, request
import pandas as pd
import pickle
import numpy as np

app = Flask(__name__)
car = pd.read_csv("cleaned_car.csv")

modal = pickle.load(open("LinearRegressionModel.pkl", "+rb"))

car_model_dict = {}


@app.route("/")
def index():
    companies = sorted(car["company"].unique())
    for company in companies:
        models = sorted(car[car["company"] == company]["name"].unique())

        car_model_dict[company] = models

    year = sorted(car["year"].unique(), reverse=True)
    fuel_type = sorted(car["fuel_type"].unique())

    companies.insert(0,'select company')
    return render_template(
        "index.html",
        companies=companies,
        car_models=car_model_dict,
        years=year,
        fuel_types=fuel_type,
    )


@app.route("/predict", methods=["POST"])
def predict():
    company = request.form.get("company")

    model_name = request.form.get("model")

    year = int(request.form.get("year", 0))

    fuel_type = request.form.get("fuel")

    km_driven = int(request.form.get("km", 0))

    input_df = pd.DataFrame(
        [[model_name, company, year, km_driven, fuel_type]],
        columns=["name", "company", "year", "kms_driven", "fuel_type"],
    )

    prediction = modal.predict(input_df)

    print(prediction)

    return str(np.round(prediction[0],2))


if __name__ == "__main__":
    app.run(debug=True)
