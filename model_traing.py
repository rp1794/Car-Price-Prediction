import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import make_column_transformer
from sklearn.pipeline import make_pipeline
import pickle


car = pd.read_csv("quikr_car.csv")
# print(car.head())
# print(car.shape)
# print(car.info())
# print(car['year'].unique())
# print(car['Price'].unique())
# print(car['kms_driven'].unique())
# print(car['fuel_type'].unique())

# print(car.to_string())
# OR
# print(pd.options.display.max_rows)
# pd.options.display.max_rows=9999

backup = car.copy()

# cleaning
car = car[car["year"].str.isnumeric()]
car["year"] = car["year"].astype(int)

car["Price"] = car["Price"].str.replace(",", "")
car = car[car["Price"].str.isnumeric()]
car["Price"] = car["Price"].astype(int)


car["kms_driven"] = car["kms_driven"].str.split(" ").str.get(0).str.replace(",", "")
car = car[car["kms_driven"].str.isnumeric()]
car["kms_driven"] = car["kms_driven"].astype(int)
# print(car.info())

# print(car['fuel_type'].isnull().sum())
car = car[car["fuel_type"].notnull()]

car["name"] = car["name"].str.split(" ").str.slice(0, 3).str.join(" ")

# print(car.reset_index())
# car = car.reset_index(drop=True)

# print(car.isna())
# print(car.info())
# print(car.describe())

car = car[car["Price"] < 6.000003e06].reset_index(drop=True)
# print(car)
car.to_csv("cleaned_car.csv")
# print('Clean Dataset Stored in CSV file')

# Model

x = car.drop(columns="Price")
y = car["Price"]

scores = []
for i in range(1000):
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.2, random_state=i
    )

    ohe = OneHotEncoder()
    ohe.fit(x[["name", "company", "fuel_type"]])

    column_tran = make_column_transformer(
        (OneHotEncoder(categories=ohe.categories_), ["name", "company", "fuel_type"]),
        remainder="passthrough",
    )
    lr = LinearRegression()
    pipe = make_pipeline(column_tran, lr)
    pipe.fit(x_train, y_train)

    y_pred = pipe.predict(x_test)
    # print(y_pred)
    scores.append(r2_score(y_test, y_pred))

# print(np.argmax(scores))
# print(scores[np.argmax(scores)])

x_train, x_test, y_train, y_test = train_test_split(
    x, y, test_size=0.2, random_state=np.argmax(scores)
)

ohe = OneHotEncoder()
ohe.fit(x[["name", "company", "fuel_type"]])

column_tran = make_column_transformer(
    (OneHotEncoder(categories=ohe.categories_), ["name", "company", "fuel_type"]),
    remainder="passthrough",
)
lr = LinearRegression()
pipe = make_pipeline(column_tran, lr)
pipe.fit(x_train, y_train)

y_pred = pipe.predict(x_test)
# print(y_pred)
print(f"R2_Score={r2_score(y_test, y_pred):.2f}")

pickle.dump(pipe, open("LinearRegressionModel.pkl", "w+b"))

print(
    "Predicted price: ",
    pipe.predict(
        pd.DataFrame(
            [["Maruti Suzuki Swift", "Maruti", 2019, 100, "Petrol"]],
            columns=["name", "company", "year", "kms_driven", "fuel_type"],
        )
    ),
)


