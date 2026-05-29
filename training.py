import pandas as pd
import joblib

from sklearn.model_selection import (
    train_test_split,
    GridSearchCV
)

from sklearn.preprocessing import LabelEncoder

from sklearn.tree import DecisionTreeRegressor

from sklearn.ensemble import AdaBoostRegressor

from sklearn.metrics import (
    r2_score,
    mean_absolute_error,
    mean_squared_error
)

# ==========================
# LOAD DATA
# ==========================

df = pd.read_csv(
    "data/car_data.csv"
)

print("Dataset Shape:", df.shape)

# ==========================
# REMOVE DUPLICATES
# ==========================

df.drop_duplicates(
    inplace=True
)

# ==========================
# FEATURE ENGINEERING
# ==========================

current_year = 2025

df["Car_Age"] = (
    current_year - df["year"]
)

# Drop unnecessary columns

df.drop(
    ["year", "name"],
    axis=1,
    inplace=True
)

# ==========================
# LABEL ENCODING
# ==========================

categorical_cols = [
    "fuel",
    "seller_type",
    "transmission",
    "owner"
]

encoders = {}

for col in categorical_cols:

    encoder = LabelEncoder()

    df[col] = encoder.fit_transform(
        df[col].astype(str)
    )

    encoders[col] = encoder

# ==========================
# SAVE CLEANED DATA
# ==========================

df.to_csv(
    "data/cleaned_car_data.csv",
    index=False
)

# ==========================
# FEATURES & TARGET
# ==========================

X = df.drop(
    "selling_price",
    axis=1
)

y = df["selling_price"]

# ==========================
# TRAIN TEST SPLIT
# ==========================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

# ==========================
# BASE ESTIMATOR
# ==========================

base_model = DecisionTreeRegressor(
    max_depth=4
)

# ==========================
# HYPERPARAMETER TUNING
# ==========================

param_grid = {

    "n_estimators": [
        50,
        100,
        200
    ],

    "learning_rate": [
        0.01,
        0.1,
        1
    ],

    "loss": [
        "linear",
        "square"
    ]
}

grid_search = GridSearchCV(

    estimator=AdaBoostRegressor(
        estimator=base_model,
        random_state=42
    ),

    param_grid=param_grid,

    cv=5,

    scoring="r2",

    n_jobs=-1
)

grid_search.fit(
    X_train,
    y_train
)

model = grid_search.best_estimator_

print("\nBest Parameters:")
print(
    grid_search.best_params_
)

# ==========================
# PREDICTIONS
# ==========================

predictions = model.predict(
    X_test
)

# ==========================
# EVALUATION
# ==========================

print(
    "\nR2 Score:",
    r2_score(
        y_test,
        predictions
    )
)

print(
    "\nMAE:",
    mean_absolute_error(
        y_test,
        predictions
    )
)

print(
    "\nRMSE:",
    mean_squared_error(
        y_test,
        predictions
    ) ** 0.5
)

# ==========================
# SAVE FILES
# ==========================

joblib.dump(
    model,
    "models/adaboost_model.pkl"
)

joblib.dump(
    encoders,
    "models/label_encoders.pkl"
)

print("\nFiles Saved Successfully")