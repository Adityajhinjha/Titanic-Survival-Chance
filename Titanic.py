import numpy as np 
import pandas as pd
from sklearn.model_selection import StratifiedShuffleSplit

from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

df = pd.read_csv("Titanic-Dataset.csv")

# Seprating Features and labels

X = df.drop("Survived", axis=1)
y = df["Survived"]

# Stratified Shuffle Split

split = StratifiedShuffleSplit(
    n_splits= 1,
    test_size=0.2,
    train_size=0.8,
    random_state=42
)

for train_index, test_index in split.split(X,y):
    X_train = X.loc[train_index]
    X_test = X.loc[test_index]

    y_train = y.loc[train_index]
    y_test = y.loc[test_index]

# Dropping Useless Columns

drop_cols = ["PassengerId", "Name", "Ticket", "Cabin"]

X_train = X_train.drop(drop_cols, axis=1)
X_test = X_test.drop(drop_cols, axis=1)

#Numerical and Categorical Columns

num_cols = ["Age", "Fare", "SibSp", "Parch"]
cat_cols = ["Sex", "Embarked", "Pclass"]

# Numerical Pipeline

num_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

#  CATEGORICAL PIPELINE

cat_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

#  Combine Both Pipelines
preprocessor = ColumnTransformer([
    ("num", num_pipeline, num_cols),
    ("cat", cat_pipeline, cat_cols)
])

#  Complete ML Pipeline

model_pipeline = Pipeline([
    ("preprocessing", preprocessor),
    ("model", RandomForestClassifier(random_state=42))
])

#  TRAIN MODEL

model_pipeline.fit(X_train, y_train)

#  MAKE PREDICTIONS

y_pred = model_pipeline.predict(X_test)

#  EVALUATE MODEL

accuracy = accuracy_score(y_test, y_pred)

print("Accuracy :", accuracy)

print("\nClassification Report:\n")
print(classification_report(y_test, y_pred))

# Save Model
import joblib

joblib.dump(model_pipeline, "model.pkl")