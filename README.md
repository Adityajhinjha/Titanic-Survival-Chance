# Titanic Survival Chance

A Machine Learning web application that predicts whether a Titanic passenger would survive or not.

## Features

- Predict survival chance using passenger details
- Flask web application
- Machine Learning pipeline using Scikit-learn
- Random Forest Classifier
- Data preprocessing pipeline included

---

## Tech Stack

- Python
- Flask
- Scikit-learn
- Pandas
- NumPy
- HTML/CSS

---

## Machine Learning Pipeline

The project uses:

- StratifiedShuffleSplit
- ColumnTransformer
- Pipelines
- SimpleImputer
- StandardScaler
- OneHotEncoder
- RandomForestClassifier

---

## Dataset

Titanic Dataset from Kaggle

---

## Project Structure

```bash
Titanic Survival Chance/
│
├── static/
├── templates/
├── main.py
├── Titanic.py
├── model.pkl
├── Titanic-Dataset.csv
├── requirements.txt
└── README.md
```

---

## Installation

### Clone Repository

```bash
git clone https://github.com/Adityajhinjha/Titanic-Survival-Chance.git
```

### Move into Project Folder

```bash
cd Titanic-Survival-Chance
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

### Run Application

```bash
python main.py
```

## Future Improvements

- Deploy on Render/Heroku
- Add better UI
- Add probability graphs
- Convert into Streamlit version

---

## Author

Aditya Jhinjha
