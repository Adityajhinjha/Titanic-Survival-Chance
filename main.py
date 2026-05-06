from flask import Flask, render_template, request
import pandas as pd
import joblib

# Load trained model
model = joblib.load("model.pkl")

app = Flask(__name__)


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():

    try:
        # =========================
        # Get Form Data
        # =========================

        pclass = int(request.form["Pclass"])
        sex = request.form["Sex"]
        age = float(request.form["Age"])
        sibsp = int(request.form["SibSp"])
        parch = int(request.form["Parch"])
        fare = float(request.form["Fare"])
        embarked = request.form["Embarked"]

        # =========================
        # Validation
        # =========================

        if pclass not in [1, 2, 3]:
            return render_template(
                "index.html",
                prediction="Invalid Passenger Class"
            )

        if sex not in ["male", "female"]:
            return render_template(
                "index.html",
                prediction="Invalid Gender"
            )

        if age < 0 or age > 80:
            return render_template(
                "index.html",
                prediction="Age must be between 0 and 80"
            )

        if sibsp < 0 or sibsp > 8:
            return render_template(
                "index.html",
                prediction="SibSp must be between 0 and 8"
            )

        if parch < 0 or parch > 6:
            return render_template(
                "index.html",
                prediction="Parch must be between 0 and 6"
            )

        if fare < 0 or fare > 600:
            return render_template(
                "index.html",
                prediction="Fare must be between 0 and 600"
            )

        if embarked not in ["S", "C", "Q"]:
            return render_template(
                "index.html",
                prediction="Invalid Embarked Value"
            )

        # =========================
        # Create DataFrame
        # =========================

        input_data = pd.DataFrame([{
            "Pclass": pclass,
            "Sex": sex,
            "Age": age,
            "SibSp": sibsp,
            "Parch": parch,
            "Fare": fare,
            "Embarked": embarked
        }])

        # =========================
        # Prediction
        # =========================

        prediction = model.predict(input_data)[0]

        probability = model.predict_proba(input_data)[0][1]

        # =========================
        # Result Message
        # =========================

        if prediction == 1:
            result = f"Passenger Would Survive ✅ ({probability:.2%} chance)"
        else:
            result = f"Passenger Would Not Survive ❌ ({probability:.2%} chance)"

        return render_template(
            "index.html",
            prediction=result
        )

    except Exception as e:

        return render_template(
            "index.html",
            prediction=f"Error: {str(e)}"
        )


if __name__ == "__main__":
    app.run(debug=True)