from flask import Flask, render_template, request
import pickle
import pandas as pd

app = Flask(__name__)
model = pickle.load(open("model/crop_model.pkl", "rb"))

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["GET", "POST"])
def predict():
    if request.method == "POST":
        crop = request.form["crop"]
        state = request.form["state"]
        season = request.form["season"]
        year = int(request.form["year"])
        soil = request.form["soil"]
        rainfall = float(request.form["rainfall"])
        temperature = float(request.form["temperature"])
        humidity = float(request.form["humidity"])
        fertilizer = float(request.form["fertilizer"])
        pesticide = float(request.form["pesticide"])

        # Build input dataframe
        input_df = pd.DataFrame([[crop, state, season, year, soil, rainfall, temperature, humidity, fertilizer, pesticide]],
                                columns=["Crop","State","Season","Year","Soil","Rainfall","Temperature","Humidity","Fertilizer","Pesticide"])
        input_encoded = pd.get_dummies(input_df)

        # Align with training features
        trained_cols = model.feature_names_in_
        for col in trained_cols:
            if col not in input_encoded.columns:
                input_encoded[col] = 0
        input_encoded = input_encoded[trained_cols]

        prediction = model.predict(input_encoded)[0]

        return render_template("predict.html", result=f"Predicted yield: {prediction:.2f} kg/ha")

    return render_template("predict.html")

@app.route("/about")
def about():
    return render_template("about.html")

if __name__ == "__main__":
    app.run(debug=True)
