import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
import pickle

# Load dataset (replace with your CSV)
data = pd.read_csv("Crop_data.csv")

# Example columns: Crop, Soil, Rainfall, Temperature, Humidity, Fertilizer, Pesticide, Yield
X = data.drop("Yield", axis=1)
y = data["Yield"]

# Encode categorical features
X = pd.get_dummies(X)

# Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train model
model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Save model
pickle.dump(model, open("model/crop_model.pkl", "wb"))

print("Model trained and saved successfully!")
