import pandas as pd
import pickle
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor

# Load dataset
data = pd.read_csv("air_quality.csv")

# Select input and output
X = data.drop("CO(GT)", axis=1)
y = data["CO(GT)"]

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
model = RandomForestRegressor(random_state=42)
model.fit(X_train, y_train)

# Save model
with open("air_quality_model.pkl", "wb") as file:
    pickle.dump(model, file)

print("Model trained and saved successfully!")