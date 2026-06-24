"""
Generate sample trained models for the crop recommendation system.
This creates crop_model.pkl and label_encoder.pkl for testing.
Run this script once to generate the models.
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
import joblib
from pathlib import Path

# Create models directory if it doesn't exist
models_dir = Path(__file__).parent / "models"
models_dir.mkdir(exist_ok=True)

# Generate synthetic training data
print("Generating synthetic training data...")

np.random.seed(42)

# Crop types
crops = [
    "Rice", "Maize", "Chickpea", "Kidneybeans", "Pigeonpeas",
    "Mothbeans", "Mungbean", "Blackgram", "Lentil", "Pomegranate",
    "Banana", "Mango", "Grapes", "Watermelon", "Muskmelon",
    "Apple", "Orange", "Papaya", "Coconut", "Cotton"
]

# Generate 1000 sample records
n_samples = 1000
data = {
    'N': np.random.uniform(0, 150, n_samples),
    'P': np.random.uniform(0, 150, n_samples),
    'K': np.random.uniform(0, 300, n_samples),
    'temperature': np.random.uniform(-10, 50, n_samples),
    'humidity': np.random.uniform(0, 100, n_samples),
    'ph': np.random.uniform(0, 14, n_samples),
    'rainfall': np.random.uniform(0, 300, n_samples),
    'crop': np.random.choice(crops, n_samples)
}

X = np.array([
    data['N'], data['P'], data['K'], data['temperature'],
    data['humidity'], data['ph'], data['rainfall']
]).T

y = np.array(data['crop'])

# Encode crop labels
print("Encoding crop labels...")
label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(y)

# Train a Random Forest model
print("Training Random Forest model...")
model = RandomForestClassifier(
    n_estimators=100,
    max_depth=15,
    random_state=42,
    n_jobs=-1
)
model.fit(X, y_encoded)

# Save model artifacts
print(f"Saving model to {models_dir / 'crop_model.pkl'}...")
joblib.dump(model, models_dir / "crop_model.pkl")

print(f"Saving label encoder to {models_dir / 'label_encoder.pkl'}...")
joblib.dump(label_encoder, models_dir / "label_encoder.pkl")

print("\nModels generated successfully!")
print(f"Model accuracy on training data: {model.score(X, y_encoded):.2%}")
print(f"Crops supported: {len(label_encoder.classes_)}")
print(f"Crops: {', '.join(label_encoder.classes_)}")
print(f"\nFiles created:")
print(f"   - {models_dir / 'crop_model.pkl'}")
print(f"   - {models_dir / 'label_encoder.pkl'}")
print(f"\nYou can now run: streamlit run app.py")
