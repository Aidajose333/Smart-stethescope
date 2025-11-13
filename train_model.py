import librosa
import numpy as np
import os
import pickle
from sklearn.ensemble import RandomForestClassifier

# === CONFIG ===
DATA_DIRS = {
    "normal": "normal",
    "abnormal": "abnormal"
}

def extract_features(file_path):
    try:
        y, sr = librosa.load(file_path, sr=None)
        features = [
            np.mean(librosa.feature.rms(y=y)),
            np.mean(librosa.feature.zero_crossing_rate(y)),
            np.mean(librosa.feature.spectral_centroid(y=y, sr=sr)),
            np.mean(librosa.feature.spectral_bandwidth(y=y, sr=sr)),
            np.mean(librosa.feature.spectral_rolloff(y=y, sr=sr))
        ]
        return features
    except Exception as e:
        print(f"Error reading {file_path}: {e}")
        return None

X, y = [], []

# Loop through both folders
for label, folder in DATA_DIRS.items():
    if os.path.exists(folder):
        for file_name in os.listdir(folder):
            if file_name.lower().endswith(".wav"):
                path = os.path.join(folder, file_name)
                feats = extract_features(path)
                if feats is not None:
                    X.append(feats)
                    y.append(0 if label == "normal" else 1)
                print(f"Processed {file_name} ({label})")
    else:
        print(f"Missing folder: {folder}")

if len(X) < 2:
    print("Not enough training data! Please add more wav files.")
else:
    model = RandomForestClassifier(n_estimators=200, random_state=42)
    model.fit(X, y)
    with open("heart_model.pkl", "wb") as f:
        pickle.dump(model, f)
    print("Model trained successfully and saved as heart_model.pkl")

