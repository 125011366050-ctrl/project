from flask import Flask, request, jsonify
import numpy as np
import torch
import joblib
import os
from pytorch_tabnet.tab_model import TabNetRegressor

app = Flask(__name__)

# =========================
# PATH
# =========================
DATA_PATH = r"C:\Users\JAGATHEESWARI\OneDrive\Desktop\cgmacros_cleaned"

# =========================
# LOAD SCALER + FEATURES
# =========================
glucose_scaler = joblib.load(os.path.join(DATA_PATH, "glucose_scaler.pkl"))
feature_names = joblib.load(os.path.join(DATA_PATH, "feature_names.pkl"))

INPUT_SIZE = len(feature_names)
HIDDEN_SIZE = 128
N_HORIZONS = 3

# =========================
# LSTM MODEL (EXACT MATCH YOUR TRAINING)
# =========================
import torch.nn as nn

class LSTMWithPredictionHead(nn.Module):
    def __init__(self, input_size, hidden_size=128, n_horizons=3, dropout=0.2):
        super().__init__()

        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=2,
            batch_first=True
        )

        self.prediction_head = nn.Sequential(
            nn.Linear(hidden_size, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(dropout),

            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(dropout),

            nn.Linear(64, n_horizons)
        )

    def forward(self, x):
        _, (h_n, _) = self.lstm(x)
        return self.prediction_head(h_n[-1])

    def get_embedding(self, x):
        _, (h_n, _) = self.lstm(x)
        return h_n[-1]

# =========================
# LOAD LSTM MODEL
# =========================
lstm_model = LSTMWithPredictionHead(
    input_size=INPUT_SIZE,
    hidden_size=HIDDEN_SIZE,
    n_horizons=N_HORIZONS
)

state_dict = torch.load(
    os.path.join(DATA_PATH, "lstm_encoder_trained.pth"),
    map_location="cpu"
)

lstm_model.load_state_dict(state_dict)
lstm_model.eval()

# =========================
# LOAD TABNET
# =========================
tabnet_model = TabNetRegressor()
tabnet_model.load_model(
    os.path.join(DATA_PATH, "tabnet_on_learned_embeddings.zip")
)

# =========================
# INVERSE SCALING
# =========================
def inverse_scale(arr):
    shape = arr.shape
    flat = arr.reshape(-1, 1)
    inv = glucose_scaler.inverse_transform(flat)
    return np.clip(inv.reshape(shape), 40, 400)

# =========================
# PREDICT API
# =========================
@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.json

        features = np.array(data['features'], dtype=np.float32)

        # reshape → (1, time_steps, features)
        features = features.reshape(1, -1, INPUT_SIZE)
        features = torch.tensor(features)

        # =========================
        # STEP 1: LSTM embedding
        # =========================
        with torch.no_grad():
            embedding = lstm_model.get_embedding(features).numpy()

        # =========================
        # STEP 2: TABNET prediction
        # =========================
        pred = tabnet_model.predict(embedding.astype(np.float32))

        # =========================
        # STEP 3: inverse transform
        # =========================
        pred_mgdl = inverse_scale(pred)

        return jsonify({
            "prediction_mgdl": float(pred_mgdl[0][0]),
            "horizon_30": float(pred_mgdl[0][0]),
            "horizon_60": float(pred_mgdl[0][1]),
            "horizon_120": float(pred_mgdl[0][2]),
            "recommendation": [
                "Eat low GI foods like oats",
                "Include vegetables",
                "Avoid sugary drinks"
            ]
        })

    except Exception as e:
        return jsonify({
            "error": str(e)
        })

# =========================
if __name__ == '__main__':
    app.run(debug=True, host="0.0.0.0", port=5000)
    