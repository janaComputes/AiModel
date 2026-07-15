import joblib
import numpy as np
from fastapi import FastAPI
from pydantic import BaseModel

# 1. Initialize the FastAPI application
app = FastAPI(title="Digital Wallet Fraud Detection API")

# 2. Load our trained "brain" and scaling files
model = joblib.load("fraud_model.pkl")
scaler = joblib.load("scaler.pkl")

# 3. Define what incoming transaction data should look like.
# These match the feature columns expected by our model.
class TransactionRequest(BaseModel):
    amount: float
    # We will accept the 28 numerical features (V1 to V28) 
    # that the Kaggle dataset used
    v_features: list[float] 

@app.get("/")
def home():
    return {"status": "running", "message": "Fraud Detection Model API is active!"}

@app.post("/predict")
def predict_fraud(data: TransactionRequest):
    # Ensure we got exactly 28 V-features
    if len(data.v_features) != 28:
        return {"error": "Expected exactly 28 V_features from the client."}
    
    # Scale the incoming transaction amount just like we did in training
    scaled_amount = scaler.transform([[data.amount]])[0][0]
    
    # Combine the features into a single input array for the model
    # Format: [scaled_amount, V1, V2, ... V28]
    input_data = [scaled_amount] + data.v_features
    
    # Convert to a 2D array for the prediction model
    features_array = np.array([input_data])
    
    # Get prediction (0 = Legit, 1 = Fraud) and its probability
    prediction = int(model.predict(features_array)[0])
    probability = float(model.predict_proba(features_array)[0][1])
    
    # Determine recommended action based on risk threshold
    if probability > 0.8:
        action = "BLOCK"
    elif probability > 0.4:
        action = "CHALLENGE_MFA"
    else:
        action = "APPROVE"
        
    return {
        "is_fraud": prediction,
        "fraud_probability": round(probability, 4),
        "recommended_action": action
    }