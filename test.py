import pandas as pd 
import joblib 
import logging



# =============== LOGGING =================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[
        logging.FileHandler("testing.log"),
        logging.StreamHandler()
    ]
)


# ================ PREDICT ==================

def predict():

    model = joblib.load("model.joblib")

    new_data = pd.DataFrame([{
        "Building Type":"Residential",
        "Day of Week": "Weekday",
        "Square Footage": 24563,
        "Number of Occupants": 15,
        "Appliances Used": 4,
        "Average Temperature": 28.52
    }]) #2865.57

    prediction = model.predict(new_data)[0]

    logging.info(f"=================== PREDICTION ==================")
    logging.info(f"Prediction: {prediction:.4f}")


if __name__ == "__main__":
    predict()