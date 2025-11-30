from flask import Flask, request, jsonify
import pandas as pd
import pickle
from custom_model import ThresholdedPipeline
import sys
import os
import numpy as np

sys.modules['__main__'].ThresholdedPipeline = ThresholdedPipeline

app = Flask(__name__)
data = pd.read_csv('Cleaned_data.csv')

# Load your trained model
model = pickle.load(open('RFModel.pkl', 'rb'))

@app.route('/')
def home():
    roads = sorted(data['road_type'].dropna().astype(str).unique().tolist())
    weathers = sorted(data['weather_condition'].dropna().astype(str).unique().tolist())
    lanes = sorted(data['num_lanes'].dropna().astype(int).unique().tolist())
    lightings = sorted(data['lighting'].dropna().astype(str).unique().tolist())

    return jsonify({
        "message": "API is running",
        "roads": roads,
        "weathers": weathers,
        "lanes": lanes,
        "lightings": lightings
    })

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data_input = request.json
        road_type = data_input.get('road_type')
        traffic_density = float(data_input.get('traffic_density'))
        avg_speed = float(data_input.get('avg_speed'))
        weather_condition = data_input.get('weather_condition')
        num_lanes = int(data_input.get('num_lanes'))
        road_surface = data_input.get('road_surface')
        lighting = data_input.get('lighting')

        features = pd.DataFrame([[road_type, traffic_density, avg_speed, weather_condition, num_lanes, road_surface, lighting]],
                                columns=['road_type', 'traffic_density', 'avg_speed', 'weather_condition', 'num_lanes', 'road_surface', 'lighting'])

        threshold = 0.3
        probability = model.predict_proba(features)[0][1]
        prediction_raw = 1 if probability > threshold else 0

        result = {
            "prediction_raw": prediction_raw,
            "probability": probability,
            "prediction_text": "✅ Clear. Okay, Road is safe" if prediction_raw == 0 
                               else "Alert. Road accident happens regularly."
        }

        return jsonify(result)

    except Exception as e:
        return jsonify({"error": str(e)}), 400
    
if __name__ == '__main__':
    app.run(host='0.0.0.0', port=int(os.environ.get('PORT', 5000)), debug=False)