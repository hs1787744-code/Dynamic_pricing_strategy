import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from flask import Flask, request, jsonify, render_template
from flask_cors import CORS


data = pd.read_csv("C:/Users/HARSH/Desktop/New folder (2)/Dynamic/dynamic_pricing.csv")
print(data.head())


def data_preprocessing_pipeline(data):
    numeric_features = data.select_dtypes(include=['float', 'int']).columns
    categorical_features = data.select_dtypes(include=['object']).columns

    # Handle missing values in numeric features
    data[numeric_features] = data[numeric_features].fillna(data[numeric_features].mean())


    for feature in numeric_features:
        Q1 = data[feature].quantile(0.25)
        Q3 = data[feature].quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - (1.5 * IQR)
        upper_bound = Q3 + (1.5 * IQR)
        data[feature] = np.where((data[feature] < lower_bound) | (data[feature] > upper_bound),
                                 data[feature].mean(), data[feature])

    # Handle missing values in categorical features
    data[categorical_features] = data[categorical_features].fillna(data[categorical_features].mode().iloc[0])

    return data


data = data_preprocessing_pipeline(data)


data["Vehicle_Type"] = data["Vehicle_Type"].map({"Premium": 1, "Economy": 0})
high_demand_percentile = 75
low_demand_percentile = 25

data['demand_multiplier'] = np.where(data['Number_of_Riders'] > np.percentile(data['Number_of_Riders'], high_demand_percentile),
                                     data['Number_of_Riders'] / np.percentile(data['Number_of_Riders'], high_demand_percentile),
                                     data['Number_of_Riders'] / np.percentile(data['Number_of_Riders'], low_demand_percentile))


high_supply_percentile = 75
low_supply_percentile = 25

data['supply_multiplier'] = np.where(data['Number_of_Drivers'] > np.percentile(data['Number_of_Drivers'], low_supply_percentile),
                                     np.percentile(data['Number_of_Drivers'], high_supply_percentile) / data['Number_of_Drivers'],
                                     np.percentile(data['Number_of_Drivers'], low_supply_percentile) / data['Number_of_Drivers'])

# Define price adjustment factors for high and low demand/supply
demand_threshold_high = 1.2  # Higher demand threshold
demand_threshold_low = 0.8  # Lower demand threshold
supply_threshold_high = 0.8  # Higher supply threshold
supply_threshold_low = 1.2  # Lower supply threshold


data['adjusted_ride_cost'] = data['Historical_Cost_of_Ride'] * (
    np.maximum(data['demand_multiplier'], demand_threshold_low) *
    np.maximum(data['supply_multiplier'], supply_threshold_high)
)

print(data)
x = np.array(data[["Number_of_Riders", "Number_of_Drivers", "Vehicle_Type", "Expected_Ride_Duration"]])
y = np.array(data[["adjusted_ride_cost"]])


x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)


y_train = y_train.ravel()
y_test = y_test.ravel()


model = RandomForestRegressor(random_state=42)
model.fit(x_train, y_train)


def get_vehicle_type_numeric(vehicle_type):
    vehicle_type_mapping = {
        "Premium": 1,
        "Economy": 0
    }
    return vehicle_type_mapping.get(vehicle_type)


app = Flask(__name__)
CORS(app)

@app.route('/')
def index():
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict_price():
    try:
        # Get data from request
        data = request.json
        
        # Extract parameters
        number_of_riders = int(data.get('riders'))
        number_of_drivers = int(data.get('drivers'))
        vehicle_type = data.get('vehicleType')
        expected_ride_duration = float(data.get('duration'))
        
        # Validate vehicle type
        vehicle_type_numeric = get_vehicle_type_numeric(vehicle_type)
        if vehicle_type_numeric is None:
            return jsonify({"error": "Invalid vehicle type"}), 400
        
        # Prepare input data
        input_data = np.array([[number_of_riders, number_of_drivers, vehicle_type_numeric, expected_ride_duration]])
        
        # Predict price
        predicted_price = model.predict(input_data)[0]
        
        # Return prediction
        return jsonify({
            "predictedPrice": round(predicted_price, 2),
            "vehicleType": vehicle_type,
            "riders": number_of_riders,
            "drivers": number_of_drivers,
            "duration": expected_ride_duration
        })
    
    except ValueError as e:
        return jsonify({"error": str(e)}), 400
    except Exception as e:
        return jsonify({"error": "An unexpected error occurred"}), 500

if __name__ == '__main__':
    app.run(debug=True)