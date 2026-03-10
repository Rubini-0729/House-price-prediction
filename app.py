import numpy as np
import pandas as pd
from flask import Flask, request, jsonify, render_template, url_for
import joblib

app = Flask(__name__)
app.config['SEND_FILE_MAX_AGE_DEFAULT'] = 0 

# Load the advanced model and preprocessing artifacts
try:
    artifact = joblib.load('advanced_house_model_stacking.pkl')
    model = artifact['model']
    label_encoders = artifact['label_encoders']
    scaler = artifact['scaler']
    num_imputer = artifact['num_imputer']
    cat_imputer = artifact['cat_imputer']
    num_cols = artifact['num_cols']
    cat_cols = artifact['cat_cols']
    
    # Original order of features during training
    feature_order = ['Area', 'Location', 'No. of Bedrooms', 'Resale', 'MaintenanceStaff', 
                     'Gymnasium', 'SwimmingPool', 'LandscapedGardens', 'JoggingTrack', 
                     'RainWaterHarvesting', 'IndoorGames', 'ShoppingMall', 'Intercom', 
                     'SportsFacility', 'ATM', 'ClubHouse', 'School', '24X7Security', 
                     'PowerBackup', 'CarParking', 'StaffQuarter', 'Cafeteria', 
                     'MultipurposeRoom', 'Hospital', 'WashingMachine', 'Gasconnection', 
                     'AC', 'Wifi', "Children'splayarea", 'LiftAvailable', 'BED', 
                     'VaastuCompliant', 'Microwave', 'GolfCourse', 'TV', 'DiningTable', 
                     'Sofa', 'Wardrobe', 'Refrigerator']
except Exception as e:
    print(f"Error loading model artifacts: {e}")

@app.route('/')
def home():
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
    '''
    For rendering results on HTML GUI
    '''
    try:
        # Extract features from form
        input_data = {}
        for col in feature_order:
            if col in request.form:
                val = request.form[col]
                input_data[col] = [val if val != "" else np.nan]
            else:
                input_data[col] = [np.nan]

        df = pd.DataFrame(input_data)

        # Convert numerical columns to float
        for col in num_cols:
            df[col] = pd.to_numeric(df[col], errors='coerce')

        # Preprocess Numerical Features
        df[num_cols] = num_imputer.transform(df[num_cols])
        
        # Preprocess Categorical Features
        if len(cat_cols) > 0:
            df[cat_cols] = cat_imputer.transform(df[cat_cols])
            for col in cat_cols:
                le = label_encoders[col]
                df[col] = df[col].astype(str)
                known_classes = set(le.classes_)
                # Handle unseen categories by mapping to the first known class
                df[col] = df[col].apply(lambda x: x if x in known_classes else le.classes_[0])
                df[col] = le.transform(df[col])
                
        # Scale numerical features
        df[num_cols] = scaler.transform(df[num_cols])
        
        # Ensure correct column order
        df = df[feature_order]
        
        # Predict
        prediction = model.predict(df)
        output = round(float(prediction[0]), 2)
        
        # Format the output with traditional thousands operators
        output_str = "{:,.2f}".format(output)

        return render_template('index.html', prediction_text=f'Estimated House Price: ₹ {output_str}')
    
    except Exception as e:
        return render_template('index.html', prediction_text=f'Error in prediction: {str(e)}')


@app.route('/predict_api', methods=['POST'])
def predict_api():
    '''
    For direct API calls through request
    '''
    try:
        data = request.get_json(force=True)
        df = pd.DataFrame([data])
        
        # Fill missing columns
        for col in feature_order:
            if col not in df.columns:
                df[col] = np.nan
                
        for col in num_cols:
            df[col] = pd.to_numeric(df[col], errors='coerce')
                
        df = df[feature_order]
        
        # Preprocess
        df[num_cols] = num_imputer.transform(df[num_cols])
        if len(cat_cols) > 0:
            df[cat_cols] = cat_imputer.transform(df[cat_cols])
            for col in cat_cols:
                le = label_encoders[col]
                df[col] = df[col].astype(str)
                known_classes = set(le.classes_)
                df[col] = df[col].apply(lambda x: x if x in known_classes else le.classes_[0])
                df[col] = le.transform(df[col])
                
        df[num_cols] = scaler.transform(df[num_cols])
        
        prediction = model.predict(df)
        output = float(prediction[0])
        
        return jsonify({'prediction': output})
    except Exception as e:
        return jsonify({'error': str(e)})

if __name__ == "__main__":
    app.run(debug=True)
