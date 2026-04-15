from flask import Flask, request, jsonify
import joblib
import numpy as np

app = Flask(__name__)
model = joblib.load('sales_model.pkl')

@app.route('/predict_sales', methods=['POST'])
def predict():
    try:
        content = request.get_json()
        # Input format: [Store_ID, Promotion, Holiday, Competitor_Price, DayOfWeek, Month]
        features = np.array(content['features']).reshape(1, -1)
        
        prediction = model.predict(features)[0]
        
        return jsonify({
            'status': 'success',
            'predicted_sales_units': round(float(prediction), 2),
            'currency': 'USD'
        })
    except Exception as e:
        return jsonify({'status': 'error', 'message': str(e)}), 400

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000)
