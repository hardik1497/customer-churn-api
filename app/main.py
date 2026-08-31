from flask import Flask, request, jsonify
from app.utils import load_model_and_transformer, prepare_input_data

app = Flask(__name__)

# Load model and transformer on startup
try:
    model, transformer = load_model_and_transformer()
except Exception as e:
    print(f"Error loading model or transformer: {e}")
    model, transformer = None, None

@app.route('/predict', methods=['POST'])
def predict():
    if model is None or transformer is None:
        return jsonify({"error": "Model or transformer not loaded."}), 500
    
    try:
        data = request.get_json()
        if not data or 'customer' not in data:
            return jsonify({"error": "Invalid request format. Expected {'customer': {...}}"}), 400
        
        customer_data = data['customer']
        
        # 1. Convert JSON to single-row pandas.DataFrame
        df_input = prepare_input_data(customer_data)
        
        # 2. Apply preprocessing
        X_transformed = transformer.transform(df_input)
        
        # 3. Pass to model
        prediction = model.predict(X_transformed)[0]
        probability = model.predict_proba(X_transformed)[0][1] # Probability of class 1 ("Yes")
        
        # Return JSON
        return jsonify({
            "churn_probability": round(float(probability), 2),
            "churn_prediction": "Yes" if prediction == 1 else "No"
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 400

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=8000)
