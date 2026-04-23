from flask import Flask, request, jsonify
import joblib

application = Flask(__name__)
model = joblib.load('sentiment_model.joblib')  # Load model at startup

@application.route('/predict', methods=['POST'])
def predict():
    data = request.get_json()         # Parse incoming JSON
    text = data.get('text', '')
    if not text:
        return jsonify({'error': 'No text provided'}), 400
    prediction = model.predict([text])[0]   # Run prediction
    return jsonify({'input_text': text, 'sentiment_prediction': prediction})

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000)  # Listen on all interfaces