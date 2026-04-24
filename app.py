import pickle
from flask import Flask, render_template, jsonify, request
from flask_cors import CORS

app = Flask(__name__)
CORS(app)

def load_model():
    with open('models/knn_model.pkl', 'rb') as f:
        return pickle.load(f)

def load_accuracy():
    with open('models/accuracy.txt', 'r') as f:
        return float(f.read())

def load_feature_ranges():
    with open('models/feature_ranges.pkl', 'rb') as f:
        return pickle.load(f)

def load_target_names():
    with open('models/target_names.pkl', 'rb') as f:
        return pickle.load(f)

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/api/accuracy', methods=['GET'])
def get_accuracy():
    try:
        accuracy = load_accuracy()
        return jsonify({
            'success': True,
            'accuracy': accuracy
        })
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500

@app.route('/api/predict', methods=['GET', 'POST'])
def predict():
    try:
        if request.method == 'POST':
            data = request.get_json()
        else:
            data = request.args

        sepal_length = float(data.get('sepal_length'))
        sepal_width = float(data.get('sepal_width'))
        petal_length = float(data.get('petal_length'))
        petal_width = float(data.get('petal_width'))

        model = load_model()
        target_names = load_target_names()

        features = [[sepal_length, sepal_width, petal_length, petal_width]]
        prediction = model.predict(features)
        prediction_proba = model.predict_proba(features)

        predicted_class = int(prediction[0])
        predicted_name = target_names[predicted_class]
        confidence = float(prediction_proba[0][predicted_class])

        probabilities = {}
        for i, name in enumerate(target_names):
            probabilities[name] = float(prediction_proba[0][i])

        return jsonify({
            'success': True,
            'prediction': predicted_name,
            'prediction_class': predicted_class,
            'confidence': confidence,
            'probabilities': probabilities
        })
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500

@app.route('/api/config', methods=['GET'])
def get_config():
    try:
        feature_ranges = load_feature_ranges()
        target_names = load_target_names()
        accuracy = load_accuracy()

        return jsonify({
            'success': True,
            'feature_ranges': feature_ranges,
            'target_names': list(target_names),
            'accuracy': accuracy
        })
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)
