import os
import pickle
import socket
from flask import Flask, render_template, jsonify, request
from flask_cors import CORS

app = Flask(__name__)
CORS(app)

MODELS_DIR = 'models'

def check_models_dir():
    if not os.path.exists(MODELS_DIR):
        return False, f"目录不存在: {MODELS_DIR}"
    return True, None

def check_file_exists(filename):
    filepath = os.path.join(MODELS_DIR, filename)
    if not os.path.exists(filepath):
        return False, f"文件不存在: {filepath}"
    return True, None

def load_model():
    success, error = check_models_dir()
    if not success:
        raise FileNotFoundError(error)
    
    success, error = check_file_exists('knn_model.pkl')
    if not success:
        raise FileNotFoundError(error)
    
    with open(os.path.join(MODELS_DIR, 'knn_model.pkl'), 'rb') as f:
        return pickle.load(f)

def load_accuracy():
    success, error = check_models_dir()
    if not success:
        raise FileNotFoundError(error)
    
    success, error = check_file_exists('accuracy.txt')
    if not success:
        raise FileNotFoundError(error)
    
    filepath = os.path.join(MODELS_DIR, 'accuracy.txt')
    with open(filepath, 'r', encoding='utf-8') as f:
        content = f.read().strip()
    
    try:
        return float(content)
    except ValueError as e:
        raise ValueError(f"无法将内容转换为浮点数: '{content}'. 错误: {e}")

def load_feature_ranges():
    success, error = check_models_dir()
    if not success:
        raise FileNotFoundError(error)
    
    success, error = check_file_exists('feature_ranges.pkl')
    if not success:
        raise FileNotFoundError(error)
    
    with open(os.path.join(MODELS_DIR, 'feature_ranges.pkl'), 'rb') as f:
        return pickle.load(f)

def load_target_names():
    success, error = check_models_dir()
    if not success:
        raise FileNotFoundError(error)
    
    success, error = check_file_exists('target_names.pkl')
    if not success:
        raise FileNotFoundError(error)
    
    with open(os.path.join(MODELS_DIR, 'target_names.pkl'), 'rb') as f:
        return pickle.load(f)

def get_available_port(start_port=5000, max_attempts=100):
    for port in range(start_port, start_port + max_attempts):
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                s.bind(('', port))
                return port
        except OSError:
            continue
    return start_port + max_attempts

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
    port = get_available_port()
    print(f"Flask 服务将在端口 {port} 上启动...")
    app.run(debug=True, host='0.0.0.0', port=port)
