from flask import Flask, render_template, request, redirect, url_for, session, jsonify
from pathlib import Path
import torch
import torchvision.transforms as transforms
from PIL import Image
import io
import os
import sys
import base64

# Reuse model definition from train.py
from train import DeepfakeDetectionModel
from explainer import explain_prediction

# Ensure templates directory exists and is found
template_dir = Path(__file__).parent / 'templates'
if not template_dir.exists():
    template_dir.mkdir(parents=True, exist_ok=True)

app = Flask(__name__, template_folder=str(template_dir))
static_dir = Path(__file__).parent / 'static'
if not static_dir.exists():
    static_dir.mkdir(parents=True, exist_ok=True)

app = Flask(__name__, 
            template_folder=str(template_dir),
            static_folder=str(static_dir),
            static_url_path='/static')

# Allow larger uploads (50 MB). Adjust if needed.
app.config['MAX_CONTENT_LENGTH'] = 50 * 1024 * 1024

from werkzeug.exceptions import RequestEntityTooLarge


@app.errorhandler(RequestEntityTooLarge)
def handle_large_request(e):
    return jsonify({'error': 'Uploaded file is too large (limit 50 MB)'}), 413
app.secret_key = os.environ.get('WEB_APP_SECRET', 'change-me-local')

# Simple user store (replace with DB or proper auth in production)
USERS = {
    'tester': 'password',
    'admin': 'admin'
}

# Load model at startup (if available)
CHECKPOINT_PATH = Path('checkpoints') / 'model_best.pt'
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = None
if CHECKPOINT_PATH.exists():
    try:
        checkpoint = torch.load(CHECKPOINT_PATH, map_location=device)
        model = DeepfakeDetectionModel(num_classes=2, pretrained=False)
        model.load_state_dict(checkpoint['model_state_dict'])
        model.to(device)
        model.eval()
        print(f"✅ Modèle chargé pour le serveur depuis {CHECKPOINT_PATH}")
    except Exception as e:
        print(f"⚠️ Échec chargement modèle: {e}")
else:
    print(f"⚠️ Checkpoint introuvable: {CHECKPOINT_PATH}")

# Preprocessing pipeline (match evaluation)
preprocess = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])


@app.route('/')
def index():
    if session.get('user'):
        return redirect(url_for('test_page'))
    return redirect(url_for('login'))


@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        username = request.form.get('username')
        password = request.form.get('password')
        if username in USERS and USERS[username] == password:
            session['user'] = username
            return redirect(url_for('test_page'))
        else:
            return render_template('login_new.html', error='Identifiants invalides')
    return render_template('login_new.html')


@app.route('/logout')
def logout():
    session.clear()
    return redirect(url_for('login'))


@app.route('/test')
def test_page():
    if not session.get('user'):
        return redirect(url_for('login'))
    return render_template('test_new.html', user=session.get('user'), model_loaded=(model is not None))


@app.route('/predict', methods=['POST'])
def predict():
    if not session.get('user'):
        return jsonify({'error': 'Not authenticated'}), 401

    if model is None:
        return jsonify({'error': 'No model loaded on server'}), 500

    # Support file upload or base64 image (from camera capture)
    image = None
    if 'file' in request.files:
        f = request.files['file']
        try:
            image = Image.open(io.BytesIO(f.read())).convert('RGB')
        except Exception as e:
            return jsonify({'error': f'Invalid image file: {e}'}), 400
    else:
        # Try form field or JSON body with base64
        img_b64 = request.form.get('image_base64') or (request.json.get('image_base64') if request.is_json else None)
        if img_b64:
            try:
                # strip header if present
                if img_b64.startswith('data:'):
                    img_b64 = img_b64.split(',', 1)[1]
                decoded = base64.b64decode(img_b64)
                image = Image.open(io.BytesIO(decoded)).convert('RGB')
            except Exception as e:
                return jsonify({'error': f'Invalid base64 image: {e}'}), 400
        else:
            return jsonify({'error': 'No file or image_base64 provided'}), 400

    x = preprocess(image).unsqueeze(0).to(device)
    with torch.no_grad():
        outputs = model(x)
        probs = torch.softmax(outputs, dim=1).cpu().numpy()[0].tolist()
        pred_idx = int(torch.argmax(outputs, dim=1).cpu().numpy()[0])

    # Class names: 0=Fake, 1=Real (selon les labels du CSV)
    classes = ['Fake', 'Real']

    result = {
        'prediction': classes[pred_idx],
        'pred_index': pred_idx,
        'probabilities': {'Fake': float(probs[0]), 'Real': float(probs[1])}
    }

    return jsonify(result)


@app.route('/explain', methods=['POST'])
def explain():
    """Explique une prédiction avec heatmap Grad-CAM"""
    if not session.get('user'):
        return jsonify({'error': 'Not authenticated'}), 401

    if model is None:
        return jsonify({'error': 'No model loaded on server'}), 500

    # Support file upload or base64 image (from camera capture)
    image = None
    if 'file' in request.files:
        f = request.files['file']
        try:
            image = Image.open(io.BytesIO(f.read())).convert('RGB')
        except Exception as e:
            return jsonify({'error': f'Invalid image file: {e}'}), 400
    else:
        img_b64 = request.form.get('image_base64') or (request.json.get('image_base64') if request.is_json else None)
        if img_b64:
            try:
                if img_b64.startswith('data:'):
                    img_b64 = img_b64.split(',', 1)[1]
                decoded = base64.b64decode(img_b64)
                image = Image.open(io.BytesIO(decoded)).convert('RGB')
            except Exception as e:
                return jsonify({'error': f'Invalid base64 image: {e}'}), 400
        else:
            return jsonify({'error': 'No file or image_base64 provided'}), 400

    x = preprocess(image).unsqueeze(0).to(device)
    try:
        explanation = explain_prediction(model, x, device)
        return jsonify(explanation)
    except Exception as e:
        return jsonify({'error': f'Explanation failed: {str(e)}'}), 500



if __name__ == '__main__':
    # Run in debug for local testing
    try:
        print("🚀 Démarrage du serveur Flask...")
        print(f"📁 Templates: {template_dir}")
        print(f"🔌 http://127.0.0.1:5000")
        # Disable debug auto-reload for stability during UI testing
        app.run(host='127.0.0.1', port=5000, debug=False, use_reloader=False, threaded=True)
    except Exception as e:
        print(f"❌ Erreur au démarrage: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

