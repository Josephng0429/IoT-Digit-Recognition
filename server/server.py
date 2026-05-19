# server.py - Flask server for digit recognition

import os
import io
import base64
import json
import time
import threading
from datetime import datetime

import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import transforms, datasets
from torch.utils.data import DataLoader, TensorDataset
from PIL import Image
from flask import Flask, request, jsonify

from model import MNISTNet

app = Flask(__name__)

# Global state
MODEL_PATH = os.path.join(os.path.dirname(__file__), 'mnist_model.pth')
CORRECTIONS_PATH = os.path.join(os.path.dirname(__file__), 'corrections.json')

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = MNISTNet().to(device)
model_lock = threading.Lock()  # Thread safety for concurrent access

# Store corrections for online model updating
corrections = []
retrain_in_progress = False

# Image preprocessing pipeline (must match training)
transform = transforms.Compose([
    transforms.Grayscale(num_output_channels=1),
    transforms.Resize((28, 28)),
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,))
])

# Request log for demonstrating concurrent users
request_log = []


def load_model():
    """Load the trained model weights."""
    global model
    if os.path.exists(MODEL_PATH):
        model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
        model.eval()
        print(f"Model loaded from {MODEL_PATH}")
    else:
        print("WARNING: No trained model found. Run train.py first!")


def save_corrections():
    """Persist corrections to disk."""
    with open(CORRECTIONS_PATH, 'w') as f:
        json.dump(corrections, f)


def load_corrections():
    """Load corrections from disk."""
    global corrections
    if os.path.exists(CORRECTIONS_PATH):
        with open(CORRECTIONS_PATH, 'r') as f:
            corrections = json.load(f)
        print(f"Loaded {len(corrections)} existing corrections")


# API endpoints
@app.route('/health', methods=['GET'])
def health():
    """Health check endpoint."""
    return jsonify({
        'status': 'ok',
        'model_loaded': os.path.exists(MODEL_PATH),
        'device': str(device),
        'timestamp': datetime.now().isoformat()
    })


@app.route('/status', methods=['GET'])
def status():
    """Show model status and statistics."""
    return jsonify({
        'model_loaded': os.path.exists(MODEL_PATH),
        'corrections_count': len(corrections),
        'retrain_in_progress': retrain_in_progress,
        'total_requests': len(request_log),
        'recent_requests': request_log[-10:],  # Last 10 requests
        'device': str(device)
    })


@app.route('/predict', methods=['POST'])
def predict():
    """Accepts a base64 image and returns the predicted digit."""
    try:
        data = request.get_json()

        if not data or 'image' not in data:
            return jsonify({'error': 'No image provided. Send base64 image in "image" field.'}), 400

        device_id = data.get('device_id', 'unknown')

        # Decode base64 image
        image_data = base64.b64decode(data['image'])
        image = Image.open(io.BytesIO(image_data)).convert('L')  # Convert to grayscale

        # Preprocess: MNIST has white digits on black background
        # The drawing from the app is black on white, so we invert
        image = transforms.functional.invert(image)

        # Apply transforms
        tensor = transform(image).unsqueeze(0).to(device)

        # Predict with thread safety
        with model_lock:
            model.eval()
            with torch.no_grad():
                output = model(tensor)
                probabilities = torch.softmax(output, dim=1)
                confidence, predicted = torch.max(probabilities, 1)

        prediction = predicted.item()
        conf = confidence.item()
        probs = probabilities[0].cpu().tolist()

        # Log request for concurrent user demonstration
        log_entry = {
            'device_id': device_id,
            'prediction': prediction,
            'confidence': round(conf, 4),
            'timestamp': datetime.now().isoformat()
        }
        request_log.append(log_entry)

        return jsonify({
            'prediction': prediction,
            'confidence': round(conf, 4),
            'probabilities': [round(p, 4) for p in probs],
            'device_id': device_id,
            'timestamp': datetime.now().isoformat()
        })

    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/correct', methods=['POST'])
def correct():
    """Save a correction (image + correct label) for retraining later."""
    try:
        data = request.get_json()

        if not data or 'image' not in data or 'correct_label' not in data:
            return jsonify({'error': 'Provide "image" and "correct_label" fields.'}), 400

        correct_label = int(data['correct_label'])
        if correct_label < 0 or correct_label > 9:
            return jsonify({'error': 'Label must be 0-9.'}), 400

        device_id = data.get('device_id', 'unknown')

        # Store the correction
        correction = {
            'image': data['image'],
            'label': correct_label,
            'device_id': device_id,
            'timestamp': datetime.now().isoformat()
        }
        corrections.append(correction)
        save_corrections()

        return jsonify({
            'status': 'correction_saved',
            'total_corrections': len(corrections),
            'message': f'Correction saved. {len(corrections)} corrections available for retraining.'
        })

    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/retrain', methods=['POST'])
def retrain():
    """Retrain the model with collected corrections. Runs in a background thread."""
    global retrain_in_progress

    if retrain_in_progress:
        return jsonify({'status': 'retrain_already_in_progress'}), 409

    if len(corrections) == 0:
        return jsonify({'status': 'no_corrections', 'message': 'No corrections to retrain on.'}), 400

    def do_retrain():
        global retrain_in_progress
        retrain_in_progress = True

        try:
            print(f"\n{'='*60}")
            print(f"RETRAINING MODEL with {len(corrections)} corrections")
            print(f"{'='*60}")

            # Prepare correction data
            correction_images = []
            correction_labels = []

            for c in corrections:
                image_data = base64.b64decode(c['image'])
                image = Image.open(io.BytesIO(image_data)).convert('L')
                image = transforms.functional.invert(image)
                tensor = transform(image)
                correction_images.append(tensor)
                correction_labels.append(c['label'])

            correction_tensors = torch.stack(correction_images)
            correction_label_tensors = torch.tensor(correction_labels, dtype=torch.long)

            # Create a small dataset combining some MNIST + corrections
            # Use a subset of MNIST to keep retraining fast
            mnist_transform = transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize((0.1307,), (0.3081,))
            ])
            mnist_train = datasets.MNIST(
                root='./data', train=True, download=True, transform=mnist_transform
            )
            # Take a subset (5000 samples) for faster retraining
            subset_size = min(5000, len(mnist_train))
            subset_indices = torch.randperm(len(mnist_train))[:subset_size]
            mnist_images = torch.stack([mnist_train[i][0] for i in subset_indices])
            mnist_labels = torch.tensor([mnist_train[i][1] for i in subset_indices])

            # Combine MNIST subset with corrections (repeat corrections to give them more weight)
            repeat_factor = max(1, 50 // len(corrections))  # Ensure corrections have impact
            combined_images = torch.cat([mnist_images, correction_tensors.repeat(repeat_factor, 1, 1, 1)])
            combined_labels = torch.cat([mnist_labels, correction_label_tensors.repeat(repeat_factor)])

            dataset = TensorDataset(combined_images, combined_labels)
            loader = DataLoader(dataset, batch_size=64, shuffle=True)

            # Fine-tune model
            with model_lock:
                model.train()
                optimizer = optim.Adam(model.parameters(), lr=0.0005)
                criterion = nn.CrossEntropyLoss()

                for epoch in range(3):  # Few epochs for fine-tuning
                    total_loss = 0
                    for batch_data, batch_labels in loader:
                        batch_data = batch_data.to(device)
                        batch_labels = batch_labels.to(device)

                        optimizer.zero_grad()
                        output = model(batch_data)
                        loss = criterion(output, batch_labels)
                        loss.backward()
                        optimizer.step()
                        total_loss += loss.item()

                    avg_loss = total_loss / len(loader)
                    print(f"  Retrain Epoch {epoch+1}/3 - Loss: {avg_loss:.4f}")

                # Save updated model
                torch.save(model.state_dict(), MODEL_PATH)
                model.eval()

            print(f"Retraining complete. Model saved.")
            print(f"{'='*60}\n")

        except Exception as e:
            print(f"Retraining error: {e}")
        finally:
            retrain_in_progress = False

    # Run retraining in background thread
    thread = threading.Thread(target=do_retrain)
    thread.start()

    return jsonify({
        'status': 'retrain_started',
        'corrections_count': len(corrections),
        'message': 'Retraining started in background. Check /status for progress.'
    })


if __name__ == '__main__':
    load_corrections()
    load_model()

    print("\n" + "=" * 60)
    print("IoT Digit Recognition Server")
    print("=" * 60)
    print(f"Device: {device}")
    print(f"Model loaded: {os.path.exists(MODEL_PATH)}")
    print(f"Pending corrections: {len(corrections)}")
    print("\nEndpoints:")
    print("  GET  /health   - Health check")
    print("  GET  /status   - Model status & stats")
    print("  POST /predict  - Predict digit from image")
    print("  POST /correct  - Submit correction")
    print("  POST /retrain  - Trigger model retraining")
    print("=" * 60 + "\n")

    # threaded=True enables concurrent user support
    app.run(host='0.0.0.0', port=5000, threaded=True, debug=False)
