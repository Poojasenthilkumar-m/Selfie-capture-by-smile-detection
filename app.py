# app.py
from flask import Flask, request, jsonify, send_from_directory
import cv2
import numpy as np
import os
import time

app = Flask(__name__, static_folder='.', static_url_path='')

SAVE_PATH = "selfies"
os.makedirs(SAVE_PATH, exist_ok=True)

# Haar cascade files (OpenCV ships these)
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
smile_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_smile.xml')

@app.route('/')
def index():
    # serve the index.html from project root
    return send_from_directory('.', 'index.html')

@app.route('/detect_smile', methods=['POST'])
def detect_smile():
    """
    Receives a single image frame (form field 'frame') from the frontend,
    runs face and smile detection, saves selfie image if smile detected,
    and returns JSON { "smile": True/False, "path": "<saved path or ''>" }
    """
    if 'frame' not in request.files:
        return jsonify({"error": "no frame uploaded"}), 400

    file = request.files['frame']
    file_bytes = file.read()
    # convert bytes to numpy array for OpenCV
    nparr = np.frombuffer(file_bytes, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if img is None:
        return jsonify({"error": "could not decode image"}), 400

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    found_smile = False
    for (x, y, w, h) in faces:
        face_region_gray = gray[y:y+h, x:x+w]
        smiles = smile_cascade.detectMultiScale(face_region_gray, 1.7, 20)
        if len(smiles) > 0:
            found_smile = True
            break

    saved_path = ""
    if found_smile:
        ts = int(time.time())
        filename = f"selfie_{ts}.jpg"
        saved_path = os.path.join(SAVE_PATH, filename)
        cv2.imwrite(saved_path, img)

    return jsonify({"smile": bool(found_smile), "path": saved_path})

if __name__ == '__main__':
    # debug True for development; set host=0.0.0.0 to allow LAN access if needed
    app.run(host='127.0.0.1', port=5000, debug=True)
