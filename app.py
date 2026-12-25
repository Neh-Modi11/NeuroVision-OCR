import base64
import csv
import io
import os
import time
from typing import List, Optional

import cv2
import numpy as np
import torch
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image
from pydantic import BaseModel

from model import DigitCNN, compute_gradcam

app = FastAPI(title="NeuroDigit Studio Pro", version="2.5.0")

# Ensure directories exist
os.makedirs("models", exist_ok=True)
os.makedirs("data/feedback", exist_ok=True)
os.makedirs("static", exist_ok=True)

app.mount("/static", StaticFiles(directory="static"), name="static")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = DigitCNN().to(device)
MODEL_PATH = "models/digit_cnn.pt"
model_loaded = False

def load_model_if_exists():
    global model_loaded
    if os.path.exists(MODEL_PATH):
        model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
        model.eval()
        model_loaded = True
        print(f"[INFO] Loaded model from {MODEL_PATH}")
    else:
        print(f"[WARN] {MODEL_PATH} not found. Run `python train_model.py` first!")

load_model_if_exists()

class PredictRequest(BaseModel):
    image_base64: str
    invert: bool = False
    noise: float = 0.0
    blur: int = 0
    rotation: float = 0.0

class FeedbackRequest(BaseModel):
    image_base64: str
    predicted_label: int
    correct_label: int
    confidence: float

def decode_base64_image(b64_str: str) -> np.ndarray:
    if "," in b64_str:
        b64_str = b64_str.split(",")[1]
    img_bytes = base64.b64decode(b64_str)
    img = Image.open(io.BytesIO(img_bytes)).convert("L")
    return np.array(img)

def apply_perturbations(img: np.ndarray, invert: bool, noise: float, blur: int, rotation: float) -> np.ndarray:
    out = img.copy()
    if invert:
        out = 255 - out
    if abs(rotation) > 0.1:
        h, w = out.shape
        M = cv2.getRotationMatrix2D((w // 2, h // 2), rotation, 1.0)
        out = cv2.warpAffine(out, M, (w, h), borderValue=0)
    if blur > 0:
        k = blur if blur % 2 == 1 else blur + 1
        out = cv2.GaussianBlur(out, (k, k), 0)
    if noise > 0:
        gauss = np.random.normal(0, noise * 255, out.shape)
        out = np.clip(out.astype(np.float32) + gauss, 0, 255).astype(np.uint8)
    return out

def preprocess_to_mnist(crop: np.ndarray) -> np.ndarray:
    """Center and resize a single digit crop to 28x28 matching MNIST distribution."""
    h, w = crop.shape
    if h == 0 or w == 0:
        return np.zeros((28, 28), dtype=np.uint8)
    max_dim = max(h, w)
    scale = 20.0 / max_dim
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    resized = cv2.resize(crop, (new_w, new_h), interpolation=cv2.INTER_AREA)

    canvas = np.zeros((28, 28), dtype=np.uint8)
    x_off = (28 - new_w) // 2
    y_off = (28 - new_h) // 2
    canvas[y_off:y_off + new_h, x_off:x_off + new_w] = resized

    # Shift to center of mass
    moments = cv2.moments(canvas)
    if moments["m00"] > 0:
        cx = moments["m10"] / moments["m00"]
        cy = moments["m01"] / moments["m00"]
        dx = 14.0 - cx
        dy = 14.0 - cy
        M = np.float32([[1, 0, dx], [0, 1, dy]])
        canvas = cv2.warpAffine(canvas, M, (28, 28), borderValue=0)
    return canvas

def array_to_base64_png(arr: np.ndarray) -> str:
    pil_img = Image.fromarray(arr.astype(np.uint8))
    buf = io.BytesIO()
    pil_img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("utf-8")

def create_heatmap_base64(cam: np.ndarray, digit_28: np.ndarray) -> str:
    heatmap = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
    digit_rgb = np.stack([digit_28, digit_28, digit_28], axis=-1)
    overlay = np.uint8(0.55 * heatmap + 0.45 * digit_rgb)
    pil_img = Image.fromarray(overlay).resize((168, 168), Image.NEAREST)
    buf = io.BytesIO()
    pil_img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("utf-8")

def to_tensor(img_28: np.ndarray) -> torch.Tensor:
    t = img_28.astype(np.float32) / 255.0
    t = (t - 0.1307) / 0.3081
    return torch.tensor(t, dtype=torch.float32).unsqueeze(0).unsqueeze(0).to(device)

@app.get("/")
def serve_home():
    return FileResponse("static/index.html")

@app.get("/api/status")
def status():
    feedback_csv = "data/feedback/corrections.csv"
    feedback_count = 0
    if os.path.exists(feedback_csv):
        with open(feedback_csv, "r", encoding="utf-8") as f:
            feedback_count = max(0, sum(1 for _ in f) - 1)
    return {
        "model_loaded": model_loaded,
        "device": str(device),
        "feedback_count": feedback_count
    }

@app.post("/api/predict")
def predict_single(req: PredictRequest):
    if not model_loaded:
        raise HTTPException(status_code=503, detail="Model not trained yet. Run `python train_model.py`.")

    raw = decode_base64_image(req.image_base64)
    perturbed = apply_perturbations(raw, req.invert, req.noise, req.blur, req.rotation)

    # Bounding box crop
    _, thresh = cv2.threshold(perturbed, 20, 255, cv2.THRESH_BINARY)
    coords = cv2.findNonZero(thresh)
    if coords is None:
        return {"error": "Canvas is empty. Please draw a digit."}
    x, y, w, h = cv2.boundingRect(coords)
    crop = perturbed[y:y+h, x:x+w]
    digit_28 = preprocess_to_mnist(crop)

    t = to_tensor(digit_28)
    with torch.no_grad():
        logits = model(t)
        probs = torch.softmax(logits, dim=1)[0].cpu().numpy()

    pred = int(np.argmax(probs))
    cam, _ = compute_gradcam(model, t, pred)

    # Compute entropy as uncertainty metric
    entropy = float(-np.sum(probs * np.log(probs + 1e-10)) / np.log(10))

    return {
        "prediction": pred,
        "confidence": float(probs[pred]),
        "entropy": round(entropy, 4),
        "probabilities": [float(p) for p in probs],
        "preprocessed_preview": array_to_base64_png(cv2.resize(digit_28, (168, 168), interpolation=cv2.INTER_NEAREST)),
        "gradcam_overlay": create_heatmap_base64(cam, digit_28),
        "bbox": {"x": int(x), "y": int(y), "w": int(w), "h": int(h)}
    }

@app.post("/api/predict_multi")
def predict_multi_digits(req: PredictRequest):
    if not model_loaded:
        raise HTTPException(status_code=503, detail="Model not trained yet. Run `python train_model.py`.")

    raw = decode_base64_image(req.image_base64)
    perturbed = apply_perturbations(raw, req.invert, req.noise, req.blur, req.rotation)
    _, thresh = cv2.threshold(perturbed, 30, 255, cv2.THRESH_BINARY)

    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes = []
    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        if w * h > 80 and h > 10:
            boxes.append((x, y, w, h))

    if not boxes:
        return {"error": "No digits detected. Draw larger, separated digits."}

    # Sort left-to-right
    boxes.sort(key=lambda b: b[0])
    results = []
    number_str = ""
    for (x, y, w, h) in boxes:
        crop = perturbed[y:y+h, x:x+w]
        digit_28 = preprocess_to_mnist(crop)
        t = to_tensor(digit_28)
        with torch.no_grad():
            probs = torch.softmax(model(t), dim=1)[0].cpu().numpy()
        pred = int(np.argmax(probs))
        number_str += str(pred)
        results.append({
            "digit": pred,
            "confidence": float(probs[pred]),
            "bbox": {"x": int(x), "y": int(y), "w": int(w), "h": int(h)},
            "preview": array_to_base64_png(cv2.resize(digit_28, (56, 56), interpolation=cv2.INTER_NEAREST))
        })

    return {
        "sequence": number_str,
        "count": len(results),
        "items": results
    }

@app.post("/api/feedback")
def save_feedback(req: FeedbackRequest):
    ts = int(time.time() * 1000)
    img_path = f"data/feedback/sample_{ts}_true_{req.correct_label}.png"
    raw = decode_base64_image(req.image_base64)
    Image.fromarray(raw).save(img_path)

    csv_path = "data/feedback/corrections.csv"
    write_header = not os.path.exists(csv_path)
    with open(csv_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if write_header:
            writer.writerow(["timestamp", "file_path", "predicted_label", "correct_label", "confidence"])
        writer.writerow([ts, img_path, req.predicted_label, req.correct_label, round(req.confidence, 4)])

    return {"status": "saved", "file": img_path}
