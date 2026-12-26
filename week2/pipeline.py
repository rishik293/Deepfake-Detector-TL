"""Week 2 pipeline: image -> face detection -> face crop -> deepfake classifier -> scores."""
import os
import urllib.request

import mediapipe as mp
import numpy as np
import torch
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision
from PIL import Image, ImageOps
from transformers import AutoImageProcessor, AutoModelForImageClassification

FACE_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_detector/"
    "blaze_face_short_range/float16/1/blaze_face_short_range.tflite"
)
FACE_MODEL_PATH = "blaze_face_short_range.tflite"
CLASSIFIER_ID = "dima806/deepfake_vs_real_image_detection"  # change after mentor approval
MARGIN = 0.2  # extra space around the detected face box


def load_face_detector(min_confidence=0.5):
    """Download the BlazeFace model once, then create a MediaPipe face detector."""
    if not os.path.exists(FACE_MODEL_PATH):
        urllib.request.urlretrieve(FACE_MODEL_URL, FACE_MODEL_PATH)
    options = vision.FaceDetectorOptions(
        base_options=mp_python.BaseOptions(model_asset_path=FACE_MODEL_PATH),
        min_detection_confidence=min_confidence,
    )
    return vision.FaceDetector.create_from_options(options)


def load_classifier(model_id=CLASSIFIER_ID):
    """Load the pre-trained Hugging Face image classifier and its preprocessor."""
    processor = AutoImageProcessor.from_pretrained(model_id)
    model = AutoModelForImageClassification.from_pretrained(model_id)
    model.eval()  # inference mode: no training behaviour such as dropout
    return processor, model


def detect_faces(detector, pil_image):
    """Return a list of {"box": (x1, y1, x2, y2), "crop": PIL image} for every face found."""
    rgb = np.array(pil_image.convert("RGB"))
    h, w, _ = rgb.shape
    result = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
    faces = []
    for det in result.detections:
        b = det.bounding_box
        mx, my = int(b.width * MARGIN), int(b.height * MARGIN)
        x1, y1 = max(0, b.origin_x - mx), max(0, b.origin_y - my)
        x2, y2 = min(w, b.origin_x + b.width + mx), min(h, b.origin_y + b.height + my)
        if x2 <= x1 or y2 <= y1:  # skip empty boxes
            continue
        faces.append({"box": (x1, y1, x2, y2), "crop": Image.fromarray(rgb[y1:y2, x1:x2])})
    return faces


def classify_face(processor, model, face_img):
    """Return {"Real": p, "Fake": p} for one face crop."""
    inputs = processor(images=face_img, return_tensors="pt")  # resize + normalise
    with torch.no_grad():
        logits = model(**inputs).logits                       # raw scores
    probs = torch.softmax(logits, dim=-1)[0]                  # scores -> probabilities
    scores = {}
    for idx, p in enumerate(probs.tolist()):
        label = model.config.id2label[idx]                    # "Real"/"Fake" or "Realism"/"Deepfake"
        scores["Real" if label.lower().startswith("real") else "Fake"] = p
    return scores


def analyze_image(pil_image, detector, processor, model):
    """Full pipeline. Returns (image, results); results is empty if no face is found."""
    pil_image = ImageOps.exif_transpose(pil_image).convert("RGB")  # fix phone-photo rotation
    results = []
    for face in detect_faces(detector, pil_image):
        scores = classify_face(processor, model, face["crop"])
        results.append({**face, "scores": scores, "prediction": max(scores, key=scores.get)})
    return pil_image, results
