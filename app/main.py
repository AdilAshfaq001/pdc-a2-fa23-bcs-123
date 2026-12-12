"""Food-101 classifier web service (FastAPI).

GET  /accuracy  -> metrics of the model that is packaged in this image (from metrics.json)
POST /predict   -> multipart form, file field "image" -> {"label": ..., "confidence": ...}
"""
import io
import json
import os

import numpy as np
import torch
import torch.nn as nn
import torchvision
from fastapi import FastAPI, File, HTTPException, UploadFile
from PIL import Image

MODEL_DIR = os.environ.get("MODEL_DIR", "/app/model")
IMG = 224
ACCURACY_FIELDS = ("accuracy", "model_version", "trained_on_batch", "gpus", "train_minutes", "student_id")

torch.set_num_threads(max(1, os.cpu_count() or 1))

with open(os.path.join(MODEL_DIR, "metrics.json")) as f:
    METRICS = json.load(f)

_ckpt = torch.load(os.path.join(MODEL_DIR, "model.pt"), map_location="cpu")
CLASSES = _ckpt["classes"]
MODEL = torchvision.models.resnet50()
MODEL.fc = nn.Linear(MODEL.fc.in_features, len(CLASSES))
MODEL.load_state_dict(_ckpt["state_dict"])
MODEL.eval()
del _ckpt

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def load_square(fp, size=IMG):
    """Identical to the preprocessing used for training/testing in kaggle/train.py."""
    im = Image.open(fp)
    im.draft("RGB", (size, size))
    im = im.convert("RGB")
    w, h = im.size
    s = size / min(w, h)
    nw, nh = max(size, round(w * s)), max(size, round(h * s))
    im = im.resize((nw, nh), Image.BILINEAR)
    l, t = (nw - size) // 2, (nh - size) // 2
    return np.asarray(im.crop((l, t, l + size, t + size)), dtype=np.uint8)


app = FastAPI(title="Food-101 classifier", version=str(METRICS.get("model_version")))


@app.get("/accuracy")
def accuracy():
    return {k: METRICS[k] for k in ACCURACY_FIELDS}


@app.post("/predict")
async def predict(image: UploadFile = File(...)):
    data = await image.read()
    try:
        arr = load_square(io.BytesIO(data))
    except Exception:
        raise HTTPException(status_code=400, detail="could not decode image")
    x = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).float().div_(255)
    x = (x - MEAN) / STD
    with torch.inference_mode():
        p = torch.softmax(MODEL(x), dim=1)[0]
    conf, idx = p.max(0)
    return {"label": CLASSES[int(idx)], "confidence": round(float(conf), 4)}


@app.get("/health")
def health():
    return {"status": "ok"}
