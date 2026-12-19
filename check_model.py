import numpy as np
import torch
from PIL import Image
from transformers import pipeline

MODEL_ID = "prithivMLmods/Deep-Fake-Detector-v2-Model"
device = 0 if torch.cuda.is_available() else -1

pipe = pipeline("image-classification", model=MODEL_ID, device=device)

# Dummy random image, sirf ye check karne ke liye ki model chal raha hai
dummy = Image.fromarray(np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8))
print(pipe(dummy))