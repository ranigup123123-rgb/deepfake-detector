import sys
import platform

import torch
import cv2
import numpy
import mediapipe as mp
import transformers
import streamlit

print("Python      :", sys.version.split()[0], "|", platform.system())
print("Torch       :", torch.__version__)
print("CUDA avail  :", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU         :", torch.cuda.get_device_name(0))
print("OpenCV      :", cv2.__version__)
print("NumPy       :", numpy.__version__)
print("MediaPipe   :", mp.__version__)
print("Transformers:", transformers.__version__)
print("Streamlit   :", streamlit.__version__)
print("\nAll imports OK")