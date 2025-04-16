import cv2
import numpy as np

# CLAHE (Contrast Limited Adaptive Histogram Equalization)
def apply_clahe(img_bgr):
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
    l_clahe = clahe.apply(l)
    lab_clahe = cv2.merge((l_clahe, a, b))
    return cv2.cvtColor(lab_clahe, cv2.COLOR_LAB2BGR)

# Gamma correction
def gamma_correction(img_bgr, gamma=1.2):
    inv_gamma = 1.0 / gamma
    table = np.array([(i/255.0) ** inv_gamma * 255 for i in range(256)]).astype("uint8")
    return cv2.LUT(img_bgr, table)

# Suppress extreme highlights
def highlight_suppression(img_bgr, threshold_value=245):
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    _, mask = cv2.threshold(gray, threshold_value, 255, cv2.THRESH_BINARY)
    clamped = img_bgr.copy()
    clamped[mask == 255] = np.clip(clamped[mask == 255], 0, 200)
    return clamped

# Pre-process a single frame
def preprocess_frame(frame, gamma=1.2, threshold_value=245):
    # Suppress extreme highlights
    frame = highlight_suppression(frame, threshold_value)
    # Apply gamma correction
    frame = gamma_correction(frame, gamma)
    # Apply CLAHE
    frame = apply_clahe(frame)
    return frame
