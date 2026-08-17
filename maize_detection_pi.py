#!/usr/bin/env python3
"""
Maize Foliar Disease Detection - Raspberry Pi GUI Script
Author: David | Federal University of Technology, Minna
Hardware: Raspberry Pi 3B+ with Pi Camera Module v2
Model: CNN-ViT Hybrid - TFLite INT8
Features: Smooth live feed, threaded capture, 5-layer false positive prevention
"""

import cv2
import numpy as np
import ai_edge_litert.interpreter as tflite
import sqlite3
import os
import threading
import time
from datetime import datetime
from picamera2 import Picamera2

# ─────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────
MODEL_PATH     = 'cnn_vit_int8.tflite'
DB_PATH        = 'detections.db'
IMG_SIZE       = 224
CONF_THRESHOLD = 0.70
DISPLAY_W      = 640
DISPLAY_H      = 480

CLASS_NAMES = [
    'Common_Rust', 'Fall_Armyworm', 'Gray_Leaf_Spot',
    'Healthy', 'Northern_Leaf_Blight',
]

RECOMMENDATIONS = {
    'Healthy':              'No disease detected. Continue regular monitoring.',
    'Common_Rust':          'Apply fungicide (Mancozeb). Remove infected leaves.',
    'Fall_Armyworm':        'Apply insecticide (Emamectin). Check weekly.',
    'Northern_Leaf_Blight': 'Apply copper-based fungicide. Improve drainage.',
    'Gray_Leaf_Spot':       'Apply strobilurin fungicide. Rotate crops.',
}

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD  = np.array([0.229, 0.224, 0.225], dtype=np.float32)

GREEN  = (0, 255, 0)
RED    = (0, 0, 255)
ORANGE = (0, 165, 255)
WHITE  = (255, 255, 255)
BLACK  = (0, 0, 0)
YELLOW = (0, 255, 255)
DARK   = (30, 30, 30)


# ─────────────────────────────────────────────
# DATABASE
# ─────────────────────────────────────────────
def setup_database():
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS detections (
            id         INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp  TEXT NOT NULL,
            disease    TEXT NOT NULL,
            confidence REAL NOT NULL,
            image_path TEXT
        )
    """)
    conn.commit()
    conn.close()
    print("Database ready:", DB_PATH)


def log_detection(disease, confidence, image_path=None):
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute(
        "INSERT INTO detections (timestamp, disease, confidence, image_path) VALUES (?, ?, ?, ?)",
        (datetime.now().isoformat(), disease, float(confidence), image_path)
    )
    conn.commit()
    conn.close()


# ─────────────────────────────────────────────
# PREPROCESSING
# ─────────────────────────────────────────────
def apply_clahe(image):
    lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
    l_channel, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l_enhanced = clahe.apply(l_channel)
    return cv2.cvtColor(cv2.merge([l_enhanced, a, b]), cv2.COLOR_LAB2RGB)


def preprocess_frame(frame):
    img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    img = apply_clahe(img)
    img = img.astype(np.float32) / 255.0
    img = (img - IMAGENET_MEAN) / IMAGENET_STD
    return np.expand_dims(img, axis=0)


# ─────────────────────────────────────────────
# 5-LAYER FALSE POSITIVE PREVENTION
# ─────────────────────────────────────────────
def is_bright_enough(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return np.mean(gray) > 50


def has_green_content(frame):
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    lower_green = np.array([30, 50, 50])
    upper_green = np.array([85, 255, 255])
    mask = cv2.inRange(hsv, lower_green, upper_green)
    green_ratio = np.count_nonzero(mask) / mask.size
    return green_ratio > 0.15


def has_leaf_shape(frame):
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    lower_green = np.array([25, 40, 40])
    upper_green = np.array([90, 255, 255])
    mask = cv2.inRange(hsv, lower_green, upper_green)
    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return False
    largest = max(contours, key=cv2.contourArea)
    area = cv2.contourArea(largest)
    frame_area = frame.shape[0] * frame.shape[1]
    if area < frame_area * 0.05:
        return False
    x, y, w, h = cv2.boundingRect(largest)
    aspect_ratio = max(w, h) / min(w, h) if min(w, h) > 0 else 0
    if aspect_ratio < 1.2:
        return False
    hull = cv2.convexHull(largest)
    hull_area = cv2.contourArea(hull)
    solidity = area / hull_area if hull_area > 0 else 0
    if solidity < 0.3:
        return False
    return True


def check_image_quality(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return cv2.Laplacian(gray, cv2.CV_64F).var() > 80


# ─────────────────────────────────────────────
# MODEL
# ─────────────────────────────────────────────
def load_model():
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}")
    interpreter = tflite.Interpreter(model_path=MODEL_PATH)
    interpreter.allocate_tensors()
    input_details  = interpreter.get_input_details()[0]
    output_details = interpreter.get_output_details()[0]
    print(f"Model loaded: {MODEL_PATH}")
    print(f"Input shape:  {input_details['shape']}")
    print(f"Output shape: {output_details['shape']}")
    return interpreter, input_details, output_details


def run_inference(interpreter, input_details, output_details, frame):
    input_data = preprocess_frame(frame)
    if input_details['dtype'] == np.int8:
        scale, zero_point = input_details['quantization']
        input_data = (input_data / scale + zero_point).astype(np.int8)
    interpreter.set_tensor(input_details['index'], input_data)
    interpreter.invoke()
    output = interpreter.get_tensor(output_details['index'])[0]
    if output_details['dtype'] == np.int8:
        scale, zero_point = output_details['quantization']
        output = (output.astype(np.float32) - zero_point) * scale
    output = np.exp(output - np.max(output))
    output = output / output.sum()
    class_id   = int(np.argmax(output))
    confidence = float(output[class_id])
    return CLASS_NAMES[class_id], confidence


# ─────────────────────────────────────────────
# GUI DRAWING
# ─────────────────────────────────────────────
def draw_viewfinder(canvas):
    h, w = canvas.shape[:2]
    cv2.rectangle(canvas, (0, 0), (w, 40), BLACK, -1)
    cv2.putText(canvas, "Maize Disease Detection - FUTMinna",
                (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.6, WHITE, 1)
    box_size = 220
    cx, cy = w // 2, h // 2
    x1, y1 = cx - box_size // 2, cy - box_size // 2
    x2, y2 = cx + box_size // 2, cy + box_size // 2
    cv2.rectangle(canvas, (x1, y1), (x2, y2), YELLOW, 2)
    cv2.putText(canvas, "Position leaf here",
                (x1, y1 - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, YELLOW, 1)
    cv2.rectangle(canvas, (0, h - 50), (w, h), BLACK, -1)
    cv2.putText(canvas, "SPACE = Scan leaf   |   Q = Quit",
                (10, h - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, WHITE, 1)
    return canvas


def draw_result_screen(captured_frame, state, disease=None, confidence=None):
    canvas = cv2.resize(captured_frame, (DISPLAY_W, DISPLAY_H))
    h, w = canvas.shape[:2]
    cv2.rectangle(canvas, (0, 0), (w, 40), BLACK, -1)
    cv2.putText(canvas, "Maize Disease Detection - FUTMinna",
                (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.6, WHITE, 1)
    cv2.rectangle(canvas, (0, h - 120), (w, h), DARK, -1)

    if state == 'no_leaf':
        cv2.putText(canvas, "No maize leaf detected!",
                    (10, h - 90), cv2.FONT_HERSHEY_SIMPLEX, 0.65, ORANGE, 2)
        cv2.putText(canvas, "Ensure leaf fills the frame and is well lit.",
                    (10, h - 60), cv2.FONT_HERSHEY_SIMPLEX, 0.5, WHITE, 1)
    elif state == 'wrong_shape':
        cv2.putText(canvas, "Object does not look like a maize leaf!",
                    (10, h - 90), cv2.FONT_HERSHEY_SIMPLEX, 0.55, ORANGE, 2)
        cv2.putText(canvas, "Place a flat maize leaf in the frame.",
                    (10, h - 60), cv2.FONT_HERSHEY_SIMPLEX, 0.5, WHITE, 1)
    elif state == 'blurry':
        cv2.putText(canvas, "Image too blurry!",
                    (10, h - 90), cv2.FONT_HERSHEY_SIMPLEX, 0.65, ORANGE, 2)
        cv2.putText(canvas, "Hold camera steady and try again.",
                    (10, h - 60), cv2.FONT_HERSHEY_SIMPLEX, 0.5, WHITE, 1)
    elif state == 'dark':
        cv2.putText(canvas, "Image too dark!",
                    (10, h - 90), cv2.FONT_HERSHEY_SIMPLEX, 0.65, ORANGE, 2)
        cv2.putText(canvas, "Improve lighting and try again.",
                    (10, h - 60), cv2.FONT_HERSHEY_SIMPLEX, 0.5, WHITE, 1)
    elif state == 'low_conf':
        cv2.putText(canvas, f"Uncertain ({confidence*100:.1f}%) - Retake image",
                    (10, h - 90), cv2.FONT_HERSHEY_SIMPLEX, 0.55, ORANGE, 2)
        cv2.putText(canvas, "Ensure leaf is clear, flat and well positioned.",
                    (10, h - 60), cv2.FONT_HERSHEY_SIMPLEX, 0.5, WHITE, 1)
    elif state == 'result' and disease:
        colour = GREEN if disease == 'Healthy' else RED
        cv2.putText(canvas, f"Disease: {disease}",
                    (10, h - 95), cv2.FONT_HERSHEY_SIMPLEX, 0.7, colour, 2)
        cv2.putText(canvas, f"Confidence: {confidence*100:.1f}%",
                    (10, h - 68), cv2.FONT_HERSHEY_SIMPLEX, 0.55, colour, 1)
        rec = RECOMMENDATIONS.get(disease, '')
        cv2.putText(canvas, rec[:58],
                    (10, h - 42), cv2.FONT_HERSHEY_SIMPLEX, 0.42, WHITE, 1)

    cv2.putText(canvas, "SPACE = New scan   |   Q = Quit",
                (10, h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.45, WHITE, 1)
    return canvas


# ─────────────────────────────────────────────
# THREADED CAMERA STREAM
# ─────────────────────────────────────────────
class CameraStream:
    def __init__(self):
        self.picam2 = Picamera2()
        config = self.picam2.create_preview_configuration(
            main={"size": (DISPLAY_W, DISPLAY_H), "format": "RGB888"}
        )
        self.picam2.configure(config)
        self.picam2.start()
        time.sleep(1)  # Warm up camera

        self.frame = None
        self.lock  = threading.Lock()
        self.running = True
        self.thread = threading.Thread(target=self._update, daemon=True)
        self.thread.start()
        print("Camera stream started.")

    def _update(self):
        while self.running:
            frame = self.picam2.capture_array()
            with self.lock:
                self.frame = frame

    def read(self):
        with self.lock:
            return self.frame.copy() if self.frame is not None else None

    def capture_high_res(self):
        """Capture a high resolution frame for inference."""
        self.picam2.stop()
        config = self.picam2.create_still_configuration(
            main={"size": (1920, 1080), "format": "RGB888"}
        )
        self.picam2.configure(config)
        self.picam2.start()
        time.sleep(0.5)
        frame = self.picam2.capture_array()
        self.picam2.stop()
        # Restart preview
        config = self.picam2.create_preview_configuration(
            main={"size": (DISPLAY_W, DISPLAY_H), "format": "RGB888"}
        )
        self.picam2.configure(config)
        self.picam2.start()
        return frame

    def stop(self):
        self.running = False
        self.thread.join()
        self.picam2.stop()


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────
def main():
    print("=" * 55)
    print("  Maize Disease Detection System")
    print("  Federal University of Technology, Minna")
    print("  5-Layer False Positive Prevention")
    print("=" * 55)

    setup_database()
    interpreter, input_details, output_details = load_model()

    # Start camera stream
    stream = CameraStream()

    cv2.namedWindow("Maize Detection", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Maize Detection", DISPLAY_W, DISPLAY_H)

    mode = 'live'
    result_state   = None
    result_disease = None
    result_conf    = None
    captured_frame = None
    scan_count     = 0

    print("System ready. Press SPACE to scan, Q to quit.")

    while True:
        if mode == 'live':
            frame = stream.read()
            if frame is not None:
                canvas = draw_viewfinder(frame.copy())
                cv2.imshow("Maize Detection", canvas)

        elif mode == 'result':
            if captured_frame is not None:
                result_canvas = draw_result_screen(
                    captured_frame.copy(),
                    result_state, result_disease, result_conf
                )
                cv2.imshow("Maize Detection", result_canvas)

        key = cv2.waitKey(1) & 0xFF  # waitKey(1) for smooth display

        if key == ord('q') or key == ord('Q'):
            break

        elif key == ord(' '):
            if mode == 'live':
                # Show processing message
                proc = np.zeros((DISPLAY_H, DISPLAY_W, 3), dtype=np.uint8)
                cv2.putText(proc, "Capturing image...",
                            (150, DISPLAY_H // 2 - 20),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, ORANGE, 2)
                cv2.putText(proc, "Please hold still",
                            (180, DISPLAY_H // 2 + 20),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, WHITE, 1)
                cv2.imshow("Maize Detection", proc)
                cv2.waitKey(1)

                # Capture current frame for inference
                frame = stream.read()
                if frame is None:
                    print("Camera read failed.")
                    mode = 'live'
                    continue

                captured_frame = frame.copy()

                # 5-Layer validation
                if not is_bright_enough(frame):
                    print("Rejected: Too dark")
                    result_state = 'dark'
                    result_disease = None
                    result_conf = None
                    mode = 'result'
                    continue

                if not has_green_content(frame):
                    print("Rejected: No green content")
                    result_state = 'no_leaf'
                    result_disease = None
                    result_conf = None
                    mode = 'result'
                    continue

                if not has_leaf_shape(frame):
                    print("Rejected: Wrong shape")
                    result_state = 'wrong_shape'
                    result_disease = None
                    result_conf = None
                    mode = 'result'
                    continue

                if not check_image_quality(frame):
                    print("Rejected: Too blurry")
                    result_state = 'blurry'
                    result_disease = None
                    result_conf = None
                    mode = 'result'
                    continue

                # Run inference
                disease, confidence = run_inference(
                    interpreter, input_details, output_details, frame
                )
                scan_count += 1

                if confidence < CONF_THRESHOLD:
                    print(f"Low confidence: {confidence*100:.1f}%")
                    result_state = 'low_conf'
                    result_disease = disease
                    result_conf = confidence
                    mode = 'result'
                else:
                    print(f"Result #{scan_count}: {disease} ({confidence*100:.1f}%)")
                    result_state = 'result'
                    result_disease = disease
                    result_conf = confidence
                    mode = 'result'
                    log_detection(disease, confidence, None)

            elif mode == 'result':
                # Return to live feed
                mode = 'live'
                result_state   = None
                result_disease = None
                result_conf    = None
                captured_frame = None

    # Cleanup
    stream.stop()
    cv2.destroyAllWindows()

    # Session summary
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute(
        "SELECT disease, COUNT(*) FROM detections GROUP BY disease ORDER BY COUNT(*) DESC"
    )
    rows = cursor.fetchall()
    conn.close()

    print("=" * 55)
    print("  Session Summary")
    print(f"  Total scans: {scan_count}")
    for disease, count in rows:
        print(f"  {disease}: {count} detection(s)")
    print("=" * 55)


if __name__ == "__main__":
    main()
