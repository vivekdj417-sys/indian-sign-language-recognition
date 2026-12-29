"""python main.py video.mp4   (no file name = webcam)
Keys: n = numbers, l = letters, q = quit"""
import sys
import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from tensorflow import keras

CLASSES = list("0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ")
model = keras.models.load_model("resnet50_v2.keras")
detector = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
    base_options=python.BaseOptions(model_asset_path="hand_landmarker.task"), num_hands=2,
    min_hand_detection_confidence=0.3))         

def crop_hands(frame):
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
    if not result.hand_landmarks:
        return None
    h, w = frame.shape[:2]
    xs = [p.x * w for hand in result.hand_landmarks for p in hand]
    ys = [p.y * h for hand in result.hand_landmarks for p in hand]
    cx, cy = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2
    half = max(max(xs) - min(xs), max(ys) - min(ys)) * 0.7
    crop = rgb[max(int(cy - half), 0):int(cy + half), max(int(cx - half), 0):int(cx + half)]
    crop = crop.copy()
    cv2.rectangle(frame, (int(cx - half), int(cy - half)),
                  (int(cx + half), int(cy + half)), (0, 255, 0), 2)
    return crop if crop.size else None

cap = cv2.VideoCapture(sys.argv[1] if len(sys.argv) > 1 else 0)
text, last, count, empty = "", None, 0, 0
mode = "letters"
out = None
while True:
    if len(sys.argv) > 1:
        cap.grab()                                    
    ok, frame = cap.read()
    if not ok:
        break
    crop = crop_hands(frame)
    label = None
    status = "no hand"
    empty = empty + 1 if crop is None else 0
    if empty == 10 and text and not text.endswith(" "):
        text += " "                                    
    if crop is not None:
        img = cv2.resize(crop, (224, 224)).astype(np.float32)   
        probs = model(img[None], training=False).numpy()[0]
        allowed = np.array([c.isalpha() == (mode == "letters") for c in CLASSES])
        probs = probs * allowed                       
        probs = probs / probs.sum()
        status = f"{CLASSES[probs.argmax()]}  {probs.max():.2f}"
        if probs.max() > 0.7:
            label = CLASSES[probs.argmax()]

    count = count + 1 if label == last else 1
    last = label
    if label and count == 3:                           
        text += label

    cv2.putText(frame, text, (20, 40), 0, 1, (0, 255, 0), 2)
    cv2.putText(frame, mode, (20, 120), 0, 1, (255, 0, 0), 2)
    cv2.putText(frame, status, (20, 80), 0, 1, (0, 0, 255), 2)
    if len(sys.argv) > 1:                              
        if out is None:
            out = cv2.VideoWriter("output.mp4", cv2.VideoWriter_fourcc(*"mp4v"), 10,
                                  (frame.shape[1], frame.shape[0]))
        out.write(frame)
    cv2.imshow("sign", frame)
    key = cv2.waitKey(1) & 0xFF
    if key == ord("q"):
        break
    if key in (ord("n"), ord("N")):
        mode = "numbers"
    if key in (ord("l"), ord("L")):
        mode = "letters"
cap.release()
if out is not None:
    out.release()
    print("Saved output.mp4")
cv2.destroyAllWindows()
print("Sentence:", text.strip())