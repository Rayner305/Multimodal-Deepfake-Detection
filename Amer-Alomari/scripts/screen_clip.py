"""Find a short pilot window with a consistently detectable speaking face."""

import json
import sys

import cv2

path, duration = sys.argv[1], float(sys.argv[2])
detector = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
capture = cv2.VideoCapture(path)
best = {"coverage": 0, "source_start_seconds": 0}
for center in (duration / 2, duration / 3, 2 * duration / 3):
    start = max(0, min(duration - 8, center - 4))
    visible = 0
    for step in range(40):
        capture.set(cv2.CAP_PROP_POS_MSEC, (start + step / 5) * 1000)
        success, frame = capture.read()
        if success:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            visible += len(detector.detectMultiScale(gray, 1.1, 5, minSize=(20, 20))) > 0
    coverage = visible / 40
    if coverage > best["coverage"]:
        best = {"coverage": coverage, "source_start_seconds": start}
    if coverage >= 0.9:
        break
capture.release()
print(json.dumps(best))

