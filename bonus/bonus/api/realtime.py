"""Live webcam predictions:  python api/realtime.py [ModelName]   (press q to quit)"""
import sys

import cv2

import inference

name = sys.argv[1] if len(sys.argv) > 1 else inference.DEFAULT_MODEL
model = inference.load_model(name)
cam = cv2.VideoCapture(0)
if not cam.isOpened():
    sys.exit("Could not open the webcam")

while True:
    ok, frame = cam.read()
    if not ok:
        break
    preds = inference.top3(model, name, frame)
    # The model only sees the center square, so draw it
    h, w = frame.shape[:2]
    s = min(h, w)
    cv2.rectangle(frame, ((w - s) // 2, (h - s) // 2), ((w + s) // 2 - 1, (h + s) // 2 - 1), (0, 255, 0), 2)
    for i, p in enumerate(preds):
        text = f'{p["class"]}: {p["confidence"]:.0%}'
        for color, thick in (((0, 0, 0), 4), ((255, 255, 255), 2)):
            cv2.putText(frame, text, (10, 30 + 30 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, thick)
    cv2.imshow("Food Recognition (q to quit)", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cam.release()
cv2.destroyAllWindows()
