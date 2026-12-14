import glob, os
from ultralytics import YOLO
fs = [f for e in ("jpg", "jpeg", "png", "webp") for f in glob.glob(os.path.expanduser("~/Downloads/*." + e))]
f = max(fs, key=os.path.getmtime)
print("USING:", f)
m = YOLO("models/roadguard_v3_best.pt")
for s in (416, 640, 960):
    r = m.predict(f, conf=0.05, imgsz=s, device="cpu", verbose=False)[0]
    print(s, [(int(c), round(float(p), 2)) for c, p in zip(r.boxes.cls, r.boxes.conf)])