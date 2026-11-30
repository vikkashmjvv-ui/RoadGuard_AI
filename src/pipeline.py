import os, json, glob
import cv2, numpy as np
from ultralytics import YOLO
from quality_check import check_quality

NAMES = {0: "Longitudinal Crack", 1: "Transverse Crack", 2: "Alligator Crack", 3: "Pothole"}
UC = json.load(open(os.path.join("models", "uncertainty.json")))
_model = None

def get_model():
    global _model
    if _model is None:
        _model = YOLO(os.path.join("models", "roadguard_v1_best.pt"))
    return _model

def calibrate(c, T):
    c = np.clip(c, 1e-4, 1 - 1e-4)
    return float(1 / (1 + np.exp(-np.log(c / (1 - c)) / T)))

def analyze(img):
    q = check_quality(img)
    out = {"quality": q, "detections": [], "annotated": img.copy()}
    if not q["ok"]:
        out["status"] = "Retake image: " + q["message"]
        return out
    r = get_model().predict(img, conf=UC["min_conf"], imgsz=416, device="cpu", verbose=False)[0]
    ann = img.copy()
    for b in r.boxes:
        raw = float(b.conf[0]); cal = calibrate(raw, UC["temperature"])
        c = int(b.cls[0]); x1, y1, x2, y2 = map(int, b.xyxy[0].tolist())
        review = cal < UC["review_below"]
        out["detections"].append({"class": NAMES[c], "confidence": round(raw, 3),
                                  "calibrated": round(cal, 3), "box": [x1, y1, x2, y2],
                                  "status": "Review recommended" if review else "Confident"})
        col = (0, 165, 255) if review else (0, 200, 0)
        cv2.rectangle(ann, (x1, y1), (x2, y2), col, 2)
        cv2.putText(ann, f"{NAMES[c]} {raw:.2f}", (x1, max(y1 - 6, 15)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 2)
    out["annotated"] = ann
    if not out["detections"]:
        out["status"] = "No road damage detected"
    elif any(d["status"] != "Confident" for d in out["detections"]):
        out["status"] = "Damage detected. Review recommended for some detections"
    else:
        out["status"] = "Damage detected with confident predictions"
    return out

if __name__ == "__main__":
    D = os.path.join("dataset", "yolo")
    lab = [f for f in sorted(os.listdir(os.path.join(D, "labels", "test")))
           if os.path.getsize(os.path.join(D, "labels", "test", f)) > 0][0]
    p = glob.glob(os.path.join(D, "images", "test", os.path.splitext(lab)[0] + ".*"))[0]
    im = cv2.imread(p)
    for tag, x in (("clear", im), ("blurred", cv2.GaussianBlur(im, (31, 31), 8))):
        res = analyze(x)
        cv2.imwrite(os.path.join("results", f"08_pipeline_{tag}.jpg"), res["annotated"])
        print(tag, "->", res["status"])
        for d in res["detections"]: print("   ", d)