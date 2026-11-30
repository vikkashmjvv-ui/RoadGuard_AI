import os, json, random
import cv2, numpy as np, pandas as pd

TH_FILE = os.path.join("models", "quality_thresholds.json")

def build_thresholds():
    d = pd.read_csv(os.path.join("results", "quality_sample.csv"))
    th = {"blur_min": float(d["blur"].quantile(0.05)),
          "dark_max": float(d["brightness"].quantile(0.02)),
          "bright_min": float(d["brightness"].quantile(0.98)),
          "contrast_min": 15.0, "min_side": 320}
    json.dump(th, open(TH_FILE, "w"), indent=2)
    return th

def check_quality(img, th=None):
    th = th or json.load(open(TH_FILE))
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blur = float(cv2.Laplacian(g, cv2.CV_64F).var())
    br, ct = float(g.mean()), float(g.std())
    issues = []
    if min(g.shape) < th["min_side"]: issues.append("low resolution")
    if blur < th["blur_min"]: issues.append("blurred")
    if br < th["dark_max"]: issues.append("too dark")
    if br > th["bright_min"]: issues.append("too bright")
    if ct < th["contrast_min"]: issues.append("low contrast")
    ok = not issues
    msg = "Image quality is acceptable. Starting damage detection." if ok else \
          "Image quality is poor (" + ", ".join(issues) + "). Please capture another image."
    return {"ok": ok, "blur": blur, "brightness": br, "contrast": ct, "issues": issues, "message": msg}

if __name__ == "__main__":
    th = build_thresholds()
    print("Thresholds:", th)
    D = os.path.join("dataset", "yolo", "images", "test")
    files = random.Random(7).sample(sorted(os.listdir(D)), 100)
    kinds = {"clear": lambda i: i,
             "blurred": lambda i: cv2.GaussianBlur(i, (31, 31), 8),
             "dark": lambda i: cv2.convertScaleAbs(i, alpha=0.3, beta=0),
             "bright": lambda i: cv2.convertScaleAbs(i, alpha=1.0, beta=110)}
    rows = []
    for k, fn in kinds.items():
        flagged = 0
        for f in files:
            im = cv2.imread(os.path.join(D, f))
            if not check_quality(fn(im), th)["ok"]: flagged += 1
        rows.append({"image_type": k, "images": len(files), "flagged_poor": flagged, "percent": flagged})
        print(f"{k}: {flagged}/{len(files)} flagged as poor")
    pd.DataFrame(rows).to_csv(os.path.join("results", "quality_test.csv"), index=False)