import os, shutil, cv2, pandas as pd
from ultralytics import YOLO
from quality_check import check_quality

SRC = os.path.join("dataset", "yolo"); OUT = os.path.join("dataset", "eval")
model = YOLO(os.path.join("models", "roadguard_v1_best.pt"))
conds = {"clean": lambda i: i,
         "blurred": lambda i: cv2.GaussianBlur(i, (31, 31), 8),
         "dark": lambda i: cv2.convertScaleAbs(i, alpha=0.3, beta=0)}
names = "".join(f"  {i}: {c}\n" for i, c in enumerate(["D00", "D10", "D20", "D40"]))
rows = []
for cond, fn in conds.items():
    for sub in ("all", "acc"):
        for k in ("images", "labels"):
            os.makedirs(os.path.join(OUT, f"{cond}_{sub}", k), exist_ok=True)
    for f in sorted(os.listdir(os.path.join(SRC, "images", "test"))):
        stem = os.path.splitext(f)[0]
        im = fn(cv2.imread(os.path.join(SRC, "images", "test", f)))
        lab = os.path.join(SRC, "labels", "test", stem + ".txt")
        subs = ["all"] + (["acc"] if check_quality(im)["ok"] else [])
        for sub in subs:
            cv2.imwrite(os.path.join(OUT, f"{cond}_{sub}", "images", stem + ".jpg"), im)
            if os.path.exists(lab):
                shutil.copy(lab, os.path.join(OUT, f"{cond}_{sub}", "labels", stem + ".txt"))
    for sub, exp in (("all", "A: original YOLOv8"), ("acc", "B: + quality gate")):
        d = os.path.join(OUT, f"{cond}_{sub}"); n = len(os.listdir(os.path.join(d, "images")))
        if n < 20:
            rows.append({"condition": cond, "experiment": exp, "images": n}); continue
        open(os.path.join(d, "data.yaml"), "w").write(f"path: {os.path.abspath(d)}\ntrain: images\nval: images\nnames:\n{names}")
        r = model.val(data=os.path.join(d, "data.yaml"), imgsz=416, batch=8, device="cpu",
                      verbose=False, plots=False, project="results", name="eval_tmp", exist_ok=True)
        p, rc = float(r.box.mp), float(r.box.mr)
        rows.append({"condition": cond, "experiment": exp, "images": n, "precision": round(p, 3),
                     "recall": round(rc, 3), "f1": round(2 * p * rc / max(p + rc, 1e-9), 3),
                     "mAP50": round(float(r.box.map50), 3), "mAP50_95": round(float(r.box.map), 3),
                     "inference_ms": round(r.speed["inference"], 1)})
df = pd.DataFrame(rows); df.to_csv(os.path.join("results", "experiments.csv"), index=False)
print(df.to_string(index=False))