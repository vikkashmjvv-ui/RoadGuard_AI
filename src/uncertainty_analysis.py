import os, json
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from ultralytics import YOLO

D = os.path.join("dataset", "yolo")
model = YOLO(os.path.join("models", "roadguard_v1_best.pt"))
MIN_CONF, REVIEW_BELOW = 0.25, 0.5

def iou(a, b):
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    i = max(0, x2 - x1) * max(0, y2 - y1)
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i
    return i / u if u > 0 else 0

def load_gt(p):
    out = []
    if os.path.exists(p):
        for l in open(p).read().split("\n"):
            if l.strip():
                c, x, y, w, h = l.split(); x, y, w, h = map(float, (x, y, w, h))
                out.append((int(c), [x - w / 2, y - h / 2, x + w / 2, y + h / 2]))
    return out

def collect(split):
    d = os.path.join(D, "images", split)
    files = sorted(os.listdir(d)); rows, n_gt = [], 0
    for f, r in zip(files, model.predict([os.path.join(d, f) for f in files], conf=0.05, imgsz=416,
                                         device="cpu", verbose=False, stream=True, batch=8)):
        gt = load_gt(os.path.join(D, "labels", split, os.path.splitext(f)[0] + ".txt"))
        n_gt += len(gt); used = set(); b = r.boxes
        cf, xy, cl = b.conf.cpu().numpy(), b.xyxyn.cpu().numpy(), b.cls.cpu().numpy().astype(int)
        for i in np.argsort(-cf):
            best, bj = 0, -1
            for j, (c, box) in enumerate(gt):
                if j in used or c != cl[i]: continue
                v = iou(xy[i], box)
                if v > best: best, bj = v, j
            ok = best >= 0.5
            if ok: used.add(bj)
            rows.append((float(cf[i]), int(ok)))
    return pd.DataFrame(rows, columns=["conf", "ok"]), n_gt

def cal(c, T):
    c = np.clip(c, 1e-4, 1 - 1e-4)
    return 1 / (1 + np.exp(-np.log(c / (1 - c)) / T))

def nll(c, y):
    c = np.clip(c, 1e-6, 1 - 1e-6)
    return -np.mean(y * np.log(c) + (1 - y) * np.log(1 - c))

def ece(c, y, n=10):
    e, ed = 0, np.linspace(0, 1, n + 1)
    for i in range(n):
        m = (c >= ed[i]) & ((c < ed[i + 1]) if i < n - 1 else (c <= 1))
        if m.sum(): e += m.mean() * abs(y[m].mean() - c[m].mean())
    return float(e)

def rel(ax, c, y, title, n=10):
    ed = np.linspace(0, 1, n + 1); xs, ys = [], []
    for i in range(n):
        m = (c >= ed[i]) & (c <= ed[i + 1])
        if m.sum() >= 5: xs.append(c[m].mean()); ys.append(y[m].mean())
    ax.plot([0, 1], [0, 1], "--"); ax.plot(xs, ys, "o-"); ax.set_title(title)
    ax.set_xlabel("confidence"); ax.set_ylabel("actual precision")

val, _ = collect("val"); test, n_gt = collect("test")
cv, yv, ct, yt = val.conf.values, val.ok.values, test.conf.values, test.ok.values
Ts = np.arange(0.3, 5.01, 0.05)
T = float(Ts[np.argmin([nll(cal(cv, t), yv) for t in Ts])])
ctc = cal(ct, T)

rows = []
for thr in [0.1, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6]:
    s = ct >= thr; tp = int(yt[s].sum()); p = tp / max(s.sum(), 1); r = tp / n_gt
    rows.append({"conf_threshold": thr, "detections": int(s.sum()), "precision": round(p, 3),
                 "recall": round(r, 3), "f1": round(2 * p * r / max(p + r, 1e-9), 3)})
th = pd.DataFrame(rows); th.to_csv(os.path.join("results", "confidence_threshold_analysis.csv"), index=False)

shown = ct >= MIN_CONF
conf_set = shown & (ctc >= REVIEW_BELOW); rev_set = shown & (ctc < REVIEW_BELOW)
summ = {"temperature": T, "ECE_test_before": ece(ct, yt), "ECE_test_after": ece(ctc, yt),
        "NLL_test_before": float(nll(np.clip(ct, 1e-6, 1 - 1e-6), yt)), "NLL_test_after": float(nll(ctc, yt)),
        "shown_detections": int(shown.sum()),
        "confident_n": int(conf_set.sum()), "confident_precision": float(yt[conf_set].mean()) if conf_set.sum() else None,
        "review_n": int(rev_set.sum()), "review_precision": float(yt[rev_set].mean()) if rev_set.sum() else None}
json.dump(summ, open(os.path.join("results", "uncertainty_results.json"), "w"), indent=2)
json.dump({"temperature": T, "min_conf": MIN_CONF, "review_below": REVIEW_BELOW},
          open(os.path.join("models", "uncertainty.json"), "w"), indent=2)

fig, ax = plt.subplots(1, 2, figsize=(10, 4.5))
rel(ax[0], ct, yt, "Before calibration (test)"); rel(ax[1], ctc, yt, f"After temperature scaling T={T:.2f}")
plt.tight_layout(); plt.savefig(os.path.join("results", "07_reliability.png"), dpi=150)
print(th.to_string(index=False)); print(json.dumps(summ, indent=2))