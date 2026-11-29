import os, hashlib, random
import xml.etree.ElementTree as ET
import cv2, pandas as pd, numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = os.path.join("dataset", "original", "RDD2022", "India", "train")
IMG = os.path.join(BASE, "images")
XML = os.path.join(BASE, "annotations", "xmls")
OUT = "results"
os.makedirs(OUT, exist_ok=True)

imgs = {os.path.splitext(f)[0]: f for f in os.listdir(IMG)}
xmls = {os.path.splitext(f)[0]: f for f in os.listdir(XML)}
missing_xml = set(imgs) - set(xmls)
missing_img = set(xmls) - set(imgs)

rows, sizes = [], {}
for stem, f in xmls.items():
    root = ET.parse(os.path.join(XML, f)).getroot()
    s = root.find("size")
    w, h = int(s.find("width").text), int(s.find("height").text)
    sizes[stem] = (w, h)
    for o in root.findall("object"):
        b = o.find("bndbox")
        rows.append({"image": stem, "cls": o.find("name").text,
                     "xmin": int(float(b.find("xmin").text)), "ymin": int(float(b.find("ymin").text)),
                     "xmax": int(float(b.find("xmax").text)), "ymax": int(float(b.find("ymax").text))})
df = pd.DataFrame(rows)
df.to_csv(os.path.join(OUT, "annotations_all.csv"), index=False)

# duplicates (exact copy, md5)
hashes = {}
for stem, f in imgs.items():
    hashes.setdefault(hashlib.md5(open(os.path.join(IMG, f), "rb").read()).hexdigest(), []).append(f)
dups = sum(len(v) - 1 for v in hashes.values() if len(v) > 1)

# class counts
cc = df["cls"].value_counts()
cc.to_csv(os.path.join(OUT, "class_counts.csv"))
plt.figure(figsize=(7, 4)); cc.plot(kind="bar"); plt.title("Damage category count (India)")
plt.ylabel("Objects"); plt.tight_layout(); plt.savefig(os.path.join(OUT, "01_class_counts.png"), dpi=150); plt.close()

# resolution
res = pd.Series([f"{w}x{h}" for w, h in sizes.values()]).value_counts()
res.to_csv(os.path.join(OUT, "resolutions.csv"))
plt.figure(figsize=(8, 4)); res.head(10).plot(kind="bar"); plt.title("Image resolution (top 10)")
plt.ylabel("Images"); plt.tight_layout(); plt.savefig(os.path.join(OUT, "02_resolution.png"), dpi=150); plt.close()

# brightness + blur (random 1500 images, laptop safe)
random.seed(42)
sample = random.sample(list(imgs), min(1500, len(imgs)))
br, bl = [], []
for stem in sample:
    g = cv2.imread(os.path.join(IMG, imgs[stem]), cv2.IMREAD_GRAYSCALE)
    if g is None: continue
    br.append(float(g.mean())); bl.append(float(cv2.Laplacian(g, cv2.CV_64F).var()))
pd.DataFrame({"brightness": br, "blur": bl}).to_csv(os.path.join(OUT, "quality_sample.csv"), index=False)
plt.figure(figsize=(7, 4)); plt.hist(br, bins=40); plt.title("Brightness distribution"); plt.xlabel("Mean gray"); plt.tight_layout()
plt.savefig(os.path.join(OUT, "03_brightness.png"), dpi=150); plt.close()
plt.figure(figsize=(7, 4)); plt.hist(bl, bins=40); plt.title("Blur score (Laplacian variance)"); plt.xlabel("Variance"); plt.tight_layout()
plt.savefig(os.path.join(OUT, "04_blur.png"), dpi=150); plt.close()

# sample images with boxes
pick = random.sample(list(df["image"].unique()), 6)
fig, ax = plt.subplots(2, 3, figsize=(14, 8))
for a, stem in zip(ax.ravel(), pick):
    im = cv2.imread(os.path.join(IMG, imgs[stem]))
    for _, r in df[df["image"] == stem].iterrows():
        cv2.rectangle(im, (r.xmin, r.ymin), (r.xmax, r.ymax), (0, 0, 255), 3)
        cv2.putText(im, r.cls, (r.xmin, max(r.ymin - 8, 20)), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    a.imshow(cv2.cvtColor(im, cv2.COLOR_BGR2RGB)); a.axis("off"); a.set_title(stem)
plt.tight_layout(); plt.savefig(os.path.join(OUT, "05_samples.png"), dpi=120); plt.close()

# summary
with open(os.path.join(OUT, "dataset_summary.txt"), "w") as f:
    f.write(f"Images: {len(imgs)}\nXML files: {len(xmls)}\nTotal objects: {len(df)}\n")
    f.write(f"Images without XML: {len(missing_xml)}\nXML without image: {len(missing_img)}\n")
    f.write(f"Exact duplicate images: {dups}\nImages with no damage: {len(xmls) - df['image'].nunique()}\n")
    f.write(f"\nClass counts:\n{cc.to_string()}\n\nTop resolutions:\n{res.head(5).to_string()}\n")
    f.write(f"\nBrightness mean: {np.mean(br):.1f}\nBlur mean: {np.mean(bl):.1f} (sample {len(br)})\n")
print(open(os.path.join(OUT, "dataset_summary.txt")).read())