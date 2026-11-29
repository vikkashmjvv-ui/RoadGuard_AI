import os, random, shutil
import xml.etree.ElementTree as ET

BASE = os.path.join("dataset", "original", "RDD2022", "India", "train")
IMG = os.path.join(BASE, "images")
XML = os.path.join(BASE, "annotations", "xmls")
OUT = os.path.join("dataset", "yolo")
CLASSES = ["D00", "D10", "D20", "D40"]
CID = {c: i for i, c in enumerate(CLASSES)}

stems = sorted(os.path.splitext(f)[0] for f in os.listdir(XML))
random.seed(42)
random.shuffle(stems)
n = len(stems)
splits = {"train": stems[:int(.70 * n)],
          "val": stems[int(.70 * n):int(.85 * n)],
          "test": stems[int(.85 * n):]}

for sp in splits:
    os.makedirs(os.path.join(OUT, "images", sp), exist_ok=True)
    os.makedirs(os.path.join(OUT, "labels", sp), exist_ok=True)

stats = {sp: {c: 0 for c in CLASSES} for sp in splits}
for sp, items in splits.items():
    for stem in items:
        root = ET.parse(os.path.join(XML, stem + ".xml")).getroot()
        s = root.find("size")
        W, H = int(s.find("width").text), int(s.find("height").text)
        lines = []
        for o in root.findall("object"):
            name = o.find("name").text
            if name not in CID:
                continue
            b = o.find("bndbox")
            x1 = max(0, float(b.find("xmin").text)); y1 = max(0, float(b.find("ymin").text))
            x2 = min(W, float(b.find("xmax").text)); y2 = min(H, float(b.find("ymax").text))
            if x2 <= x1 or y2 <= y1:
                continue
            xc, yc = (x1 + x2) / 2 / W, (y1 + y2) / 2 / H
            w, h = (x2 - x1) / W, (y2 - y1) / H
            lines.append(f"{CID[name]} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}")
            stats[sp][name] += 1
        src_img = next(os.path.join(IMG, stem + e) for e in (".jpg", ".jpeg", ".png") if os.path.exists(os.path.join(IMG, stem + e)))
        shutil.copy2(src_img, os.path.join(OUT, "images", sp, os.path.basename(src_img)))
        with open(os.path.join(OUT, "labels", sp, stem + ".txt"), "w") as f:
            f.write("\n".join(lines))

yaml = f"path: {os.path.abspath(OUT)}\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n"
yaml += "".join(f"  {i}: {c}\n" for i, c in enumerate(CLASSES))
open(os.path.join(OUT, "data.yaml"), "w").write(yaml)

with open(os.path.join("results", "split_summary.txt"), "w") as f:
    for sp, items in splits.items():
        f.write(f"{sp}: {len(items)} images, objects {stats[sp]}\n")
print(open(os.path.join("results", "split_summary.txt")).read())