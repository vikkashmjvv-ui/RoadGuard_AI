import os, zipfile
D = os.path.join("dataset", "yolo")
OUT = os.path.join("dataset", "parts")
os.makedirs(OUT, exist_ok=True)

def files_in(sub):
    return sorted(os.path.join(r, f) for r, _, fs in os.walk(os.path.join(D, sub)) for f in fs)

train_imgs = files_in(os.path.join("images", "train"))
half = len(train_imgs) // 2
parts = {
    "part1_train_a": train_imgs[:half],
    "part2_train_b": train_imgs[half:],
    "part3_rest": [p for p in files_in("") if p not in train_imgs],
}
for name, items in parts.items():
    with zipfile.ZipFile(os.path.join(OUT, name + ".zip"), "w", zipfile.ZIP_STORED) as z:
        for p in items:
            z.write(p, os.path.relpath(p, D).replace("\\", "/"))
    print(name, len(items), "files")