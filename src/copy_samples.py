import os, shutil
L = os.path.join("dataset", "yolo", "labels", "test")
I = os.path.join("dataset", "yolo", "images", "test")
OUT = os.path.join(os.path.expanduser("~"), "Downloads", "roadguard_test_images")
os.makedirs(OUT, exist_ok=True)
names = {0: "D00_longitudinal", 1: "D10_transverse", 2: "D20_alligator", 3: "D40_pothole"}
want = {0: 3, 1: 1, 2: 3, 3: 3}
got = {0: 0, 1: 0, 2: 0, 3: 0}
used = set()
for f in sorted(os.listdir(L)):
    cls = {int(l.split()[0]) for l in open(os.path.join(L, f)) if l.strip()}
    for c in cls:
        if got[c] < want[c] and f not in used:
            stem = os.path.splitext(f)[0]
            src = next((os.path.join(I, stem + e) for e in (".jpg", ".jpeg", ".png") if os.path.exists(os.path.join(I, stem + e))), None)
            if src:
                shutil.copy(src, os.path.join(OUT, f"{names[c]}_{stem}.jpg"))
                got[c] += 1
                used.add(f)
print(got)
print("Saved in:", OUT)