import os, random, cv2
D = os.path.join("dataset", "yolo")
names = ["D00", "D10", "D20", "D40"]
files = [f for f in os.listdir(os.path.join(D, "labels", "train")) if os.path.getsize(os.path.join(D, "labels", "train", f)) > 0]
random.seed(1)
os.makedirs("results", exist_ok=True)
tiles = []
for f in random.sample(files, 6):
    stem = os.path.splitext(f)[0]
    p = next(os.path.join(D, "images", "train", stem + e) for e in (".jpg", ".jpeg", ".png") if os.path.exists(os.path.join(D, "images", "train", stem + e)))
    im = cv2.imread(p); H, W = im.shape[:2]
    for line in open(os.path.join(D, "labels", "train", f)).read().split("\n"):
        if not line.strip(): continue
        c, xc, yc, w, h = line.split(); xc, yc, w, h = float(xc) * W, float(yc) * H, float(w) * W, float(h) * H
        cv2.rectangle(im, (int(xc - w / 2), int(yc - h / 2)), (int(xc + w / 2), int(yc + h / 2)), (0, 0, 255), 3)
        cv2.putText(im, names[int(c)], (int(xc - w / 2), max(int(yc - h / 2) - 8, 20)), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    tiles.append(cv2.resize(im, (480, 480)))
grid = cv2.vconcat([cv2.hconcat(tiles[:3]), cv2.hconcat(tiles[3:])])
cv2.imwrite(os.path.join("results", "06_yolo_label_check.jpg"), grid)
print("saved results/06_yolo_label_check.jpg")