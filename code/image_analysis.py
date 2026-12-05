import time, json, os, glob
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, roc_auc_score, confusion_matrix
import torch, torch.nn as nn, torch.nn.functional as F
torch.set_num_threads(os.cpu_count())

OUT = "/home/claude/t/fig"; BASE = "/mnt/user-data/uploads/DL Project"
INK, MUTED, GRID = "#1F2937", "#6B7280", "#E5E7EB"
C1, C2, C3, C4 = "#0F4C81", "#E07A5F", "#81B29A", "#F2CC8F"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 12, "axes.edgecolor": GRID,
                     "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": GRID, "axes.axisbelow": True, "axes.titleweight": "bold",
                     "axes.titlesize": 14, "axes.titlecolor": INK})
def save(n): plt.tight_layout(); plt.savefig(f"{OUT}/{n}.png", dpi=200); plt.close()

m = pd.read_csv(f"{BASE}/final_data/image_product_manifest.csv", dtype={"article_id": str})
m["article_id"] = m["article_id"].str.zfill(10)
X = np.concatenate([np.load(f"{BASE}/.work/shard_{i}.npy") for i in range(6)])
assert len(X) == len(m)
classes = sorted(m["label"].unique()); cidx = {c: i for i, c in enumerate(classes)}
y = m["label"].map(cidx).values
stats = {"n_images": int(len(m)), "n_classes": len(classes), "classes": classes,
         "class_counts": m["label"].value_counts().to_dict(),
         "desc_missing": float(m["detail_desc"].isna().mean())}

# --- EDA: class distribution
vc = m["label"].value_counts().sort_values()
fig, ax = plt.subplots(figsize=(7, 4.4))
ax.barh(vc.index, vc.values, color=C1); ax.set_xlabel("Product images")
for i, v in enumerate(vc.values): ax.text(v + 40, i, f"{v:,}", va="center", color=INK, fontsize=10)
ax.set_title("9 product groups, near-balanced sample"); ax.grid(axis="y", visible=False); ax.set_xlim(0, 3500)
save("img_classes")

# --- sample grid from full-res staged images
files = sorted(glob.glob(f"{BASE}/final_data/images_sample/*.jpg"))
lab = m.set_index("article_id")["label"]
fig, axes = plt.subplots(1, len(files), figsize=(2.0 * len(files), 3.4))
for ax, f in zip(axes, files):
    a = os.path.basename(f)[:-4]; ax.imshow(Image.open(f)); ax.axis("off")
    ax.set_title(lab[a].replace("Garment ", ""), fontsize=10, color=INK, fontweight="normal")
plt.tight_layout(); plt.savefig(f"{OUT}/img_grid.png", dpi=200); plt.close()

# --- sales concentration (links images to transactions)
u = m["units_sold_2020"]
stats["pct_zero_sales"] = float((u == 0).mean()); stats["median_units"] = float(u.median())

# --- split
idx = np.arange(len(y))
tr, te = train_test_split(idx, test_size=0.2, stratify=y, random_state=42)
stats["n_train"], stats["n_test"] = len(tr), len(te)
results = []
def record(name, proba, secs):
    pred = proba.argmax(1)
    p, r, f, _ = precision_recall_fscore_support(y[te], pred, average="macro", zero_division=0)
    results.append({"Model": name, "Accuracy": accuracy_score(y[te], pred), "Precision": p, "Recall": r,
                    "F1": f, "AUC": roc_auc_score(y[te], proba, multi_class="ovr"), "Train time (s)": secs})
    return pred

# --- hand-crafted features for classic ML
def feats(imgs):
    imgs = imgs.astype(np.float32) / 255.0
    out = []
    for ch in range(3):  # colour histograms
        out.append(np.stack([np.histogram(im[..., ch], bins=16, range=(0, 1))[0] for im in imgs]) / (64 * 64))
    g = imgs.mean(3)
    small = g.reshape(len(g), 16, 4, 16, 4).mean((2, 4)).reshape(len(g), -1)  # 16x16 thumbnail (shape/silhouette)
    gx, gy = np.gradient(g, axis=2), np.gradient(g, axis=1)
    mag, ang = np.hypot(gx, gy), (np.arctan2(gy, gx) % np.pi)
    hog = []
    for cy in range(4):
        for cx in range(4):
            sl = (slice(None), slice(cy * 16, cy * 16 + 16), slice(cx * 16, cx * 16 + 16))
            a, w = ang[sl].reshape(len(g), -1), mag[sl].reshape(len(g), -1)
            b = np.minimum((a / np.pi * 9).astype(int), 8)
            hog.append(np.stack([np.bincount(b[i], w[i], minlength=9) for i in range(len(g))]))
    hog = np.concatenate(hog, 1); hog /= hog.sum(1, keepdims=True) + 1e-6
    fill = (g < 0.95).mean((1, 2))[:, None]                       # how much of the frame the product fills
    return np.concatenate(out + [small, hog, fill], 1)
t = time.time(); Fx = feats(X); stats["feat_secs"] = time.time() - t; stats["n_hand_features"] = Fx.shape[1]
for name, mdl in {"Decision Tree": DecisionTreeClassifier(max_depth=14, min_samples_leaf=10, random_state=42),
                  "Random Forest": RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=42),
                  "Gradient Boosted Trees": HistGradientBoostingClassifier(max_iter=200, learning_rate=0.1, random_state=42)}.items():
    t = time.time(); mdl.fit(Fx[tr], y[tr]); s = time.time() - t
    record(name, mdl.predict_proba(Fx[te]), s); print(name, results[-1])

# --- CNN in PyTorch
torch.manual_seed(42)
Xt = torch.tensor(X, dtype=torch.float32).permute(0, 3, 1, 2) / 255.0
mean, std = Xt[tr].mean((0, 2, 3), keepdim=True), Xt[tr].std((0, 2, 3), keepdim=True)
Xt = (Xt - mean) / std; yt = torch.tensor(y)
class CNN(nn.Module):
    def __init__(s, k):
        super().__init__()
        def blk(i, o): return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(),
                                            nn.Conv2d(o, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(), nn.MaxPool2d(2))
        s.f = nn.Sequential(blk(3, 32), blk(32, 64), blk(64, 128))
        s.h = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.3), nn.Linear(128, k))
    def forward(s, x): return s.h(s.f(x))
net = CNN(len(classes)); EP = 12
opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-4)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=3e-3, total_steps=EP * int(np.ceil(len(tr) / 128)))
trt = torch.tensor(tr); hist = []
t = time.time()
for ep in range(EP):
    net.train(); perm = trt[torch.randperm(len(trt))]; tl = 0
    for i in range(0, len(perm), 128):
        b = perm[i:i + 128]; xb = Xt[b]
        if True:  # light augmentation: horizontal flip
            flip = torch.rand(len(b)) < 0.5; xb = xb.clone(); xb[flip] = xb[flip].flip(3)
        opt.zero_grad(); l = F.cross_entropy(net(xb), yt[b], label_smoothing=0.05); l.backward(); opt.step(); sched.step()
        tl += l.item() * len(b)
    net.eval()
    with torch.no_grad(): pv = torch.cat([F.softmax(net(Xt[te[i:i + 512]]), 1) for i in range(0, len(te), 512)]).numpy()
    hist.append((ep + 1, tl / len(tr), accuracy_score(y[te], pv.argmax(1))))
    print("epoch", hist[-1], round(time.time() - t))
cnn_pred = record("CNN (PyTorch)", pv, time.time() - t)
stats["cnn_history"] = hist

res = pd.DataFrame(results).round(3); res.to_csv(f"{OUT}/image_results.csv", index=False); print(res.to_string(index=False))

cols = {"Decision Tree": C4, "Random Forest": C3, "Gradient Boosted Trees": C1, "CNN (PyTorch)": C2}
fig, ax = plt.subplots(figsize=(7.5, 4.2))
mets = ["Accuracy", "Precision", "Recall", "F1"]; w = 0.2
for i, n in enumerate(res.Model):
    ax.bar(np.arange(4) + (i - 1.5) * w, res.loc[res.Model == n, mets].values[0], w, color=cols[n], label=n)
ax.set_xticks(np.arange(4)); ax.set_xticklabels(["Accuracy", "Precision (macro)", "Recall (macro)", "F1 (macro)"])
ax.set_ylim(0, 1); ax.legend(frameon=False, fontsize=10, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.15))
ax.grid(axis="x", visible=False); save("img_model_compare")

cm = confusion_matrix(y[te], cnn_pred, normalize="true")
short = [c.replace("Garment ", "").replace(" & ", "/") for c in classes]
fig, ax = plt.subplots(figsize=(6.4, 5.4)); ax.imshow(cm, cmap="Blues", vmin=0, vmax=1); ax.grid(False)
for (i, j), v in np.ndenumerate(cm):
    if v >= 0.02: ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8, color="white" if v > 0.5 else INK)
ax.set_xticks(range(len(short))); ax.set_xticklabels(short, rotation=45, ha="right", fontsize=9)
ax.set_yticks(range(len(short))); ax.set_yticklabels(short, fontsize=9)
ax.set_xlabel("Predicted"); ax.set_ylabel("Actual"); ax.set_title("CNN confusion matrix (row-normalised)")
save("img_cm")
stats["cnn_per_class_recall"] = {c: round(float(cm[i, i]), 3) for i, c in enumerate(classes)}

ep, l, a = zip(*hist)
fig, ax = plt.subplots(figsize=(6, 3.8)); ax.plot(ep, a, color=C2, lw=2.5, marker="o")
ax.set_xlabel("Epoch"); ax.set_ylabel("Test accuracy"); ax.set_title("CNN learning curve"); ax.set_ylim(0, 1)
save("img_curve")
json.dump(stats, open(f"{OUT}/image_stats.json", "w"), indent=1, default=str)
print(json.dumps({k: v for k, v in stats.items() if k != "cnn_history"}, indent=1, default=str))
