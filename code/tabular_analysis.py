import time, json, os
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, roc_curve, confusion_matrix)
import torch, torch.nn as nn

OUT = "/home/claude/t/fig"; os.makedirs(OUT, exist_ok=True)
INK, MUTED, GRID = "#1F2937", "#6B7280", "#E5E7EB"
C1, C2, C3, C4, C5 = "#0F4C81", "#E07A5F", "#81B29A", "#F2CC8F", "#3D405B"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 12, "axes.edgecolor": GRID,
                     "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
                     "axes.titleweight": "bold", "axes.titlesize": 14, "axes.titlecolor": INK})

df = pd.read_csv("/mnt/user-data/uploads/DL Project/final_data/tabular_customer_churn_100k.csv")
y = df["buys_again_30d"].values
stats = {"n_rows": len(df), "n_cols": df.shape[1], "pos_rate": float(y.mean()),
         "missing_age": float(df["age"].isna().mean())}

# ---------- EDA charts ----------
def save(name): plt.tight_layout(); plt.savefig(f"{OUT}/{name}.png", dpi=200); plt.close()

# 1 repurchase rate by recency bucket
b = pd.cut(df["recency_days"], [-1, 7, 14, 30, 60, 90, 120, 182], labels=["0-7", "8-14", "15-30", "31-60", "61-90", "91-120", "121-182"])
r = df.groupby(b, observed=True)["buys_again_30d"].mean() * 100
fig, ax = plt.subplots(figsize=(7, 4.2))
ax.bar(r.index.astype(str), r.values, color=C1, width=0.65)
for i, v in enumerate(r.values): ax.text(i, v + 1, f"{v:.0f}%", ha="center", color=INK, fontsize=11)
ax.set_xlabel("Days since last purchase"); ax.set_ylabel("Bought again in next 30 days (%)")
ax.set_title("Recent buyers come back; lapsed buyers rarely do"); ax.grid(axis="x", visible=False)
save("eda_recency"); stats["rate_recency"] = {k: round(float(v), 1) for k, v in r.items()}

# 2 repurchase rate by number of shopping visits
fb = pd.cut(df["n_visits"], [0, 1, 2, 3, 5, 10, 1000], labels=["1", "2", "3", "4-5", "6-10", "11+"])
f = df.groupby(fb, observed=True)["buys_again_30d"].mean() * 100
fig, ax = plt.subplots(figsize=(7, 4.2))
ax.bar(f.index.astype(str), f.values, color=C1, width=0.65)
for i, v in enumerate(f.values): ax.text(i, v + 1, f"{v:.0f}%", ha="center", color=INK, fontsize=11)
ax.set_xlabel("Shopping visits in the previous 26 weeks"); ax.set_ylabel("Bought again in next 30 days (%)")
ax.set_title("Frequent shoppers are far more likely to return"); ax.grid(axis="x", visible=False)
save("eda_frequency"); stats["rate_visits"] = {k: round(float(v), 1) for k, v in f.items()}

# 3 age distribution by target
fig, ax = plt.subplots(figsize=(7, 4.2))
bins = np.arange(16, 81, 2)
ax.hist(df.loc[y == 0, "age"].dropna(), bins=bins, color=MUTED, alpha=0.55, density=True, label="Did not return")
ax.hist(df.loc[y == 1, "age"].dropna(), bins=bins, color=C2, alpha=0.75, density=True, label="Returned")
ax.set_xlabel("Customer age"); ax.set_ylabel("Share of customers"); ax.legend(frameon=False)
ax.set_title("Two age clusters: early 20s and around 50")
save("eda_age")

# 4 online share
ob = pd.cut(df["pct_online"], [-0.01, 0.0, 0.5, 0.99, 1.0], labels=["Store only", "Mostly store", "Mostly online", "Online only"])
o = df.groupby(ob, observed=True)["buys_again_30d"].mean() * 100
stats["rate_channel"] = {k: round(float(v), 1) for k, v in o.items()}
stats["channel_share"] = {k: round(float(v), 1) for k, v in (ob.value_counts(normalize=True) * 100).items()}

# ---------- Modelling ----------
X = df.drop(columns=["customer_id", "buys_again_30d"])
X = pd.get_dummies(X, columns=["club_member_status", "fashion_news_frequency", "favourite_product_group"], dtype=float)
X["age"] = X["age"].fillna(X["age"].median())
X["avg_days_between_visits"] = X["avg_days_between_visits"].fillna(X["first_purchase_days"].max())
X = X.fillna(0)
Xtr, Xte, ytr, yte = train_test_split(X.values, y, test_size=0.2, stratify=y, random_state=42)
stats["n_features"] = X.shape[1]; stats["n_train"] = len(ytr); stats["n_test"] = len(yte)

results, rocs = [], {}
def evaluate(name, proba, secs):
    pred = (proba >= 0.5).astype(int)
    m = {"Model": name, "Accuracy": accuracy_score(yte, pred), "Precision": precision_score(yte, pred, zero_division=0),
         "Recall": recall_score(yte, pred), "F1": f1_score(yte, pred), "AUC": roc_auc_score(yte, proba),
         "Train time (s)": secs}
    results.append(m); rocs[name] = roc_curve(yte, proba)
    return pred

models = {
    "Logistic Regression": LogisticRegression(max_iter=2000, class_weight="balanced"),
    "Decision Tree": DecisionTreeClassifier(max_depth=8, min_samples_leaf=50, class_weight="balanced", random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=300, max_depth=14, min_samples_leaf=20, class_weight="balanced",
                                            n_jobs=-1, random_state=42),
    "Gradient Boosted Trees": HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, class_weight="balanced",
                                                             random_state=42),
}
sc = StandardScaler().fit(Xtr); Xtr_s, Xte_s = sc.transform(Xtr), sc.transform(Xte)
preds = {}
for name, m in models.items():
    t = time.time(); m.fit(Xtr_s if name.startswith("Logistic") else Xtr, ytr); secs = time.time() - t
    proba = m.predict_proba(Xte_s if name.startswith("Logistic") else Xte)[:, 1]
    preds[name] = evaluate(name, proba, secs)

# PyTorch feed-forward network
torch.manual_seed(42)
class MLP(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d, 128), nn.BatchNorm1d(128), nn.ReLU(), nn.Dropout(0.3),
                                 nn.Linear(128, 64), nn.BatchNorm1d(64), nn.ReLU(), nn.Dropout(0.3),
                                 nn.Linear(64, 1))
    def forward(self, x): return self.net(x).squeeze(1)
Xt = torch.tensor(Xtr_s, dtype=torch.float32); yt = torch.tensor(ytr, dtype=torch.float32)
Xv = torch.tensor(Xte_s, dtype=torch.float32)
net = MLP(Xt.shape[1]); opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-5)
lossf = nn.BCEWithLogitsLoss(pos_weight=torch.tensor((1 - ytr.mean()) / ytr.mean()))
hist = []
t = time.time()
for ep in range(20):
    net.train(); perm = torch.randperm(len(Xt))
    for i in range(0, len(Xt), 512):
        idx = perm[i:i + 512]; opt.zero_grad(); l = lossf(net(Xt[idx]), yt[idx]); l.backward(); opt.step()
    net.eval()
    with torch.no_grad():
        p = torch.sigmoid(net(Xv)).numpy()
        hist.append((ep + 1, float(lossf(net(Xt), yt)), roc_auc_score(yte, p)))
secs = time.time() - t
preds["Neural Network (PyTorch MLP)"] = evaluate("Neural Network (PyTorch MLP)", p, secs)
stats["mlp_history"] = hist

res = pd.DataFrame(results).round(3)
res.to_csv(f"{OUT}/tabular_results.csv", index=False)
print(res.to_string(index=False))

# ROC chart
fig, ax = plt.subplots(figsize=(6.2, 5))
cols = {"Logistic Regression": MUTED, "Decision Tree": C4, "Random Forest": C3,
        "Gradient Boosted Trees": C1, "Neural Network (PyTorch MLP)": C2}
for n, (fpr, tpr, _) in rocs.items():
    auc = res.loc[res.Model == n, "AUC"].item()
    ax.plot(fpr, tpr, color=cols[n], lw=2.2, label=f"{n.replace(' (PyTorch MLP)', '')}  (AUC {auc:.3f})")
ax.plot([0, 1], [0, 1], ls="--", color=GRID, lw=1.5)
ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate")
ax.set_title("ROC curves on held-out customers"); ax.legend(frameon=False, fontsize=10, loc="lower right")
save("roc")

# metric comparison
fig, ax = plt.subplots(figsize=(8, 4.2))
mets = ["Accuracy", "Recall", "F1", "AUC"]; w = 0.16
for i, n in enumerate(res.Model):
    ax.bar(np.arange(4) + (i - 2) * w, res.loc[res.Model == n, mets].values[0], w,
           color=cols[n], label=n.replace(" (PyTorch MLP)", ""))
ax.set_xticks(np.arange(4)); ax.set_xticklabels(mets); ax.set_ylim(0, 1)
ax.legend(frameon=False, fontsize=9, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.18))
ax.grid(axis="x", visible=False)
save("model_compare")

# confusion matrix for GBT
cm = confusion_matrix(yte, preds["Gradient Boosted Trees"])
stats["cm_gbt"] = cm.tolist()
fig, ax = plt.subplots(figsize=(4.6, 4))
ax.imshow(cm, cmap="Blues"); ax.grid(False)
for (i, j), v in np.ndenumerate(cm):
    ax.text(j, i, f"{v:,}", ha="center", va="center", fontsize=14, color="white" if v > cm.max() / 2 else INK)
ax.set_xticks([0, 1]); ax.set_xticklabels(["No return", "Return"]); ax.set_yticks([0, 1]); ax.set_yticklabels(["No return", "Return"])
ax.set_xlabel("Predicted"); ax.set_ylabel("Actual"); ax.set_title("Gradient Boosted Trees")
save("cm_gbt")

# feature importance from RF
imp = pd.Series(models["Random Forest"].feature_importances_, index=X.columns).sort_values().tail(10)
fig, ax = plt.subplots(figsize=(7, 4.4))
ax.barh(imp.index, imp.values, color=C1); ax.set_xlabel("Importance (Random Forest)")
ax.set_title("Top 10 drivers of returning"); ax.grid(axis="y", visible=False)
save("feat_imp"); stats["top_features"] = list(imp.index[::-1])

json.dump(stats, open(f"{OUT}/tabular_stats.json", "w"), indent=1, default=str)
print(json.dumps(stats, indent=1, default=str)[:3000])
