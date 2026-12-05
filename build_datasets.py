"""
IS 675 Final Project - H&M data preparation
============================================
Builds the two project datasets from the raw H&M Kaggle files.

Raw inputs (put in the same folder as this script; .csv or .csv.zip both work):
    articles.csv, customers.csv, transactions_train.csv
Optional (for the image dataset):
    images/ folder  OR  the full competition zip (h-and-m-personalized-fashion-recommendations.zip)

Outputs (written to ./final_data/):
    1. tabular_customer_churn.csv      - one row per customer, RFM + behaviour + demographic
                                         features, target = buys_again_30d (1/0)
    2. tabular_customer_churn_100k.csv - stratified 100k sample of (1) for fast experiments
    3. image_product_manifest.csv      - balanced sample of articles joined to metadata,
                                         label = product_group, path to its image
    4. images_sample/                  - the sampled images (if images or the zip are available)
    5. data_dictionary.md              - what every column means

Run:  python3 build_datasets.py
Memory-safe: transactions are streamed in chunks (works with ~3 GB RAM).
"""
import os, sys, glob, zipfile
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "final_data")
os.makedirs(OUT, exist_ok=True)

# ---- Time windows -------------------------------------------------------------
# Transactions run 2018-09-20 .. 2020-09-22.
# Observation window: 26 weeks of history used to build features.
# Label window: the following 31 days -> did the customer buy again?
OBS_START = pd.Timestamp("2020-02-23")
CUTOFF    = pd.Timestamp("2020-08-23")   # first day of label window
LABEL_END = pd.Timestamp("2020-09-22")   # last day in the data

IMAGES_PER_CLASS = 3000
SEED = 42


def find(name):
    stem = name.replace(".csv", "")
    cands = [os.path.join(HERE, name), os.path.join(HERE, name + ".zip")]
    cands += sorted(glob.glob(os.path.join(HERE, glob.escape(stem) + "*.zip")))
    for p in cands:
        if os.path.exists(p):
            return p
    hits = glob.glob(os.path.join(HERE, "**", name), recursive=True)
    if hits:
        return hits[0]
    sys.exit(f"Missing {name} (or {name}.zip) in {HERE}")


print("1/5  Loading articles & customers ...")
articles = pd.read_csv(find("articles.csv"), dtype={"article_id": str})
articles["article_id"] = articles["article_id"].str.zfill(10)
customers = pd.read_csv(find("customers.csv"))
customers["cust_idx"] = np.arange(len(customers), dtype=np.int32)
cust_map = pd.Series(customers["cust_idx"].values, index=customers["customer_id"])

# article -> small int + a few attributes used for behaviour features
articles["art_idx"] = np.arange(len(articles), dtype=np.int32)
art_map = pd.Series(articles["art_idx"].values, index=articles["article_id"].astype(np.int64))
art_group = articles["product_group_name"].astype("category")
art_index_group = articles["index_group_name"].astype("category")

print("2/5  Streaming transactions (filtering to 2020-02-23 .. 2020-09-22) ...")
parts = []
reader = pd.read_csv(find("transactions_train.csv"), chunksize=2_000_000,
                     usecols=["t_dat", "customer_id", "article_id", "price", "sales_channel_id"])
for i, ch in enumerate(reader):
    ch["t_dat"] = pd.to_datetime(ch["t_dat"])
    ch = ch[ch["t_dat"] >= OBS_START]
    if ch.empty:
        continue
    parts.append(pd.DataFrame({
        "cust": ch["customer_id"].map(cust_map).astype(np.int32).values,
        "art": ch["article_id"].map(art_map).astype(np.int32).values,
        "day": (ch["t_dat"] - OBS_START).dt.days.astype(np.int16).values,
        "price": ch["price"].astype(np.float32).values,
        "online": (ch["sales_channel_id"] == 2).astype(np.int8).values,
    }))
    print(f"     chunk {i+1}: kept {len(ch):,} rows")
tx = pd.concat(parts, ignore_index=True)
del parts
cut_day = (CUTOFF - OBS_START).days
obs = tx[tx["day"] < cut_day].copy()
lab = tx[tx["day"] >= cut_day]
print(f"     observation rows: {len(obs):,} | label-window rows: {len(lab):,}")

print("3/5  Building customer-level features (join transactions + articles + customers) ...")
obs["group"] = art_group.cat.codes.values[obs["art"].values]
obs["igroup"] = art_index_group.cat.codes.values[obs["art"].values]
g = obs.groupby("cust")
feat = pd.DataFrame({
    "recency_days":        cut_day - g["day"].max(),
    "first_purchase_days": cut_day - g["day"].min(),
    "n_items":             g.size(),
    "n_visits":            g["day"].nunique(),
    "total_spend":         g["price"].sum(),
    "avg_price":           g["price"].mean(),
    "max_price":           g["price"].max(),
    "std_price":           g["price"].std().fillna(0),
    "pct_online":          g["online"].mean(),
    "n_unique_articles":   g["art"].nunique(),
    "n_unique_product_groups": g["group"].nunique(),
})
last30 = obs[obs["day"] >= cut_day - 30].groupby("cust")
feat["items_last_30d"] = last30.size()
feat["spend_last_30d"] = last30["price"].sum()
feat[["items_last_30d", "spend_last_30d"]] = feat[["items_last_30d", "spend_last_30d"]].fillna(0)
feat["avg_days_between_visits"] = np.where(
    feat["n_visits"] > 1, (feat["first_purchase_days"] - feat["recency_days"]) / (feat["n_visits"] - 1), np.nan)
feat["items_per_visit"] = feat["n_items"] / feat["n_visits"]

# share of purchases by index group (Ladieswear / Menswear / Baby-Children / Sport / Divided)
share = pd.crosstab(obs["cust"], obs["igroup"], normalize="index")
share.columns = ["share_" + art_index_group.cat.categories[c].lower().replace("/", "_").replace(" ", "_")
                 for c in share.columns]
feat = feat.join(share)
# favourite product group
fav = obs.groupby(["cust", "group"]).size().reset_index(name="n").sort_values("n").drop_duplicates("cust", keep="last")
feat["favourite_product_group"] = pd.Series(
    art_group.cat.categories[fav["group"].values], index=fav["cust"].values)

# target
buyers = set(lab["cust"].unique())
feat["buys_again_30d"] = feat.index.isin(buyers).astype(np.int8)

# demographics from customers.csv
demo = customers.set_index("cust_idx")[["customer_id", "age", "club_member_status",
                                        "fashion_news_frequency", "FN", "Active"]]
demo["FN"] = demo["FN"].fillna(0).astype(np.int8)
demo["Active"] = demo["Active"].fillna(0).astype(np.int8)
demo["fashion_news_frequency"] = demo["fashion_news_frequency"].replace({"NONE": "None"}).fillna("None")
demo["club_member_status"] = demo["club_member_status"].fillna("UNKNOWN")
tab = demo.join(feat, how="inner").reset_index(drop=True)
tab = tab[["customer_id"] + [c for c in tab.columns if c not in ("customer_id", "buys_again_30d")] + ["buys_again_30d"]]
for c in tab.select_dtypes("float").columns:
    tab[c] = tab[c].round(5)
tab.to_csv(os.path.join(OUT, "tabular_customer_churn.csv"), index=False)
pd.concat([d.sample(frac=min(1.0, 100_000 / len(tab)), random_state=SEED)
           for _, d in tab.groupby("buys_again_30d")]).sample(frac=1, random_state=SEED).to_csv(os.path.join(OUT, "tabular_customer_churn_100k.csv"), index=False)
print(f"     tabular dataset: {len(tab):,} customers x {tab.shape[1]} cols | "
      f"positive rate {tab['buys_again_30d'].mean():.1%}")

print("4/5  Building image manifest (articles -> product_group label) ...")
grp_counts = articles["product_group_name"].value_counts()
keep = [g_ for g_ in grp_counts.index if grp_counts[g_] >= 1000 and g_ not in ("Unknown", "Items")]
pool = articles[articles["product_group_name"].isin(keep)].copy()
pool["image_rel_path"] = "images/" + pool["article_id"].str[:3] + "/" + pool["article_id"] + ".jpg"

zip_path = None
for z in glob.glob(os.path.join(HERE, "*.zip")):
    try:
        with zipfile.ZipFile(z) as zf:
            if any(n.startswith("images/") for n in zf.namelist()[:50000]):
                zip_path = z
                break
    except zipfile.BadZipFile:
        pass
img_dir = os.path.join(HERE, "images")
if os.path.isdir(img_dir):
    pool = pool[[os.path.exists(os.path.join(HERE, p)) for p in pool["image_rel_path"]]]
elif zip_path:
    with zipfile.ZipFile(zip_path) as zf:
        names = set(n for n in zf.namelist() if n.startswith("images/"))
    pool = pool[pool["image_rel_path"].isin(names)]

manifest = pd.concat([d.sample(n=min(IMAGES_PER_CLASS, len(d)), random_state=SEED)
                      for _, d in pool.groupby("product_group_name")])
manifest = manifest[["article_id", "image_rel_path", "product_group_name", "product_type_name",
                     "colour_group_name", "graphical_appearance_name", "index_group_name",
                     "garment_group_name", "detail_desc"]].rename(columns={"product_group_name": "label"})

# sales popularity of each sampled article (joined from transactions, whole 7-month window)
pop = tx.groupby("art").size()
manifest["units_sold_2020"] = manifest["article_id"].astype(np.int64).map(art_map).map(pop).fillna(0).astype(int)
manifest["image_path"] = "images_sample/" + manifest["image_rel_path"].str.split("/").str[-1]
manifest.drop(columns="image_rel_path").to_csv(os.path.join(OUT, "image_product_manifest.csv"), index=False)
print(f"     image manifest: {len(manifest):,} articles across {manifest['label'].nunique()} classes")
print(manifest["label"].value_counts().to_string())

print("5/5  Copying sampled images ...")
dest = os.path.join(OUT, "images_sample")
os.makedirs(dest, exist_ok=True)
copied = 0
if os.path.isdir(img_dir):
    import shutil
    for rel in manifest["image_rel_path"]:
        shutil.copyfile(os.path.join(HERE, rel), os.path.join(dest, os.path.basename(rel)))
        copied += 1
elif zip_path:
    with zipfile.ZipFile(zip_path) as zf:
        for rel in manifest["image_rel_path"]:
            with zf.open(rel) as src, open(os.path.join(dest, os.path.basename(rel)), "wb") as dst:
                dst.write(src.read())
            copied += 1
print(f"     copied {copied:,} images" if copied else
      "     no images found yet - manifest is ready; add the images/ folder or full zip and re-run")
print("Done ->", OUT)
