import os, time, zipfile, pandas as pd
t0 = time.time()
m = pd.read_csv("final_data/image_product_manifest.csv", dtype={"article_id": str})
m["article_id"] = m["article_id"].str.zfill(10)
dest = "final_data/images_sample"; os.makedirs(dest, exist_ok=True)
done = set(os.listdir(dest))
todo = [a for a in m["article_id"] if a + ".jpg" not in done]
n = 0
with zipfile.ZipFile("h-and-m-personalized-fashion-recommendations.zip") as zf:
    for a in todo:
        if time.time() - t0 > 150: break
        with zf.open(f"images/{a[:3]}/{a}.jpg") as s, open(f"{dest}/{a}.jpg", "wb") as d: d.write(s.read())
        n += 1
print(f"copied {n}, remaining {len(todo)-n}")
