import os, sys, time, numpy as np, pandas as pd
from PIL import Image
from multiprocessing import Pool
S = 64
def load(a):
    im = Image.open(f"final_data/images_sample/{a}.jpg"); im.draft("RGB", (S*4, S*4))
    im = im.convert("RGB"); im.thumbnail((S, S))
    canvas = Image.new("RGB", (S, S), (255, 255, 255)); canvas.paste(im, ((S-im.width)//2, (S-im.height)//2))
    return np.asarray(canvas, dtype=np.uint8)
m = pd.read_csv("final_data/image_product_manifest.csv", dtype={"article_id": str})
ids = m["article_id"].str.zfill(10).tolist()
t0 = time.time()
for k in range(0, len(ids), 5000):
    f = f".work/shard_{k//5000}.npy"
    if os.path.exists(f): continue
    if time.time() - t0 > 120: break
    with Pool(4) as p: arr = np.stack(p.map(load, ids[k:k+5000], chunksize=100))
    np.save(f, arr); print(f, arr.shape, round(time.time()-t0))
