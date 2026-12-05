# Keep Them Coming Back: IS 675 Team 8

Customer churn prediction and product-image classification on the H&M
Personalized Fashion Recommendations dataset (2018–2020).

**Team 8:** Ojas Suratkar, Riya Pradhan, Pranaykumar Panchal, Vidhi Doshi

For a plain-language overview, see [IS675_Team8_Project_Simple.md](IS675_Team8_Project_Simple.md).
For the full write-up, see [IS675_Team8_Project_Explained.md](IS675_Team8_Project_Explained.md).

## Contents

| Path | What it is |
|---|---|
| `build_datasets.py` | Builds the customer churn table and image manifest from the raw Kaggle files |
| `finish_images.py` | Copies the sampled product images out of the competition zip |
| `.work/resize.py` | Resizes sampled images to 64×64 and saves them as `.npy` shards |
| `code/tabular_analysis.py` | Churn models (tabular) and their figures |
| `code/image_analysis.py` | Product-image classifiers and their figures |
| `data_dictionary.md` | Column definitions for the built datasets |
| `figures/` | Output charts and result tables |
| `IS675_Project_Proposal_HM.*` | Project proposal (PDF and slides) |

## Data

The data is not in this repo. It is about 35 GB, and the competition rules
do not allow sharing it again. To reproduce the results:

1. Download the data from
   [Kaggle: H&M Personalized Fashion Recommendations](https://www.kaggle.com/competitions/h-and-m-personalized-fashion-recommendations/data).
2. Put `articles.csv`, `customers.csv` and `transactions_train.csv` (or their
   `.zip` files) in the repo root, plus the full competition zip for images.
3. Run, from the repo root:
   ```
   python build_datasets.py
   python finish_images.py      # repeat until it reports 0 remaining
   python .work/resize.py       # repeat until all shards exist
   ```
4. Run the scripts in `code/`. They contain hard-coded input and output paths
   near the top (`BASE`, `OUT`, and the `read_csv` path in
   `tabular_analysis.py`); point them at this folder before running.
