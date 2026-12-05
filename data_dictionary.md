# Data dictionary – IS 675 Final Project (H&M)

Source: H&M Personalized Fashion Recommendations, Kaggle (H&M Group, 2022).
Data use: non-commercial / academic only. Do not redistribute the raw files; share the Kaggle link.

## Dataset 1 – `tabular_customer_churn.csv` (one row per customer)

Customers who bought at least once between 2020-02-23 and 2020-08-22 (the 26-week observation window).
Target: did they buy again between 2020-08-23 and 2020-09-22 (31 days)?

| Column | Meaning | Source / join |
|---|---|---|
| customer_id | Anonymized customer ID | customers.csv |
| age | Customer age | customers.csv |
| club_member_status | ACTIVE / PRE-CREATE / LEFT CLUB | customers.csv |
| fashion_news_frequency | Newsletter frequency (None / Monthly / Regularly) | customers.csv |
| FN, Active | Newsletter / active flags (0/1) | customers.csv |
| recency_days | Days from last purchase to the cutoff date | transactions |
| first_purchase_days | Days from first purchase in the window to the cutoff date | transactions |
| n_items | Items bought | transactions |
| n_visits | Distinct shopping days | transactions |
| total_spend, avg_price, max_price, std_price | Spend statistics (H&M's prices are scaled) | transactions |
| pct_online | Share of items bought online (sales channel 2) | transactions |
| n_unique_articles, n_unique_product_groups | Variety of purchases | transactions + articles |
| items_last_30d, spend_last_30d | Activity in the final 30 days of the window | transactions |
| avg_days_between_visits | Average gap between shopping days | transactions |
| items_per_visit | Basket size | transactions |
| share_* | Share of items from each index group (Ladieswear, Menswear, Divided, Sport, Baby/Children) | transactions + articles |
| favourite_product_group | Most-bought product group | transactions + articles |
| **buys_again_30d** | **Target: 1 = bought again in the next 31 days, 0 = did not** | transactions |

`tabular_customer_churn_100k.csv` is a 100k-row sample with the same positive rate, for fast experiments and tuning.

**Leakage note:** every feature uses only data before 2020-08-23. The label uses only data from that date onward.

## Dataset 2 – `image_product_manifest.csv` + `images_sample/`

Balanced sample of up to 3,000 articles per product group that has 1,000 or more articles.

| Column | Meaning |
|---|---|
| article_id | Product ID (joins to articles.csv and transactions) |
| image_path | Path to the product photo inside final_data/ |
| **label** | **Target: product group (e.g., Garment Upper body, Lower body, Shoes, Accessories, Underwear, Full body)** |
| product_type_name, colour_group_name, graphical_appearance_name, index_group_name, garment_group_name | Extra metadata, usable for multi-task or analysis |
| detail_desc | H&M's text product description |
| units_sold_2020 | Units sold between 2020-02-23 and 2020-09-22. Links the image to sales performance. |
