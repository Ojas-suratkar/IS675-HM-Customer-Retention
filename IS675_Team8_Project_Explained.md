# Keep Them Coming Back
### IS 675 Final Project · Team 8 · Explained in plain language

**Team 8:** Ojas Suratkar, Riya Pradhan, Pranaykumar Panchal, Vidhi Doshi
**Data:** H&M Personalized Fashion Recommendations (Kaggle, H&M Group). [Link](https://www.kaggle.com/competitions/h-and-m-personalized-fashion-recommendations/data)

> All numbers here come from the work done for the **proposal (November 2026)**. They are *preliminary*: first runs with no fine-tuning. Expect them to improve in the final project.

---

## Contents

1. [The project in one minute](#1-the-project-in-one-minute)
2. [The business problem, as a story](#2-the-business-problem-as-a-story)
3. [Key terms, explained simply](#3-key-terms-explained-simply)
4. [Where the data comes from](#4-where-the-data-comes-from)
5. [How we built our two datasets](#5-how-we-built-our-two-datasets)
6. [What is inside each final dataset](#6-what-is-inside-each-final-dataset)
7. [How the two problems connect](#7-how-the-two-problems-connect)
8. [What we found by exploring the data](#8-what-we-found-by-exploring-the-data)
9. [The models, explained simply](#9-the-models-explained-simply)
10. [How we measure "good"](#10-how-we-measure-good)
11. [Preliminary results](#11-preliminary-results)
12. [How image classification helps customer retention](#12-how-image-classification-helps-customer-retention)
13. [Plan for the final project](#13-plan-for-the-final-project)
14. [Data rules and responsible use](#14-data-rules-and-responsible-use)
15. [What is in the DL Project folder](#15-what-is-in-the-dl-project-folder)
16. [How to rerun everything](#16-how-to-rerun-everything)
17. [Questions the professor might ask, and answers](#17-questions-the-professor-might-ask-and-answers)
18. [One-line summaries to remember](#18-one-line-summaries-to-remember)

---

## 1. The project in one minute

Imagine you run an online clothing store like H&M. You make more money when customers **keep coming back** to buy again. This project helps with that from two sides:

| | Part 1: Customers | Part 2: Products |
|---|---|---|
| **Question** | Which customers will buy again in the next 30 days? | What kind of product is in this photo? |
| **Data type** | Spreadsheet (tabular) | Pictures (images) |
| **Size** | 737,783 customers | 25,329 product photos |
| **Why it matters** | Send win-back offers only to customers who are drifting away | Label products automatically so customers can find them |
| **Early result** | Models score about 0.74 AUC (decent, room to improve) | A neural network gets the category right **86%** of the time |

**The link:** the photo model labels the products, and those labels tell the store *what each customer likes*. That helps predict *who will come back*.

---

## 2. The business problem, as a story

**Meet the store.** H&M sells over 100,000 different products, online and in stores, to more than a million customers.

**Problem 1: customers quietly drift away.**
In our data, only **26.8%** of active customers bought again within 30 days. Most do not come back that quickly. The usual fix is to send everyone a discount, but that wastes money on people who would have bought anyway. A smarter store would ask: *"Who is about to leave?"* and send offers only to them.

**Problem 2: products need labels, and labeling is slow.**
Every product must be tagged ("this is a shoe", "this is a dress") so it shows up in search, filters, recommendations and emails. With over 100,000 products and new ones every week, labeling by hand is slow and mistakes happen. A wrong or missing label means customers cannot find the item, and the store loses track of what each customer likes.

**Our answer:** two machine-learning models that work together:
- a **customer model** that predicts who will come back, and
- an **image model** that labels products from their photos.

---

## 3. Key terms, explained simply

| Term | Plain meaning | Example from our project |
|---|---|---|
| **Product number** (`article_id`) | The store's ID for an item. On its own it says nothing about what the item is. | `0728791001` |
| **Label / tag** | The word that says what the product is. | "Shoes" |
| **Customer ID** (`customer_id`) | An anonymous code for each shopper. No names or personal details. | a long code like `00000dba…` |
| **Transaction** | One item bought by one customer on one day. | Customer X bought product Y on Aug 3, 2020 |
| **Tabular data** | Data in rows and columns, like a spreadsheet. | One row per customer |
| **Image data** | Pictures. | Product photos |
| **Feature** | A piece of information the model uses to decide. | "Days since last purchase" |
| **Target** | The answer the model tries to predict. | "Will this customer buy again in 30 days? Yes/No" |
| **Model** | A program that learns patterns from past examples and then makes predictions. | The customer model, the image model |
| **Training** | Showing the model many examples with known answers so it learns. | 80,000 customers with known outcomes |
| **Testing** | Checking the model on examples it has never seen, to see if it really learned. | 20,000 held-back customers |
| **Classic machine learning** | Older, simpler methods like decision trees. Fast and easy to explain. | Random Forest |
| **Neural network / deep learning** | A more flexible method loosely inspired by the brain. Great with images and large data. | Our PyTorch models |
| **CNN** (convolutional neural network) | A neural network built for pictures. It learns shapes, edges and patterns by itself. | Our image model |
| **PyTorch** | A popular Python library for building neural networks (required by the course). | |
| **Churn / retention** | Churn = customers leaving. Retention = keeping them. | Our customer problem |
| **Data leakage** | Accidentally letting the model peek at the answer, so it looks better than it really is. | We prevent this with time windows (section 5) |

---

## 4. Where the data comes from

All data comes from **one real company, H&M Group**, published on Kaggle for a 2022 competition. It covers **September 2018 to September 2020**.

It has four parts:

| File | What it is | Size |
|---|---|---|
| `transactions_train.csv` | Every item sold: who bought what, when, for how much, and where | **31,788,324** purchases (~3.5 GB) |
| `customers.csv` | One row per customer: age, club membership, newsletter settings | **1,371,980** customers |
| `articles.csv` | One row per product: category, type, color, pattern, description | **105,542** products |
| `images/` | One photo per product | **105,100** photos (~34.6 GB with everything) |

**How they link together:**
- `customer_id` connects **transactions ↔ customers**
- `article_id` connects **transactions ↔ articles ↔ images**

```
customers.csv ──customer_id──► transactions_train.csv ◄──article_id── articles.csv
                                                                          │
                                                                     article_id
                                                                          ▼
                                                                       images/
```

### The transactions file, column by column

| Column | Meaning |
|---|---|
| `t_dat` | Date of purchase |
| `customer_id` | Who bought it |
| `article_id` | What they bought |
| `price` | Price paid. H&M scaled these numbers, so they aren't real dollars, but bigger still means more expensive. |
| `sales_channel_id` | Where it was bought: 1 = store, 2 = online. H&M never officially defined this, but that's the common reading. |

If a customer bought two of the same item, it appears as **two identical rows**.

### Newsletter columns in `customers.csv`

| Column | Meaning |
|---|---|
| `fashion_news_frequency` | How often they receive H&M's fashion newsletter: None, Monthly, or Regularly |
| `FN` | 1 if they get fashion news at all, otherwise 0 |
| `Active` | 1 if they're active for H&M's marketing messages, otherwise 0 |
| `club_member_status` | Loyalty-club status: ACTIVE, PRE-CREATE, or LEFT CLUB |

---

## 5. How we built our two datasets

The raw files are too big and too spread out to use directly, so a script (`build_datasets.py`) turns them into two clean, ready-to-use datasets.

### Step 1: Pick a time cutoff to prevent cheating

We split time into two windows:

```
|◄──────────── Observation window ────────────►|◄─── Label window ───►|
 Feb 23, 2020                         Aug 22, 2020  Aug 23 ... Sep 22, 2020
 (26 weeks · 8.0 million purchases)                (31 days · 1.16 million purchases)
 → used to describe each customer                → used to see who came back
```

- **Everything the model learns from** comes from *before* Aug 23.
- **The answer** (did they buy again?) comes *only after* Aug 23.

This way the model never sees the answer in advance (no data leakage). It's like predicting tomorrow's weather using only today's data.

### Step 2: Summarize each customer's shopping

31.8 million rows are too many to feed a model, so we turn each customer's purchases into a short profile: one row per customer. For example:

| Customer | Last purchase | Visits | Items | Categories bought | Mostly online? | Came back? |
|---|---|---|---|---|---|---|
| Shopper A | 28 days ago | 4 | 9 | 4 | partly | **Yes** |

### Step 3: Join the files together

- **Transactions + articles** (on `article_id`) → which *categories* each customer buys
- **+ customers** (on `customer_id`) → age, club status, newsletter settings

### Step 4: Build the image dataset

- Pick product groups that have at least 1,000 products (9 groups).
- Randomly sample **up to 3,000 photos per group**, so each group is fairly represented.
- Pull only those photos out of the 34.6 GB download.
- Attach each photo's label, description and **units sold** (from transactions).

**Result: 25,329 photos across 9 groups.**

---

## 6. What is inside each final dataset

### Dataset 1: `tabular_customer_churn.csv` (customers)

**737,783 rows** (one per customer active between Feb 23 and Aug 22, 2020) and **26 features plus the target**.

| Group | Features | Plain meaning |
|---|---|---|
| **Recency & frequency** | `recency_days`, `first_purchase_days`, `n_visits`, `n_items`, `avg_days_between_visits`, `items_per_visit` | How recently and how often they shop |
| **Spend** | `total_spend`, `avg_price`, `max_price`, `std_price`, `spend_last_30d`, `items_last_30d` | How much they spend, and on what price level |
| **Channel** | `pct_online` | Share of their purchases made online |
| **Variety & taste** | `n_unique_articles`, `n_unique_product_groups`, `share_ladieswear`, `share_menswear`, `share_divided`, `share_sport`, `share_baby_children`, `favourite_product_group` | What kinds of things they buy (this comes from product labels) |
| **Demographics** | `age`, `club_member_status`, `fashion_news_frequency`, `FN`, `Active` | Who they are and whether they get marketing emails |
| **Target** | `buys_again_30d` | **1 = bought again within 31 days, 0 = did not** |

**`tabular_customer_churn_100k.csv`** is the same table sampled down to 100,000 customers, with the same 26.8% return rate. It's lighter, opens in Excel, and was used for the preliminary results.

### Dataset 2: `image_product_manifest.csv` + `images_sample/` (products)

**25,329 rows**, one per product photo:

| Column | Meaning |
|---|---|
| `article_id` | Product number (links back to transactions and customers) |
| `image_path` | Where the photo is stored |
| **`label`** | **Target: the product group** |
| `product_type_name`, `colour_group_name`, `graphical_appearance_name`, `index_group_name`, `garment_group_name` | Extra product details |
| `detail_desc` | H&M's written product description |
| `units_sold_2020` | How many were sold Feb–Sep 2020 (links the photo to customer demand) |

The **9 product groups** and how many photos each has:

| Group | Photos |
|---|---|
| Accessories | 3,000 |
| Garment Full body (dresses, jumpsuits) | 3,000 |
| Garment Lower body (trousers, skirts) | 3,000 |
| Garment Upper body (tops, shirts) | 3,000 |
| Shoes | 3,000 |
| Swimwear | 3,000 |
| Underwear | 3,000 |
| Socks & Tights | 2,431 |
| Nightwear | 1,898 |

---

## 7. How the two problems connect

This is the heart of the project, so here is the logic step by step.

### The chain of reasoning

1. **A store only knows what you bought through its labels.** The system records a product number, not "a yellow skirt". Without a label, the store is blind to what you bought.
2. **What you buy says a lot about whether you'll come back.** Customers who buy from many categories treat H&M as *their* store. Customers who buy one thing were often there for a single errand.
3. **So the customer model depends on labels.** Features like "bought from 4 categories" or "favourite category = Dress" come straight from product labels.
4. **Labels are made by hand, which is slow and error-prone.** New products may sit unlabeled or mislabeled.
5. **Our image model fixes that.** It labels a product from its photo, with 86% accuracy so far.

### The whole flow

```
 Product photo ─► Image model ─► Label ("Dress") ─► Customer's category mix ─► Customer model ─► "Likely to return" ─► Right offer
 └──────────── Dataset 2 (images) ────────────┘    └──────────────── Dataset 1 (customers) ──────────────┘   └── Business ──┘
```

### Evidence from our data

- Customers who bought from **1 product group** came back **12.1%** of the time. Those who bought from **6 or more groups** came back **55.6%** of the time, about **4.6× as likely**.
- **99.6%** of customers' favourite category is one of the 9 groups our image model recognizes.
- Using **only label-based features** (no spending or visit data), a model still predicts who returns with an **AUC of 0.70**.

### An honest caveat

When we *removed* the label-based features from the full customer model, its score barely changed (AUC 0.744 → 0.743). That's because visit counts already carry similar information. So labels clearly matter for understanding customers, but they don't add much to *this particular* model yet. Say this openly if asked; it shows you checked.

### The test that proves the link (final project)

**The bridge test:** replace H&M's hand-made labels with our image model's predicted labels, rebuild the customer features, and retrain the customer model.
- If the score stays about the same, the full chain works: **photo → automatic label → accurate customer profile → good retention prediction**, with no manual labeling.

### A stronger, more ambitious link: "Which products bring customers back?"

1. Give every product a **loyalty score**: of the people who bought it, what share came back?
2. Train the image model to predict a product's loyalty score **from its photo**.
3. Turn the visual features of what each customer bought into a **"style profile"** and add it to the customer model.

Now each dataset's target depends on the other. The business value: before launching a new product, H&M could estimate from its photo whether it is likely to build repeat customers. This is a **stretch goal**, because a photo shows only part of what makes people return (price, season and promotions matter too).

---

## 8. What we found by exploring the data

Based on a 100,000-customer sample.

### Recent shoppers come back; lapsed ones rarely do

| Days since last purchase | Bought again within 30 days |
|---|---|
| 0–7 | **47.1%** |
| 8–14 | 40.4% |
| 15–30 | 35.2% |
| 31–60 | 28.4% |
| 61–90 | 20.5% |
| 91–120 | 15.5% |
| 121–182 | **11.8%** |

### Frequent shoppers come back far more

| Shopping visits in the previous 26 weeks | Bought again within 30 days |
|---|---|
| 1 | **12.2%** |
| 2 | 22.5% |
| 3 | 30.1% |
| 4–5 | 40.4% |
| 6–10 | 57.2% |
| 11+ | **80.5%** |

### Online vs store

| Shopping channel | Share of customers | Bought again |
|---|---|---|
| Online only | 54.9% | 19.5% |
| Mostly online | 15.6% | **46.5%** |
| Mostly store | 10.1% | 42.1% |
| Store only | 19.5% | 24.0% |

Customers who shop **both online and in store** are the most loyal.

### Other notes
- Customer ages cluster in the **early 20s and around 50**.
- Only **0.6%** of ages are missing (filled with the middle value).
- The product photos are **clean studio shots**: plain background, one item centered.
- Hardest-looking groups: **Underwear, Nightwear and Swimwear**, which look alike.
- Some "Upper body" photos show a full outfit (top + trousers), which can confuse the model.
- **46%** of the sampled products sold nothing in Feb–Sep 2020, so sales are very uneven.

---

## 9. The models, explained simply

The course asks us to compare **classic machine learning** with **neural networks (PyTorch)** on both datasets.

### Classic machine learning

| Model | Plain explanation |
|---|---|
| **Logistic Regression** | Weighs each feature and adds them up into a probability. Simple and fast; a good baseline. |
| **Decision Tree** | A flowchart of yes/no questions: "Shopped in the last 30 days? → Visited more than 3 times? → …". Easy to explain, but can be rough. |
| **Random Forest** | Hundreds of decision trees, each trained a bit differently, that vote. More accurate and stable than one tree. |
| **Gradient Boosted Trees** | Trees built one after another, each fixing the previous ones' mistakes. Usually the strongest classic method for spreadsheets. |

**For images**, classic models can't look at pixels directly, so we first hand-craft **449 features** from each photo:
- **Color histograms:** how much of each color is in the image
- **HOG (edge directions):** which way the edges point, which captures shape
- **16×16 thumbnail:** the rough silhouette
- **Fill:** how much of the frame the product takes up

### Neural networks (PyTorch)

| Model | Plain explanation |
|---|---|
| **Feed-forward neural network (MLP)**, for customers | Layers of connected "neurons" that learn combinations of features. Ours: 2 hidden layers (128 and 64 neurons) with dropout to avoid memorizing. |
| **CNN**, for images | Slides small filters over the picture to detect edges, then shapes, then whole objects. It learns its own features, so no hand-crafting is needed. Ours has 3 blocks (32, 64 and 128 filters) and works on 64×64 versions of the photos. |

### Fair comparison
- **Same split for every model:** 80% for training, 20% for testing, keeping the same mix of classes.
- **Class balancing:** only 26.8% of customers return, so we tell the models to pay extra attention to the smaller group.
- We record **training time** too, because a model that is slightly better but much slower may not be worth it.

---

## 10. How we measure "good"

Picture the model sorting customers into "will return" and "won't return".

| Metric | Plain meaning | Everyday question |
|---|---|---|
| **Accuracy** | Share of all predictions that were right | "How often is it right overall?" |
| **Precision** | Of the customers it said would return, how many actually did | "When it says yes, can I trust it?" |
| **Recall** | Of the customers who actually returned, how many it caught | "Does it find most of them?" |
| **F1** | A balance of precision and recall | "Overall, how good is it at finding the right ones?" |
| **AUC** | How well it ranks likely returners above unlikely ones. 0.5 = coin flip, 1.0 = perfect. | "If I pick one returner and one non-returner, how often does it rank the returner higher?" |
| **Confusion matrix** | A table of right vs wrong guesses for each class | "Which mistakes does it make?" |
| **Training time** | Seconds to train | "Is it practical?" |

**Why accuracy alone can fool you:** since 73% of customers don't return, a lazy model that always says "won't return" would be 73% accurate but useless. That's why we also look at recall, F1 and AUC.

**For images (9 classes),** precision, recall and F1 are averaged across all classes ("macro"), and AUC is calculated per class against the rest.

---

## 11. Preliminary results

### Customer model (Dataset 1)
Trained on 80,000 customers, tested on 20,000.

| Model | Accuracy | Precision | Recall | F1 | AUC | Train time |
|---|---|---|---|---|---|---|
| Logistic Regression | 0.690 | 0.447 | 0.653 | 0.530 | **0.744** | 0.1 s |
| Decision Tree | 0.671 | 0.428 | 0.663 | 0.520 | 0.732 | 0.5 s |
| Random Forest | 0.695 | 0.451 | 0.637 | 0.528 | 0.743 | 12.8 s |
| Gradient Boosted Trees | 0.689 | 0.446 | 0.646 | 0.527 | **0.744** | 4.7 s |
| Neural Network (PyTorch MLP) | 0.681 | 0.438 | 0.663 | 0.527 | 0.743 | 11.6 s |

**In plain words:**
- All models score around **0.74 AUC**: clearly better than guessing, but with room to grow.
- They catch about **two out of three** returning customers (recall ≈ 0.65).
- The neural network already ties the best classic models **before any tuning**.
- The most important features: **number of visits, gap between visits, number of different products bought, number of items, total spend, recency**.

### Image model (Dataset 2)
Trained on 20,263 photos, tested on 5,066.

| Model | Accuracy | Precision | Recall | F1 | AUC | Train time |
|---|---|---|---|---|---|---|
| Decision Tree | 0.590 | 0.597 | 0.586 | 0.589 | 0.857 | 6 s |
| Random Forest | 0.804 | 0.806 | 0.798 | 0.800 | 0.970 | 34 s |
| Gradient Boosted Trees | 0.832 | 0.831 | 0.825 | 0.827 | 0.978 | 53 s |
| **CNN (PyTorch)** | **0.860** | **0.858** | **0.855** | **0.856** | **0.986** | ~31 min |

**In plain words:**
- The **CNN is the best**: it gets the category right **86%** of the time, even with tiny 64×64 images and a small network.
- Classic models need hand-made features and still fall short (83% at best).
- The CNN took much longer to train (on an ordinary computer, no GPU), which is the classic trade-off: **better accuracy for more computing time**.

**How well the CNN does on each group (recall):**

| Group | Recall |
|---|---|
| Shoes | **95.8%** (easiest) |
| Socks & Tights | 92.8% |
| Garment Lower body | 88.8% |
| Garment Upper body | 86.5% |
| Garment Full body | 86.0% |
| Accessories | 85.0% |
| Underwear | 82.8% |
| Swimwear | 81.0% |
| Nightwear | **71.1%** (hardest) |

### Why the image task is "easy" right now, and how to make it harder

**It's easy because** the answer is visible in the photo, the photos are clean, the 9 groups look very different, and the data is balanced.

**Ways to make it harder (more impressive):**

| Level | Task | Why it's harder |
|---|---|---|
| Easy (current) | Product group (9 classes) | Big, visually different categories |
| Medium | **Product type** (T-shirt vs blouse vs top vs vest…) | Over 100 fine-grained, look-alike classes |
| Medium | Only Underwear vs Swimwear vs Nightwear | Same body area, similar shapes |
| Medium | Real-world imbalance | Lots of tops, few socks |
| Hard | Several labels at once (category + color + pattern) | Must get all of them right |
| Hard | Very little data (e.g. 200 photos per class) | Shows when transfer learning becomes essential |
| Hardest | Predict loyalty or bestseller status from the photo | The answer is mostly *not* in the picture |

---

## 12. How image classification helps customer retention

Image classification doesn't bring customers back by itself. It improves the things that do:

1. **Customers find what they want.** Correct labels make search and filters work. Failed searches drive people away.
2. **Better recommendations.** If an item is sold out, the store can suggest a similar-looking one instead of a dead end.
3. **Relevant emails.** If the store knows a shopper loves dresses and shoes, the newsletter shows *new* dresses and shoes, not random items.
4. **New products appear faster.** In fast fashion, fresh items every visit give customers a reason to return. Automatic labeling gets new items online sooner.
5. **Better retention predictions.** Accurate labels mean accurate customer profiles, which mean better "who's about to leave" predictions and better-targeted offers.

The effect is **indirect**. The bridge test (section 7) is how the project measures it.

---

## 13. Plan for the final project

We follow **CRISP-DM**, a standard six-step plan for data projects:

| Step | What it means | Status at proposal |
|---|---|---|
| 1. Business understanding | What problem are we solving and why | Done |
| 2. Data understanding | Explore the data, make charts | Done |
| 3. Data preparation | Clean, join, build features | Done |
| 4. Modeling | Train and tune models | Baselines done |
| 5. Evaluation | Compare models fairly | Baselines done |
| 6. Deployment | How a business would use it | Planned |

### Next steps

**Customer model**
- **Tune** the classic models (tree depth, number of trees, learning rate) with grid or random search.
- **Tune** the neural network: epochs, batch size, learning rate, optimizer (SGD vs Adam), layers.
- Try an **LSTM** (a neural network for sequences) on each customer's purchases *in order*, instead of summaries.
- Use the **full 737,783 customers**, not just the 100,000 sample.

**Image model**
- **Transfer learning:** start from a network already trained on millions of images (ResNet-18 or EfficientNet) and adapt it to H&M photos. Expected to beat 86%.
- Use **larger images** (e.g. 128×128 or 224×224) instead of 64×64.
- Add **data augmentation** (flips, small rotations, crops) so the model generalizes better.
- Try the **harder product-type task**.
- Optional: combine the photo with the **text description**.

**Linking the two**
- Run the **bridge test** (CNN labels → customer features → retention score).
- Stretch goals: product **loyalty scores** and customer **style profiles**.

**Expected outcomes**
- **Better targeting:** a ranked list of at-risk customers for win-back offers.
- **Faster, accurate listings:** new products labeled automatically, with low-confidence ones checked by a person.
- **A clear comparison:** where classic ML is enough and where neural networks earn their extra cost, on both data types.

---

## 14. Data rules and responsible use

The data is shared under the Kaggle competition rules:
- **Allowed:** non-commercial use, including **academic research and education**. A class project is fine.
- **Not allowed:** sharing the **raw data files** with people who haven't accepted the rules.
- **What this means for us:**
  - Each teammate should accept the rules on their own (free) Kaggle account.
  - When submitting, give the professor the **Kaggle link plus our code**, not the raw files.
  - Our processed, summarized tables are lower risk, but the link is the safest route.
- Accepting the rules creates **no obligations** unless you submit competition entries.

**Privacy:** customer IDs are anonymous codes, with no names, emails or addresses. Prices are scaled, not real amounts.

---

## 15. What is in the DL Project folder

`Desktop/DL Project/`

| Item | What it is |
|---|---|
| `articles.csv (1).zip`, `customers.csv (1).zip`, `transactions_train.csv.zip` | Raw Kaggle files (still zipped) |
| `h-and-m-personalized-fashion-recommendations.zip` | Full Kaggle download with all photos (~29 GB) |
| `build_datasets.py` | Script that builds the final datasets from the raw files |
| `finish_images.py` | Helper that finishes copying sampled photos if interrupted |
| `data_dictionary.md` | Column-by-column description of the final datasets |
| `final_data/tabular_customer_churn.csv` | **Dataset 1, full:** 737,783 customers (147 MB) |
| `final_data/tabular_customer_churn_100k.csv` | **Dataset 1, sample:** 100,000 customers (opens in Excel) |
| `final_data/image_product_manifest.csv` | **Dataset 2:** list of 25,329 photos with labels and details |
| `final_data/images_sample/` | The 25,329 product photos |
| `code/tabular_analysis.py` | Charts + customer models |
| `code/image_analysis.py` | Charts + image models |
| `figures/` | All charts and result tables |
| `IS675_Project_Proposal_HM.pptx` / `.pdf` | Proposal presentation (13 slides) |

### If a CSV won't open
- The **full customer file** (147 MB, 737,783 rows) can freeze Numbers on a Mac. Open the **100k file** instead, or use Excel (File → Open) or Python.
- The **raw `.zip` files** must be unzipped first. The transactions file is ~3.5 GB unzipped, far too big for Excel; use Python.

---

## 16. How to rerun everything

**1. Build the datasets** (from the DL Project folder):
```bash
python3 build_datasets.py
```

**2. Link a customer to the products they bought** (Python):
```python
import pandas as pd

customers = pd.read_csv("final_data/tabular_customer_churn_100k.csv")
products  = pd.read_csv("final_data/image_product_manifest.csv", dtype={"article_id": str})

tx = pd.read_csv("transactions_train.csv.zip",
                 usecols=["t_dat", "customer_id", "article_id"],
                 dtype={"article_id": str})
tx["article_id"] = tx["article_id"].str.zfill(10)   # IDs need their leading 0
tx = tx[tx["t_dat"] >= "2020-02-23"]

linked = (tx.merge(customers, on="customer_id")     # add customer info + target
            .merge(products, on="article_id"))      # add photo path + label

# Example: return rate of buyers in each product group
print(linked.groupby("label")["buys_again_30d"].mean())
```

**3. Run the analysis:** `code/tabular_analysis.py` and `code/image_analysis.py`. The file paths at the top may need updating to match your computer.

---

## 17. Questions the professor might ask, and answers

**"Why H&M?"**
It's real data from one company, it's large (31.8M purchases, 1.37M customers, 105K photos), and it has both spreadsheet and image data that link through product IDs.

**"Are the two datasets really related?"**
Yes. Same company, same period, same products, joined through `article_id`. More importantly, the image model *produces* the labels the customer model *uses* to describe what each shopper likes.

**"Why is the customer AUC only 0.74?"**
Predicting human behavior is hard, and these are untuned baselines. We plan tuning, an LSTM on purchase sequences, and the full dataset. Even 0.74 is useful: ranking customers by risk beats sending everyone a discount.

**"Isn't 86% image accuracy easy?"**
The current task is the easy baseline. We'll move to **fine-grained product types** (over 100 look-alike classes), where neural networks and transfer learning really matter.

**"How do you avoid data leakage?"**
Features use only purchases **before Aug 23, 2020**; the target uses only purchases **after** it. The model never sees the answer in advance.

**"Why compare classic ML and neural networks?"**
To show when the extra complexity pays off. On images, the CNN clearly wins. On spreadsheet data, classic models are already as good and much faster.

**"What is the business value?"**
Targeted win-back offers instead of blanket discounts, and faster, more accurate product listings. Both lead to more repeat purchases.

**"Did removing label features hurt the customer model?"**
Only slightly (0.744 → 0.743), because visit counts overlap with them. But label features alone still reach 0.70 AUC, and buying across many categories is linked to a much higher return rate (12% vs 56%).

**"Can you share the data?"**
We share the Kaggle link and our code. The competition rules don't allow redistributing the raw files.

---

## 18. One-line summaries to remember

- **The project:** *"We help H&M get more repeat customers by predicting who will come back and by labeling products automatically from their photos."*
- **The link:** *"The image model labels the products, and those labels tell the customer model what each shopper likes. One model's output is the other's input."*
- **The data:** *"One retailer, four linked files: 31.8 million purchases, 1.37 million customers, 105,542 products, and 105,100 photos."*
- **The results so far:** *"Customer models reach 0.74 AUC before tuning; our CNN labels products correctly 86% of the time."*
- **The next step:** *"Tune the models, try transfer learning and LSTMs, and prove the link with the bridge test."*
