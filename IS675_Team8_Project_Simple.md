# Keep Them Coming Back
### Our project in simple words

**Team 8:** Ojas Suratkar, Riya Pradhan, Pranaykumar Panchal, Vidhi Doshi
**Class:** IS 675

---

## The big idea

Imagine you run an online clothing store like H&M.

Your store does best when customers **keep coming back** to buy again. A customer who shops once and disappears is worth far less than one who returns every few weeks.

Our project helps the store get more repeat customers, from two sides:

1. **The customers:** figure out which shoppers are likely to come back, and which ones are drifting away.
2. **The products:** make sure every product is correctly labeled, so customers can find what they want.

---

## The store we studied

We used real shopping data shared publicly by **H&M**, the clothing company. It covers two years of shopping (2018 to 2020) and includes:

- **Over 31 million purchases:** who bought what, and when
- **About 1.4 million customers**
- **About 105,000 products**
- **A photo of almost every product**

Customers are anonymous. There are no names, emails or addresses, just a code for each person.

---

## Our two datasets: what they are and why we chose them

The class asked for **two kinds of data**: one in rows and columns (like a spreadsheet), and one that isn't (like pictures or text). We built one of each from the H&M data.

### Dataset 1: The customer table (spreadsheet data)

- **What it is:** a big table with **one row for each customer**, about 738,000 customers.
- **What's in each row:** a short summary of that person's shopping. When they last shopped, how often, how much they spent, online or in store, what kinds of clothes they buy, their age, and whether they get H&M's newsletter.
- **What we want to predict:** did this customer shop again in the following month? Yes or no.
- **How we made it:** we took the 31 million purchases and boiled them down into one summary per customer, then added basic customer details.

**Why this dataset:**
- It's **real shopping behavior** from a real company, not made-up data.
- It's **big**, which gives the computer plenty of examples to learn from.
- It answers a question every store cares about: **who is about to stop shopping with us?**

### Dataset 2: The product photos (image data)

- **What it is:** about **25,000 product photos**, each with a label saying what kind of product it is.
- **What we want to predict:** looking only at the photo, what category is this product? (Shoes, dress, swimwear and so on, 9 categories in total.)
- **How we made it:** H&M has a photo for almost every product. We picked up to 3,000 photos from each category so every category is fairly represented.

**Why this dataset:**
- **Labeling products is a real, everyday job** at H&M, and doing it by hand is slow.
- Clean, professional photos make it **practical** for a class project.
- It comes from the **same store, the same years and the same products** as the customer table.

### Why these two together
- **Same company:** both come from H&M.
- **Same time period:** both cover the same years.
- **Same products:** every photo is a product that customers in our table actually could buy, and both share the same product codes.
- **Same goal:** both help the store get more repeat customers.

---

## Problem 1: Which customers will come back?

### The situation
In our data, only about **1 in 4** customers bought something again within a month. Most didn't come back that quickly.

The usual fix is to send everyone a discount coupon. But that wastes money on people who were going to shop anyway.

### What we did
We taught the computer to look at each customer's past shopping and predict: **"Will this person shop again in the next month?"**

It looks at things like:
- How long ago they last shopped
- How often they shop
- How much they spend
- Whether they shop online, in store, or both
- What kinds of clothes they buy

### What we learned
- **People who shopped recently are much more likely to come back.** Almost half of those who shopped in the past week came back, but only about 1 in 8 of those who hadn't shopped in months.
- **Frequent shoppers are the most loyal.** Customers who shopped 11 or more times in six months came back about 8 times out of 10.
- **People who shop both online and in store come back the most.**

### Why it helps the store
Instead of sending discounts to everyone, the store can send them only to customers who are about to drift away. That means **less wasted money and more customers won back**.

---

## Problem 2: What is this product?

### The situation
Every product needs a label like "Shoes", "Dress" or "Swimwear". Labels are how customers find things when they search or filter on the website.

H&M has over 100,000 products, and new ones arrive every week. Today, people label them by hand. That's slow, and mistakes happen. A product with a wrong label might never be found.

### What we did
We taught the computer to **look at a product photo and name what it is**, the way a person would.

We showed it about 25,000 product photos across 9 categories:
Accessories, Dresses & full-body outfits, Trousers & skirts, Tops, Shoes, Swimwear, Underwear, Socks & tights, and Nightwear.

### What we learned
- The computer already gets it **right about 86% of the time**.
- **Shoes are the easiest** to recognize.
- **Nightwear, swimwear and underwear are the hardest**, because they look alike.

### Why it helps the store
New products get labeled the moment they're photographed, so they show up in search, recommendations and emails sooner, with fewer mistakes.

---

## How the two problems connect

At first these might look like two separate projects. They aren't. Here's why.

### A store only knows what you bought through its labels
When you buy something, the store's system doesn't see "a cute yellow skirt". It sees a product number. The only way it knows that number is a skirt is the label.

### What you buy tells the store how loyal you are
Our data showed this clearly:
- People who buy just **one kind** of item (only socks, say) came back about **1 time in 8**.
- People who buy **many kinds** of items (tops, trousers, shoes, swimwear) came back more than **half the time**.

The store can only see this because of the labels.

### So the two problems feed each other

**Product photo → the computer labels it → the store sees what each customer likes → it predicts who will come back → it sends the right offer**

The photo-labeling part keeps the store's information accurate. The customer part uses that information to bring people back.

### A simple comparison
Think of a librarian.
- **Labeling products** is like putting the right label on every new book.
- **Predicting returning customers** is like noticing which readers are about to stop visiting.

Good labels help readers find books they love, and they tell the librarian what each reader enjoys. That makes it easier to bring a reader back with the right suggestion.

---

## Being careful about the link

Our professor reminded us to **be cautious** when claiming the two datasets are linked. That's good advice, so here is exactly what we can and can't say.

### How the datasets actually link

They connect through the **product code**. Every purchase in the customer data records which product was bought, and every photo belongs to one of those products. So we can follow the trail:

**customer → what they bought (product code) → that product's photo and label**

That's a real, checkable connection, not just "same company".

### What we CAN say
- Both datasets come from the **same store, period and products**, and they join through the product code.
- The customer table **uses product labels** to describe what each person buys ("buys from 4 categories", "favourite category: dresses").
- In our data, people who buy **many kinds** of items came back **much more often** than people who buy one kind.

### What we should NOT claim
- **That labels cause customers to come back.** Buying many kinds of items goes *together with* coming back, but that doesn't prove one causes the other. Loyal shoppers may simply buy more of everything.
- **That the photo model already improves the customer predictions.** We haven't tested that yet. It's the plan for the final project.
- **That labels are essential to the customer predictions today.** When we removed the label-based information from the customer prediction, its quality **barely changed**, because how often someone shops already tells a similar story. Label information on its own still predicts who returns fairly well, but it overlaps with other information.
- **That the two problems are the same problem.** One is about **people** (will they return?) and the other is about **products** (what is this?). They support each other, but they answer different questions.

### Other limits to keep in mind
- The photo set covers **about 25,000 of H&M's 105,000 products**. Purchases of other products don't connect to a photo in our sample.
- The photo model learns from **photos alone**. It never sees customer information.
- The customer data comes from **2020**, a year when shopping habits were unusual, so results may not carry over exactly to other years.

### How we'll test the link properly
Instead of just saying the datasets are connected, we'll **check it**:
1. Use our photo model to label products automatically.
2. Rebuild each customer's summary using those automatic labels instead of H&M's hand-made ones.
3. See whether the "who will come back" predictions stay just as good.

- **If they do:** we've shown the photo model can replace hand-labeling without hurting customer predictions. That's a real, measured link.
- **If they don't:** that's still a useful finding, and we'll report it honestly.

### The careful way to say it
> *"Our two datasets come from the same store and connect through product codes. The photo model creates the product labels that the customer data relies on. We found that buying across many categories goes hand in hand with coming back, but we don't claim it causes it, and we'll test the connection directly in the final project."*

---

## How image labeling helps keep customers

1. **Customers find what they're looking for.** Correct labels mean search works. Failed searches drive people away.
2. **Better suggestions.** If something is sold out, the store can suggest a similar item instead of a dead end.
3. **More relevant emails.** If the store knows you love dresses, it shows you new dresses, not random items.
4. **New items appear faster.** Fresh products every visit give people a reason to keep coming back.
5. **Better predictions.** Accurate labels mean the store understands its customers better and can win back the right ones.

---

## What comes next

For the final project, we plan to:

- **Improve both predictions** with more careful fine-tuning and more advanced techniques.
- **Make the photo task harder and more useful:** tell apart similar items (a T-shirt vs a blouse vs a top), not just broad categories.
- **Prove the connection:** swap the store's hand-made labels for the labels our computer creates, and check whether the "who will come back" predictions stay just as good. If they do, the store wouldn't need to label products by hand at all.
- **Stretch goal:** learn which kinds of products bring customers back, so the store can predict from a product's photo whether it's likely to build loyal shoppers.

---

## Using the data responsibly

- The data is shared by H&M **for learning and research**, which is exactly how we're using it.
- We **don't share the original files**. Anyone who wants them can download them from Kaggle after agreeing to the rules.
- Customers are anonymous, and prices are disguised.

---

## The project in one sentence

> **We help H&M keep customers coming back: the computer labels products from their photos, and those labels help predict which shoppers will return, so the store can bring them back with the right offer.**
