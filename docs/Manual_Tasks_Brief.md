# Manual tasks — ML project (used-car dataset)

These five tasks are all yours. They're the parts a person has to do by hand — reading pages, judging listings, writing descriptions — and each one feeds directly into the project.

**There's no deadline on these.** A week, two weeks, whatever suits you. Accuracy matters far more than speed: every one of these becomes a number or a statement in the report, so a rushed guess is worse than a blank left for later.

**Rules that apply to all five**

- Never invent or guess a value. If you can't find it, leave it **blank** and say why in the `notes` column.
- Don't add, delete or reorder rows, and don't rename columns.
- Save as CSV with the same filename. If Excel warns about the format, choose **Yes / Keep current format**.
- Save often, and stop whenever you like — all of these can be done in short sittings.
- If something about a sheet looks wrong, ask Sohan rather than working around it.

**Suggested order** (roughly 7–8 hours in total, spread however you like)

| # | Task | Time | Why this order |
|---|---|---|---|
| 1 | Service costs | ~1 hour | Unblocks the ownership-cost part of the project |
| 2 | Terms of Use review | ~30 min | Short, and we need to know early if it raises anything |
| 3 | Data-quality spot check | ~45 min | Quick, self-contained |
| 4 | Red-flag labelling | ~2 hours + a short re-check later | The longest; best done across several sittings |
| 5 | Data dictionary | ~3 hours | Can be done in pieces at any time |

---

## Task 1 — Collect 5-year service costs for 40 car models

**File:** `ML_PROJECT\data\svc\service_manual.csv` — open it in Excel.

Each row is one car model and already has a link in the `open_this_page` column.

**For each row:**

1. Copy the link into your browser and open it.
2. If the page shows a **city selector**, set it to **Delhi** — service costs vary by city and we need all 40 rows measured the same way.
3. Find the total that reads like *"Approximate Service Cost for [car] in 5 year ₹27,584"*.
4. The page has a fuel selector (**"Select Engine/Fuel Type"**) with options like Petrol, Diesel, CNG. Click each one in turn — the total changes — and record each figure in its own column: `petrol_5yr_rs`, `diesel_5yr_rs`, `cng_5yr_rs`.
5. Leave a column **blank** if that fuel isn't offered for that model. Don't put 0 or "NA".
6. If the page shows a period other than 5 years, put the number of years in `years_if_not_5`.
7. If the page won't open, or shows no service costs at all, leave the cost columns blank and write what you saw in `notes` (for example "page not found" or "no cost shown").

**Typing the numbers:** digits only — `27584`, not `₹27,584` or `27,584`. No currency symbols, no commas, no decimals.

**Example rows:**

| brand | model_base | petrol_5yr_rs | diesel_5yr_rs | cng_5yr_rs | years_if_not_5 | notes |
|---|---|---|---|---|---|---|
| Maruti | Baleno | 26446 | | 27584 | | |
| Hyundai | Creta | 31200 | 38500 | | | |
| Tata | Nexon | 29800 | 34100 | | 4 | page showed a 4-year total |
| Ford | EcoSport | | | | | page not found (model discontinued) |

**Don't change** the `brand`, `model_base`, `listings` or `open_this_page` columns.

**Accuracy check:** tell Sohan when you're done. He'll redo 3 rows himself and compare with yours — an independent check, which we report as a data-quality measure. If any differ, you'll both look at that row again.

---

## Task 2 — Terms of Use review

**File to create:** `ML_PROJECT\data\docs\terms_review.md` (create the `docs` folder if it isn't there; Notepad or any text editor is fine).

**What this is for:** we collected our data from CarDekho's public pages. The report has to state that we checked their rules and followed them. Someone needs to actually read the terms and write down what they say.

**Steps:**

1. Go to cardekho.com and find the **Terms of Use** (usually linked at the bottom of the page).
2. Read the sections about: automated access, crawlers, bots or scraping; copying, reproducing or storing content; and permitted use of the site.
3. Create the file and record:
   - The exact URL of the terms
   - The date you read them
   - **Short quotes** (one or two sentences each) of the clauses about automated access or copying — quote them exactly, don't paraphrase
   - Whether anything appears to prohibit what we did
4. End with one or two sentences on whether our collection fits. For context, what we did: crawled public listing pages slowly (2–4 seconds between requests), followed their robots.txt, identified our crawler honestly as an academic project, used the data only for a university project, and did not republish their pages.

**Template:**

```
# CarDekho Terms of Use — review

URL: <paste the exact link>
Date read: <date>
Read by: <your name>

## Clauses about automated access / crawling
"<short exact quote>"

## Clauses about copying or reuse of content
"<short exact quote>"

## Anything else relevant
<notes>

## Conclusion
<one or two sentences>
```

**Important:** if anything in the terms appears to prohibit automated collection, **tell Sohan straight away** and stop. We'd rather report that honestly than pretend we didn't notice.

---

## Task 3 — Data-quality spot check (30 listings)

**File:** `ML_PROJECT\data\manual\spotcheck_sheet.csv`

**What this is for:** our program read thousands of pages automatically. This checks it read them correctly, by comparing 30 of them against what the site actually shows.

**For each row:**

1. Open the link in `source_url`.
2. Each field appears twice: `ours_price` is what our data holds, `site_price` is for what the page shows. Fill in every `site_…` column by **copying exactly what's on the page**.
3. Fill `page_status` with one of:
   - `ok` — page opens and the details match
   - `changed` — page opens but something differs (price reduced, km updated)
   - `removed` — page no longer exists (leave the `site_…` columns blank)
4. If something differs, say what in `notes`.

**Typing the numbers:** digits only, as in Task 1. For text fields (fuel, transmission, variant), copy the wording from the page.

**Example rows:**

| row | ours_price | site_price | ours_km_driven | site_km_driven | ours_fuel | site_fuel | page_status | notes |
|---|---|---|---|---|---|---|---|---|
| 1 | 457000 | 457000 | 148200 | 148200 | Petrol | Petrol | ok | |
| 2 | 613000 | 599000 | 60000 | 60000 | Diesel | Diesel | changed | price reduced since we collected it |
| 3 | 289000 | | 95000 | | Petrol | | removed | listing no longer available |

Tell Sohan when it's done — he runs a script that scores it.

---

## Task 4 — Label listings for the red-flag model

**File:** `ML_PROJECT\data\v2\label_sheet_final.csv` — about 120 listings.

**Before you start:** **do not open `label_key_final.csv`.** It reveals which listings our model flagged, and if you see it, your labels can't be used to test the model.

**What this is for:** our model flags listings that look risky to a buyer. Your labels tell us how often it's right. That only works if you judge each listing *without* knowing what the model thought — which is why the sheet is shuffled and shows no scores.

**For each row:**

1. Open the link in `source_url`.
2. Read the whole listing: price, kilometres, year, owners, description, photos.
3. Decide **only from what's on the page**. Don't contact the seller.
4. Write one of these four words in the `label` column:

| Label | Use when | Examples |
|---|---|---|
| `ok` | Everything is plausible, or a low price has an obvious reason | 12-year-old car at ₹1.6 lakh with 1.4 lakh km — simply old and heavily used |
| `suspicious` | Something a buyer should worry about | Price far below similar cars with no reason given; photos showing a different car, colour or model; kilometres that don't fit the car's age or condition; wording pushing urgency or an advance payment; the same photos you've already seen on another listing |
| `data_error` | The listing contradicts itself or is clearly mistyped | ₹77.5 lakh on a Tata Tiago EV (should be ₹7.75 lakh); 0 km on a 10-year-old car; a year or variant that doesn't match the title |
| `gone` | The page no longer exists, or shows "sold" | Removed listing |

5. Always write a short reason in the `notes` column. This matters as much as the label.
   - Useful: *"photos show a silver car, listing says white"*, *"₹3.2L vs ₹5–6L for similar Swifts, no reason given"*, *"2018 car showing 9,000 km — unusually low"*
   - Not useful: *"looks fine"*, *"strange"*

**Judging price:** you don't need to know the market. If a listing looks reasonable on its own terms, mark it `ok`. Only mark `suspicious` on price when something on the page makes the price hard to explain.

**Pace:** about 2 hours in total; 20–30 listings per sitting is plenty. Judgement gets sloppy when you push through it all at once, and that shows up in the results.

**Afterwards — a short consistency re-check.** When you've finished, tell Sohan. A few days later he'll send you a small file with **20 of the same listings**, shuffled, with no labels. Label them again without looking at your first answers. How often you agree with yourself is a real measure of how reliable the labelling is, and it goes in the report exactly as it comes out — so don't try to remember what you said the first time.

---

## Task 5 — Data dictionary (89 columns)

**File:** `ML_PROJECT\data\manual\data_dictionary.csv`

**What this is for:** the report must explain every column in our dataset so someone else could reuse it. The technical details (type, fill rate, an example value) are already filled in. You write the plain-English part.

**For each row, fill three columns:**

1. **`description`** — one sentence a non-technical person would understand. Say what it *means*, not what it's called.
2. **`unit`** — for example `rupees`, `km`, `years`, `0/1`, or leave blank for text.
3. **`source`** — one of:
   - `listing page (extracted)` — read from the car's listing page (already filled for most)
   - `derived in code` — calculated by us from other columns (already filled for most)
   - `model output` — produced by our model

**Examples:**

| column | example | description | unit | source |
|---|---|---|---|---|
| km_driven | 76082 | Distance the car has been driven, as stated in the listing | km | listing page (extracted) |
| f_owner_no | 2 | How many people have owned the car before | count | listing page (extracted) |
| years_to_eol_eff | 8 | Years left before the Delhi-NCR age limit for this fuel type (10 years for diesel, 15 for petrol), counted from the car's original registration | years | derived in code |
| f_certified | 1 | Whether the platform certifies this listing (1 = yes, 0 = no) | 0/1 | listing page (extracted) |
| city_group | Delhi NCR | The market the car is being sold in; nearby cities are grouped together (Delhi, Gurgaon and Noida all count as Delhi NCR) | — | derived in code |

**If you don't know what a column means**, leave `description` blank and write your question in `notes`. Don't guess — Sohan and I will fill those in. A guessed description is worse than a blank one, because nobody can tell it was a guess.

This one is easy to do in pieces — 15–20 columns at a time is fine.

---

## One last thing

The viva examines every member on the **whole** project, not just their own part. As you finish each task, ask Sohan to show you the notebook that uses it: the service costs feed the ownership-cost calculator, your labels test the red-flag model, the spot check is our evidence that the data is accurate, and the data dictionary is what makes the dataset reusable by anyone else.
