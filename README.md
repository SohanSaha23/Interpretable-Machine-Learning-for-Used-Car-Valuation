# Interpretable Machine Learning for Used-Car Valuation

Listing anomaly detection and ownership-cost estimation in the Indian used-car market.

Advanced Machine Learning semester project, Bennett University.
A dataset of used-car listings collected by us, and three models built on it:

1. **Fair-price model** - what a listing is worth, given the car and the market
2. **Red-flag detector** - listings whose price or details deserve a closer look
3. **Ownership-cost engine** - what the car will cost over the next three years

## What is (and isn't) in this repository

This repository holds the **code, notebooks, figures, the final trained model and the
documentation**. It does **not** include the dataset, the raw pages or any intermediate data:
those came from a third-party website whose Terms of Use do not allow redistribution, and they
contain seller location fields. Notebook outputs have been cleared for the same reason; the
figures in `figures/` show the results.

Headline result on the locked holdout (1,493 listings never used during development):
**median absolute error 7.6%, 61% of cars priced within 10%, R² 0.964 on log price**
(`results/final_holdout.csv`).

## Demo app

```bash
pip install -r requirements.txt
streamlit run app.py
```

Opens in the browser (http://localhost:8501). Three tabs:

- **Value a car**: pick brand, model, variant, year, kilometres, owners and city (optionally an
  asking price) and get the fair price with its usual range, red flags in plain words, why the
  model priced it that way (SHAP), the expected value over the next years, and the ownership cost.
- **Test cars the model never saw**: browse the 1,493 locked holdout listings and compare the
  model's price with the real asking price.
- **How it works**: pipeline, the one-time final test and the main figures.

The app reads `models/final_lgbm.txt` plus the local dataset in `data/v2/` and `data/svc/`,
which is not part of this repository, so it runs only on a machine that has the data. It needs
no internet connection. Logic is in `src/app_core.py`,
the car drawings in `src/car_art.py`.

## Project structure

```
src/         collection, cleaning and modelling code
notebooks/   the analysis, in the order below
data/        local only, not in this repository (raw pages, dataset, splits, logs)
models/      final LightGBM model and its feature declaration
results/     the one-time final test result
figures/     charts used in the report
docs/        data dictionary, terms-of-use review, task brief, report text
```

## How to reproduce

The collection steps are listed for transparency only. **Do not re-run them**: the source
site's Terms of Use prohibit automated collection (see "Data and ethics" below). Analysis
starts from the saved dataset in `data/v2/`.

```bash
pip install -r requirements.txt

# collection (already done once -- do not re-run)
python src/collect.py urls          # listing URLs from the published sitemap
python src/collect.py fetch         # save the pages (slow: 2-4 s per page)
python src/collect.py parse         # pages -> data/listings.csv
python src/extract_state.py         # embedded page data -> data/state_facts.csv
python src/clean.py                 # cleaning rules -> data/clean.csv
python src/phase_a.py               # build dataset v2, lock the holdout and the folds
```

Then run the notebooks in order. Every experiment is scored through `src/bench.py`, which
enforces the locked holdout, fixed cross-validation folds, a leak guard, and one shared
experiment log (`data/v2/experiments.csv`).

| Notebook | Purpose |
|---|---|
| `notebooks/eda.ipynb` | Exploratory analysis of the cleaned listings |
| `notebooks/model.ipynb` | First price model (superseded; kept as a record) |
| `notebooks/redflag.ipynb` | First red-flag detector (superseded) |
| `notebooks/ownership.ipynb` | First ownership-cost analysis (superseded) |
| `notebooks/experiments.ipynb` | Feature experiments E1-E9 on the locked benchmark |
| `notebooks/model_comparison.ipynb` | Model families, tuning and ensembles |
| `notebooks/final_model.ipynb` | Switch to the final model (E9) and update the declaration |
| `notebooks/interpretation_final.ipynb` | SHAP, permutation importance, partial dependence, NCR effect |
| `notebooks/redflag_final.ipynb` | Red-flag detector on the final model |
| `notebooks/ownership_final.ipynb` | Ownership-cost engine on the final model |
| `notebooks/holdout_test.ipynb` | The one-time final test on the locked holdout |

## Method, in brief

- **Data**: listing pages from a public used-car marketplace, collected through its published
  sitemap, respecting robots.txt, at 2-4 seconds per request, with an honest user-agent.
  Raw pages are kept locally and not redistributed.
- **Benchmark**: 15% of listings were locked away before any modelling and used exactly once,
  at the end. Every experiment ran on the same folds, and every result -- including the
  failures -- is in the experiment log.
- **Comparisons**: an improvement is claimed only if it wins on all five folds or exceeds two
  standard errors of the fold-to-fold differences. Gains smaller than the model's own
  seed-to-seed variation are reported as such.
- **Features**: no feature derived from the asking price, the platform's own valuation, or a
  listing's status may enter a model; a guard in `bench.py` enforces this.

## Results

See `results/final_holdout.csv` for the one-time final test. The full experiment log
(`data/v2/experiments.csv`) is kept with the local data. Column meanings are in
`docs/data_dictionary.csv`.

## Authors

Sohan Saha, Paranthamaselvan B, Tanni Saha Puja.
Guide: Dinesh Kumar.

## Data and ethics

Only publicly visible listing information was collected, through the site's published sitemap,
respecting robots.txt, at 2-4 seconds per request, with an honest user-agent. No personal data
(names, phone numbers) was extracted.

The site's Terms of Use were reviewed after collection (`docs/terms_review.md`). They prohibit
copying content or gathering data by automated means without permission, and allow personal,
non-commercial use only. Accordingly: no further crawling is done (`src/recrawl.py` must not be
run), the data is used only for this non-commercial academic project, and neither the raw pages
nor the dataset is published or redistributed. Seller location fields (`f_lat`, `f_lng`,
`locality`, `f_locality`) must be removed from anything shared. Where the site withholds data
from automated clients, that data was either collected by hand or left out; the crawler was
never disguised.
