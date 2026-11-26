"""
Worksheets for the manual (human) tasks, and the check that scores one of them.

    python make_manual_sheets.py sheets      create the two worksheets below
    python make_manual_sheets.py spotcheck   score the filled-in spot-check sheet

Creates in data/manual/:
  spotcheck_sheet.csv        30 random listings to re-check by hand against the live site
                             (measures how accurately our extraction matched the pages)
  data_dictionary.csv        one row per column of the dataset, with type, fill rate and an
                             example, ready for a plain-English description to be written in

Neither file is ever overwritten once it exists.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

import bench

OUT = Path("data/manual")
SPOT, DICT = OUT / "spotcheck_sheet.csv", OUT / "data_dictionary.csv"
CHECK_COLS = ["price", "km_driven", "year", "fuel", "transmission", "f_owner_no", "variant"]

DERIVED = {"age", "km_per_year", "log_price", "region", "city_group", "ncr_zone", "years_to_eol",
           "new_price", "new_price_source", "data_error", "age_months", "reg_month_known", "mfg_gap",
           "out_of_state", "insurance", "puc_status", "fitness_status", "insurance_status", "bh_series",
           "days_listed", "photo_span_days", "cng_kit", "dealer_id", "dealer_listings", "dealer_n_models",
           "reregistered", "age_eff", "age_months_eff", "years_to_eol_eff", "km_per_year_eff",
           "model_base", "generation", "unavailable"}


def source_of(col):
    if col.startswith("f_"):
        return "listing page (extracted)"
    if col in DERIVED:
        return "derived in code"
    return ""


def make_sheets():
    OUT.mkdir(parents=True, exist_ok=True)
    dev = bench.load_dev()

    if SPOT.exists():
        print(f"{SPOT} already exists -- not overwritten.")
    else:
        live = dev[dev["unavailable"].eq(0)]
        s = live.sample(30, random_state=bench.SEED).reset_index(drop=True)
        sheet = pd.DataFrame({"row": np.arange(1, len(s) + 1), "source_url": s["source_url"]})
        for c in CHECK_COLS:                       # what we hold, then a blank for what the page shows
            sheet["ours_" + c] = s[c].values
            sheet["site_" + c] = ""
        sheet["page_status"] = ""                  # ok / removed / changed
        sheet["notes"] = ""
        sheet.to_csv(SPOT, index=False, encoding="utf-8-sig")
        (OUT / "spotcheck_key.csv").write_text(s[["listing_id"]].assign(row=np.arange(1, len(s) + 1))
                                               .to_csv(index=False), encoding="utf-8")
        print(f"wrote {len(sheet)} rows -> {SPOT}")

    if DICT.exists():
        print(f"{DICT} already exists -- not overwritten.")
        return
    d = pd.read_csv(bench.DATASET, encoding="utf-8-sig", low_memory=False)
    dv = bench.load_dev()
    rows = []
    for c in list(d.columns) + [x for x in dv.columns if x not in d.columns and not x.startswith("Unnamed")]:
        col = dv[c] if c in dv else d[c]
        example = col.dropna()
        rows.append({"column": c, "type": str(col.dtype), "filled_%": round(col.notna().mean() * 100, 1),
                     "distinct_values": int(col.nunique()),
                     "example": str(example.iloc[0])[:60] if len(example) else "",
                     "source": source_of(c), "description": "", "unit": "", "notes": ""})
    pd.DataFrame(rows).to_csv(DICT, index=False, encoding="utf-8-sig")
    print(f"wrote {len(rows)} columns -> {DICT}")


def score_spotcheck():
    s = pd.read_csv(SPOT, encoding="utf-8-sig", dtype=str).fillna("")
    done = s[s["page_status"].str.strip().str.lower().isin(["ok", "changed"])]
    if len(done) < 5:
        print(f"only {len(done)} rows checked so far -- fill the sheet first")
        return
    print(f"{len(done)} listings re-checked by hand "
          f"({(s['page_status'].str.strip().str.lower() == 'removed').sum()} listings no longer on the site)\n")
    rows = []
    for c in CHECK_COLS:
        a, b = done["ours_" + c].str.strip(), done["site_" + c].str.strip()
        filled = b != ""
        if c in ("price", "km_driven", "year", "f_owner_no"):
            num = lambda x: pd.to_numeric(x.str.replace(r"[^\d.]", "", regex=True), errors="coerce")
            same = np.isclose(num(a), num(b), rtol=0.001, equal_nan=False)
        else:
            same = a.str.lower().str.replace(r"\s+", " ", regex=True) == b.str.lower().str.replace(r"\s+", " ", regex=True)
        rows.append({"field": c, "checked": int(filled.sum()),
                     "matches": int((same & filled).sum()),
                     "match_%": round((same & filled).sum() / max(filled.sum(), 1) * 100, 1)})
    r = pd.DataFrame(rows)
    print(r.to_string(index=False))
    print(f"\noverall: {r['matches'].sum()}/{r['checked'].sum()} field values matched "
          f"({r['matches'].sum() / max(r['checked'].sum(), 1) * 100:.1f}%)")
    num = lambda x: pd.to_numeric(x.str.replace(r"[^\d.]", "", regex=True), errors="coerce")
    diff = done[~np.isclose(num(done["ours_price"]), num(done["site_price"]), rtol=0.001, equal_nan=True)]
    if len(diff):
        print(f"\nrows where the price differs ({len(diff)}) -- check these first:")
        print(diff[["row", "source_url", "ours_price", "site_price", "notes"]].to_string(index=False))


if __name__ == "__main__":
    stage = sys.argv[1] if len(sys.argv) > 1 else ""
    {"sheets": make_sheets, "spotcheck": score_spotcheck}.get(stage, lambda: print(__doc__))()
