"""
Phase A -- lock the benchmark. Run once:   python phase_a.py

1. Builds data/v2/dataset.csv   = clean.csv + facts (f_ columns) + 'unavailable' flag
          data/v2/benchmark.csv = CarDekho's own valuations (b_)   -- never features
          data/v2/status.csv    = status/history (s_)              -- never features
2. Locks data/v2/splits.csv: 15% holdout + 5 fixed CV folds (+ grouped-by-model folds).
   Once written, the split is NEVER regenerated.
3. Logs the reference scores every later experiment is compared against.

Safe to re-run: the dataset is rebuilt deterministically, the split is kept, and
anything already logged is skipped.
"""

import json
import time

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, StratifiedKFold, train_test_split

import bench
from bench import V2, DATASET, SPLITS, BENCH, STATUS, SEED

V2.mkdir(parents=True, exist_ok=True)

# ------------------------------------------------------------------ 1. dataset v2
clean = pd.read_csv("data/clean.csv", encoding="utf-8-sig", low_memory=False)
state = pd.read_csv("data/state_facts.csv", encoding="utf-8-sig", low_memory=False)

f_cols = [c for c in state if c.startswith("f_")]
b_cols = [c for c in state if c.startswith("b_")]
s_cols = [c for c in state if c.startswith("s_")]

status = state[["listing_id"] + s_cols].copy()
status["unavailable"] = (status["s_availability"].eq("OutOfStock")
                         | status["s_buttons"].astype(str).str.contains("sold", case=False)
                         | status["s_is_booked"].eq(1) | status["s_is_inactive"].eq(1)).astype(int)

data = (clean.merge(state[["listing_id"] + f_cols], on="listing_id", how="inner", validate="1:1")
             .merge(status[["listing_id", "unavailable"]], on="listing_id", how="left"))
data["discounted"] = data["discounted"].astype(str).str.lower().eq("true").astype(int)
data.to_csv(DATASET, index=False, encoding="utf-8-sig")
state[["listing_id"] + b_cols].to_csv(BENCH, index=False, encoding="utf-8-sig")
status.to_csv(STATUS, index=False, encoding="utf-8-sig")
print(f"dataset v2: {len(data):,} listings, {len(data.columns)} columns "
      f"({len(f_cols)} new fact columns); {data['unavailable'].sum()} flagged unavailable")

# ------------------------------------------------------------------ 2. lock the split
if SPLITS.exists():
    sp = pd.read_csv(SPLITS)
    missing = set(data["listing_id"]) - set(sp["listing_id"])
    if missing:
        raise SystemExit(f"{len(missing)} listings in the dataset are not in the locked split. "
                         "The split must not change -- investigate before continuing.")
    meta = json.loads((V2 / "splits_meta.json").read_text())
    print(f"split already locked on {meta['created']} -- keeping it "
          f"({(sp['holdout'] == 1).sum():,} holdout / {(sp['holdout'] == 0).sum():,} dev)")
else:
    ids = data["listing_id"].values
    price_bin = pd.qcut(data["log_price"], 10, labels=False).values
    dev_ids, hold_ids = train_test_split(ids, test_size=0.15, random_state=SEED, stratify=price_bin)
    sp = pd.DataFrame({"listing_id": ids})
    sp["holdout"] = sp["listing_id"].isin(hold_ids).astype(int)
    sp["fold"] = -1
    sp["group_fold"] = -1
    dev = data[sp["holdout"].values == 0].reset_index(drop=True)
    dev_idx = np.where(sp["holdout"].values == 0)[0]
    skf = StratifiedKFold(5, shuffle=True, random_state=SEED)
    for k, (_, te) in enumerate(skf.split(dev, pd.qcut(dev["log_price"], 10, labels=False))):
        sp.loc[dev_idx[te], "fold"] = k
    for k, (_, te) in enumerate(GroupKFold(5).split(dev, groups=dev["model_base"])):
        sp.loc[dev_idx[te], "group_fold"] = k
    sp.to_csv(SPLITS, index=False)
    (V2 / "splits_meta.json").write_text(json.dumps({
        "created": time.strftime("%Y-%m-%d %H:%M"), "seed": SEED, "holdout_share": 0.15,
        "n_total": len(sp), "n_holdout": int(sp["holdout"].sum()),
        "stratified_by": "price decile", "folds": 5}, indent=1))
    print(f"split LOCKED: {sp['holdout'].sum():,} holdout / {(sp['holdout'] == 0).sum():,} dev, "
          f"5 folds (random, price-stratified) + 5 grouped-by-model folds")

# ------------------------------------------------------------------ 3. reference scores
print("\nReference scores on the dev set (holdout untouched):")
bench.log_references()
dev = bench.load_dev()
bm = dev[["listing_id"]].merge(pd.read_csv(BENCH, encoding="utf-8-sig"), on="listing_id", how="left")
lo, hi = bm["b_range_min"].values, bm["b_range_max"].values
p = dev["price"].values
ok = ~np.isnan(lo)
print(f"   CarDekho range contains the asking price for {np.mean((p[ok] >= lo[ok]) & (p[ok] <= hi[ok])) * 100:.1f}% "
      f"of dev listings; median width {np.median((hi[ok] - lo[ok]) / ((hi[ok] + lo[ok]) / 2)) * 100:.1f}%")

print("\nBaselines (same features as the original Model 1, now on the locked folds):")
OLD_CAT = ["brand", "model_base", "variant", "generation", "fuel", "transmission",
           "city_group", "ncr_zone", "seller_type"]
OLD_NUM = ["age", "km_driven", "km_per_year", "owner_count", "engine_cc", "years_to_eol", "discounted"]
bench.evaluate("peer baseline (model+year median)", lambda: bench.PeerBaseline(),
               ["brand", "model_base", "year"], cat=["brand", "model_base"])
bench.evaluate("M1 original LightGBM", bench.lgbm_factory(), OLD_CAT + OLD_NUM, cat=OLD_CAT,
               notes="Model 1 as built before Phase B: the official starting point")
bench.evaluate("M1 original LightGBM", bench.lgbm_factory(), OLD_CAT + OLD_NUM, cat=OLD_CAT,
               scheme="group", notes="unseen-model stress test")

print("\nExperiment log so far:")
print(bench.show_log().to_string(index=False))
