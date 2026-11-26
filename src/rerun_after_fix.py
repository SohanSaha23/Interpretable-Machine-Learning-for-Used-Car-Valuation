"""
Re-run every experiment after adding the data-error rule (price > 1.5 x new price).
Run once:  python rerun_after_fix.py

The old log and predictions are ARCHIVED, not deleted -- they're part of the record.
The locked split is untouched; only the flagged rows drop out of scoring.
"""
import shutil
import time

import numpy as np
import pandas as pd

import bench

stamp = time.strftime("%Y%m%d_%H%M")
if bench.LOG.exists():
    bench.LOG.rename(bench.V2 / f"experiments_before_error_fix_{stamp}.csv")
if bench.OOF_DIR.exists():
    shutil.move(str(bench.OOF_DIR), str(bench.V2 / f"oof_before_error_fix_{stamp}"))
print(f"old log and predictions archived (suffix {stamp})\n")

full = bench._full()
err = full[full["data_error"] == 1].assign(ratio=lambda d: d["price"] / d["new_price"])
print(f"data errors flagged: {len(err)} "
      f"({(err['holdout'] == 0).sum()} in dev, {(err['holdout'] == 1).sum()} in holdout)")
print(err[["brand", "model_base", "variant", "year", "price", "new_price", "ratio", "holdout"]]
      .sort_values("ratio", ascending=False).round(2).to_string(index=False))
print(f"\ndev set now: {len(bench.load_dev()):,} listings\n")

OLD_CAT = ["brand", "model_base", "variant", "generation", "fuel", "transmission",
           "city_group", "ncr_zone", "seller_type"]
OLD_NUM = ["age", "km_driven", "km_per_year", "owner_count", "engine_cc", "years_to_eol", "discounted"]
E1 = OLD_CAT + OLD_NUM + ["f_new_price_variant"]
E1b = E1 + ["f_new_price_model_min"]
L = bench.lgbm_factory()

bench.log_references()
bench.evaluate("peer baseline (model+year median)", lambda: bench.PeerBaseline(),
               ["brand", "model_base", "year"], cat=["brand", "model_base"])
for scheme in ["random", "group"]:
    bench.evaluate("M1 original LightGBM", L, OLD_CAT + OLD_NUM, cat=OLD_CAT, scheme=scheme,
                   notes="Model 1 as built before Phase B: the official starting point")
    bench.evaluate("E1 + new price (variant)", L, E1, cat=OLD_CAT, scheme=scheme)
    bench.evaluate("E1b + new price (variant + model min)", L, E1b, cat=OLD_CAT, scheme=scheme)
    bench.evaluate("E2 retained-value target", L, E1, cat=OLD_CAT, offset="new_price", scheme=scheme,
                   notes="target = log(price / new price)")
    bench.evaluate("E2b retained-value + model min", L, E1b, cat=OLD_CAT, offset="new_price",
                   scheme=scheme, notes="E2 target with E1b features: base for Experiment 3")

print("\n" + bench.show_log().to_string(index=False))

print("\n--- are the differences real? ---")
for a, b in [("M1 original LightGBM [random]", "E1 + new price (variant) [random]"),
             ("E1 + new price (variant) [random]", "E1b + new price (variant + model min) [random]"),
             ("E1b + new price (variant + model min) [random]", "E2b retained-value + model min [random]"),
             ("E2 retained-value target [random]", "E2b retained-value + model min [random]")]:
    print(); bench.compare(a, b)
