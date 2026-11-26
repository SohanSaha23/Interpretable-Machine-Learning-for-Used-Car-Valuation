"""
Three checks on data/state_facts.csv before locking the benchmark.
Run: python check_state.py   (reads local files only)
"""
import numpy as np
import pandas as pd

pd.set_option("display.width", 160); pd.set_option("display.max_columns", 20)
s = pd.read_csv("data/state_facts.csv", encoding="utf-8-sig", low_memory=False)
c = pd.read_csv("data/clean.csv", encoding="utf-8-sig", low_memory=False)
d = c[["listing_id", "price", "year", "km_driven", "owner_count"]].merge(s, on="listing_id", how="inner")
print(f"{len(d):,} listings in both files\n")

# ---------------------------------------------------------------- 1. status
print("=" * 70, "\n1. LISTING STATUS (without the 'active' field)\n")
print("what the 'active' field actually holds:", s["s_active"].value_counts(dropna=False).to_dict())
flags = pd.DataFrame({
    "out_of_stock": d["s_availability"].eq("OutOfStock"),
    "sold_button": d["s_buttons"].astype(str).str.contains("sold", case=False),
    "booked": d["s_is_booked"].eq(1),
    "inactive": d["s_is_inactive"].eq(1),
})
d["unavailable"] = flags.any(axis=1)
print(flags.mean().mul(100).round(1).to_string())
print(f"any of these: {d['unavailable'].mean() * 100:.1f}%  ({d['unavailable'].sum()} listings)")
print("\nhow they overlap (rows = number of signals raised):")
print(flags.sum(axis=1).value_counts().sort_index().to_string())

# ---------------------------------------------------------------- 2. year
print("\n" + "=" * 70, "\n2. WHICH YEAR IS clean.csv USING?\n")
mfg_col = d["f_ov_year_of_manufacture"] if "f_ov_year_of_manufacture" in d else pd.Series(np.nan, index=d.index)
d["mfg_year"] = pd.to_numeric(mfg_col.astype(str).str.extract(r"(\d{4})")[0], errors="coerce")
cmp = pd.DataFrame({
    "clean year == f_model_year": d["year"] == d["f_model_year"],
    "clean year == year of manufacture": d["year"] == d["mfg_year"],
    "clean year == registration year": d["year"] == d["f_reg_year"],
    "manufacture == registration": d["mfg_year"] == d["f_reg_year"],
})
print(cmp.mean().mul(100).round(1).to_string())
gap = (d["f_reg_year"] - d["mfg_year"]).value_counts().sort_index()
print("\nregistration year minus manufacture year:", gap.to_dict())
mism = d.loc[d["year"] != d["f_model_year"],
             ["year", "f_model_year", "mfg_year", "f_reg_year", "f_reg_month", "f_model_name"]]
print(f"\nexamples where clean year != f_model_year ({len(mism)}):")
print(mism.head(12).to_string(index=False))

# ---------------------------------------------------------------- 3. benchmark
print("\n" + "=" * 70, "\n3. CARDEKHO'S VALUATION vs ASKING PRICE\n")
b = d.dropna(subset=["b_range_min", "b_range_max"]).copy()
b["mid"] = (b["b_range_min"] + b["b_range_max"]) / 2
b["pos"] = np.select([b["price"] < b["b_range_min"], b["price"] > b["b_range_max"]],
                     ["asking BELOW range", "asking ABOVE range"], "inside range")
print(b["pos"].value_counts(normalize=True).mul(100).round(1).to_string())
err = (b["mid"] / b["price"] - 1) * 100
print(f"\nmidpoint vs asking price: median error {err.abs().median():.1f}%, "
      f"within 10% for {(err.abs() <= 10).mean() * 100:.1f}%, "
      f"median SIGNED error {err.median():+.1f}%  (positive = valuation above asking)")
if b["b_pu_avg"].notna().any():
    e2 = (b["b_pu_avg"] / b["price"] - 1) * 100
    print(f"puAvg vs asking price:    median error {e2.abs().median():.1f}%, "
          f"median signed {e2.median():+.1f}%")
print("\nour Model 1 for comparison (out-of-fold): median error 9.3%, within 10% for 52.7%")
print("\nbadge vs where the asking price sits:")
print(pd.crosstab(b["b_price_badge"].fillna("(none)"), b["pos"]).to_string())

# ---------------------------------------------------------------- extras
print("\n" + "=" * 70, "\nOTHER NEW FIELDS\n")
print("insurance:", s["f_ov_insurance"].value_counts(dropna=False).head(8).to_dict())
if "f_ov_alternate_fuel" in s:
    print("alternate fuel:", s["f_ov_alternate_fuel"].value_counts().head(5).to_dict())
own = pd.to_numeric(d["owner_count"], errors="coerce")
print(f"owner count agrees with f_owner_no: {(own == d['f_owner_no']).mean() * 100:.1f}% "
      f"(clean.csv has it for {own.notna().mean() * 100:.1f}%, new source for {d['f_owner_no'].notna().mean() * 100:.1f}%)")
