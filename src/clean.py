"""
Clean the scraped listings and prepare model-ready features.

Run:   python clean.py
Needs: pip install pandas

Reads   data/listings.csv
Writes  data/clean.csv        model-ready rows
        data/rejections.csv   every dropped row with the reason
        data/funnel.csv       row counts after each step (for the report)

Principle: remove IMPOSSIBLE values, keep SUSPICIOUS ones.
A price that is merely far below market is left in -- that is what the
red-flag model is meant to detect.
"""

import re
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path("data")
IN_CSV = DATA / "listings.csv"
OUT_CSV = DATA / "clean.csv"
REJECT_CSV = DATA / "rejections.csv"
FUNNEL_CSV = DATA / "funnel.csv"

# Hard sanity bounds -- values outside these are data errors, not deals.
PRICE_MIN, PRICE_MAX = 25_000, 20_000_000       # Rs 25k to Rs 2 crore
YEAR_MIN = 1995
KM_MAX = 500_000
KM_PER_YEAR_MAX = 100_000                        # >100k km every year is implausible

MIN_CITY_LISTINGS = 50                           # rarer cities become "Other"

REGIONS = {
    "Delhi NCR": {"new delhi", "delhi", "gurgaon", "gurugram", "noida",
                  "greater noida", "ghaziabad", "faridabad"},
    "Mumbai MMR": {"mumbai", "thane", "navi mumbai"},
}
CITY_ALIASES = {"bengaluru": "Bangalore", "gurugram": "Gurgaon", "delhi": "New Delhi"}

# Finer NCR zoning to test whether the end-of-life price effect weakens with
# distance from Delhi. Town names as they appear in listings; extend if you
# spot more NCR towns in the "Other" group.
NCR_ZONES = {
    "Delhi": {"new delhi", "delhi"},
    "NCR core": {"gurgaon", "gurugram", "noida", "greater noida", "ghaziabad", "faridabad"},
    "NCR outer": {"sonipat", "panipat", "rewari", "bhiwani", "rohtak", "jhajjar",
                  "bahadurgarh", "palwal", "hodal", "karnal", "jind", "meerut",
                  "hapur", "bulandshahr", "khurja", "baghpat", "muzaffarnagar",
                  "shamli", "alwar", "bhiwadi", "bharatpur", "dharuhera",
                  "charkhi dadri", "narnaul", "mahendragarh", "nuh"},
}
BRAND_ALIASES = {"maruti suzuki": "Maruti", "mercedes": "Mercedes-Benz",
                 "mercedes benz": "Mercedes-Benz", "land": "Land Rover",
                 "mg": "MG", "bmw": "BMW"}

funnel = []
rejections = []


def step(df, name):
    funnel.append({"step": name, "rows": len(df)})
    print(f"  {name:<34} {len(df):>6}")


def reject(df, mask, reason):
    """Split off rows matching mask, record why, return the rest."""
    bad = df[mask].copy()
    if len(bad):
        bad["reject_reason"] = reason
        rejections.append(bad)
    return df[~mask].copy()


def norm_text(s):
    return re.sub(r"\s+", " ", str(s)).strip() if pd.notna(s) else ""


def norm_brand(b):
    b = norm_text(b)
    return BRAND_ALIASES.get(b.lower(), b.title() if b.islower() else b)


def norm_city(c):
    c = norm_text(c).replace("-", " ")
    return CITY_ALIASES.get(c.lower(), c.title())


def ncr_zone_of(city):
    low = city.lower()
    for zone, members in NCR_ZONES.items():
        if low in members:
            return zone
    return "Non-NCR"


def region_of(city):
    low = city.lower()
    for region, members in REGIONS.items():
        if low in members:
            return region
    return city


def main():
    df = pd.read_csv(IN_CSV, encoding="utf-8-sig", low_memory=False)
    print("Cleaning funnel")
    step(df, "raw parsed rows")

    # --- 1. types ------------------------------------------------------
    for col in ("price", "year", "km_driven", "engine_cc", "owner_count"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["discounted"] = df["discounted"].astype(str).str.lower().eq("true")
    for col in ("model", "variant", "fuel", "transmission", "seller_type"):
        df[col] = df[col].map(norm_text)
    df["brand"] = df["brand"].map(norm_brand)
    df["city"] = df["city"].map(norm_city)

    # Model names sometimes carry the generation ("G Class 2011-2023") and
    # inconsistent hyphens ("G-Class"). Move years into `generation` and build
    # a normalized `model_base` so these collapse into one category.
    df["generation"] = df["generation"].fillna("").astype(str).str.strip()
    gen_in_model = df["model"].str.extract(r"(\d{4}-\d{4})\s*$")[0]
    fill = df["generation"].eq("") & gen_in_model.notna()
    df.loc[fill, "generation"] = gen_in_model[fill]
    mb = (df["model"]
          .str.replace(r"\s*\d{4}-\d{4}\s*$", "", regex=True)
          .str.replace("-", " ", regex=False)
          .str.replace(r"\s+", " ", regex=True)
          .str.strip())
    # Merge case variants ("range rover" / "Range Rover") but keep the most
    # common original spelling, so "XUV700" doesn't become "Xuv700".
    mb_key = mb.str.lower()
    display = mb.groupby(mb_key).agg(lambda s: s.value_counts().index[0])
    df["model_base"] = mb_key.map(display)

    # --- 2. core fields present ---------------------------------------
    df = reject(df, df[["price", "year", "km_driven"]].isna().any(axis=1),
                "missing price/year/km")
    df = reject(df, df["brand"].eq("") | df["model"].eq(""), "missing brand/model")
    step(df, "core fields present")

    # --- 3. impossible values -----------------------------------------
    scrape_year = pd.to_datetime(df["scrape_date"], errors="coerce").dt.year.fillna(2026)
    df = reject(df, (df["price"] < PRICE_MIN) | (df["price"] > PRICE_MAX), "price out of range")
    df = reject(df, (df["year"] < YEAR_MIN) | (df["year"] > scrape_year.loc[df.index]),
                "year out of range")
    df = reject(df, (df["km_driven"] < 0) | (df["km_driven"] > KM_MAX), "km out of range")
    step(df, "values within sane bounds")

    # --- 4. implausible usage -----------------------------------------
    df["age"] = (scrape_year.loc[df.index] - df["year"]).astype(int)
    df["km_per_year"] = df["km_driven"] / df["age"].clip(lower=1)
    df = reject(df, df["km_per_year"] > KM_PER_YEAR_MAX, "implausible km per year")
    step(df, "plausible usage")

    # --- 5. duplicates -------------------------------------------------
    df = reject(df, df.duplicated("source_url", keep="first"), "duplicate url")
    key = ["brand", "model_base", "variant", "year", "km_driven", "price", "fuel", "transmission"]
    df = reject(df, df.duplicated(key, keep="first"), "duplicate listing (same car relisted)")
    step(df, "after deduplication")

    # --- 6. features ---------------------------------------------------
    df["log_price"] = np.log(df["price"])
    df["region"] = df["city"].map(region_of)
    df["ncr_zone"] = df["city"].map(ncr_zone_of)
    # Years until the NCR end-of-life limit (diesel 10, petrol/other 15).
    # Computed for every car; only binding inside NCR.
    df["years_to_eol"] = np.where(df["fuel"].eq("Diesel"), 10, 15) - df["age"]
    counts = df["region"].value_counts()
    df["city_group"] = df["region"].where(df["region"].map(counts) >= MIN_CITY_LISTINGS, "Other")
    df["owner_known"] = df["owner_count"].notna()
    df["is_dealer"] = df["seller_type"].eq("dealer")

    ordered = [
        "listing_id", "price", "log_price", "year", "age", "km_driven", "km_per_year",
        "brand", "model", "model_base", "variant", "generation", "engine_cc", "engine_cc_imputed",
        "fuel", "transmission", "owner_count", "owner_known",
        "city", "region", "city_group", "ncr_zone", "years_to_eol", "locality",
        "seller_type", "is_dealer", "listed_by", "discounted",
        "vehicle_raw", "title_raw", "meta_description", "source_url", "scrape_date",
    ]
    df = df[[c for c in ordered if c in df.columns]]

    # --- write ---------------------------------------------------------
    df.to_csv(OUT_CSV, index=False, encoding="utf-8-sig")
    pd.DataFrame(funnel).to_csv(FUNNEL_CSV, index=False)
    if rejections:
        rej = pd.concat(rejections)
        rej.to_csv(REJECT_CSV, index=False, encoding="utf-8-sig")
        print("\nRejected by reason")
        for reason, n in rej["reject_reason"].value_counts().items():
            print(f"  {reason:<40} {n:>5}")

    print(f"\nclean rows: {len(df)} -> {OUT_CSV}")
    print(f"price  median Rs {df['price'].median():,.0f}   "
          f"range Rs {df['price'].min():,.0f} - Rs {df['price'].max():,.0f}")
    print(f"year   {int(df['year'].min())} - {int(df['year'].max())}   "
          f"median age {df['age'].median():.0f} yrs")
    print(f"km     median {df['km_driven'].median():,.0f}")
    print(f"city groups: {df['city_group'].nunique()} "
          f"(top: {', '.join(df['city_group'].value_counts().head(5).index)})")
    print(f"brands: {df['brand'].nunique()}   models: {df['model'].nunique()} raw "
          f"-> {df['model_base'].nunique()} after normalizing")
    print("NCR zones: " + ", ".join(f"{k}={v}" for k, v in df["ncr_zone"].value_counts().items()))
    other = (df["city_group"] == "Other").mean()
    print(f"'Other' city group: {other:.0%} of rows")


if __name__ == "__main__":
    main()
