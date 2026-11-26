"""
Phase B, step 2 -- extract the embedded __INITIAL_STATE__ fields from every
saved listing page into one table, kept in three strictly separate groups.

Run:    python extract_state.py
Reads:  data/raw/*.html  (no new requests)
Writes: data/state_facts.csv   one row per listing, keyed by listing_id

Column prefixes -- these rules matter for honest modelling:
  f_  FACTS about the car/listing           -> candidate model features
  b_  CarDekho's OWN judgements/valuations  -> benchmark only, NEVER a feature
  s_  STATUS and HISTORY (sold, price cuts) -> analysis and filtering only
Price-derived fields (asking price in disguise) are deliberately not in f_.
"""

import csv
import json
import re
from pathlib import Path

RAW = Path("data/raw")
OUT = Path("data/state_facts.csv")
CLEAN = Path("data/clean.csv")

MONTHS = {m: i for i, m in enumerate(
    ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"], 1)}


# ------------------------------------------------------------------ helpers
def load_state(html):
    i = html.find("__INITIAL_STATE__")
    if i < 0:
        return None
    rest = html[html.find("=", i) + 1:].lstrip()
    dec = json.JSONDecoder()
    try:
        if rest.startswith("{"):
            return dec.raw_decode(rest)[0]
        if rest.startswith("JSON.parse("):
            s, _ = dec.raw_decode(rest[len("JSON.parse("):])
            return json.loads(s)
    except Exception:
        return None
    return None


def g(obj, *path, default=None):
    """Safe nested get; a list step takes its first element."""
    for p in path:
        if isinstance(obj, list):
            obj = obj[0] if obj else None
        if not isinstance(obj, dict):
            return default
        obj = obj.get(p)
    return default if obj is None else obj


def lst(obj, *path):
    v = g(obj, *path)
    return v if isinstance(v, list) else []


def num(v):
    if v is None or v == "":
        return None
    d = re.sub(r"[^\d.]", "", str(v))
    try:
        return float(d) if d else None
    except ValueError:
        return None


def money(text):
    """'Rs 2.26 Lakh' / '(Save Rs 36,846)' / '1.2 Crore' -> rupees."""
    if not text:
        return None
    t = str(text).lower().replace(",", "")
    m = re.search(r"([\d.]+)", t)
    if not m:
        return None
    v = float(m.group(1))
    if "crore" in t:
        return round(v * 1e7)
    if "lakh" in t or "lac" in t:
        return round(v * 1e5)
    return round(v)


def month_year(text):
    """'Nov 2010' / 'Sept 2022' -> (2010, 11)."""
    m = re.search(r"([A-Za-z]{3,})\.?\s+(\d{4})", str(text or ""))
    if not m:
        y = re.search(r"(\d{4})", str(text or ""))
        return (int(y.group(1)), None) if y else (None, None)
    return int(m.group(2)), MONTHS.get(m.group(1)[:3].lower())


def slug(s):
    return re.sub(r"[^a-z0-9]+", "_", str(s).lower()).strip("_")


def car_node(item):
    for n in lst(item, "schema", "@graph"):
        if isinstance(n, dict) and ("offers" in n or n.get("@type") in ("Car", "Vehicle", "Product")):
            return n
    return {}


# ------------------------------------------------------------------ one page
def extract(state):
    it = state.get("item") or {}
    cd = it.get("carDetails") or {}
    dl = it.get("dataLayer") or {}
    ai = it.get("aiInsights") or {}
    node = car_node(it)
    r = {}

    # ---------------- facts
    r["f_used_car_id"] = it.get("usedCarId")
    r["f_variant_id"] = cd.get("centralVariantId")
    r["f_model_id"] = cd.get("modelId")
    r["f_oem"] = cd.get("oem")
    r["f_model_name"] = cd.get("modelName")
    r["f_variant_name"] = cd.get("variantName")
    r["f_fuel"] = cd.get("ft")
    r["f_transmission"] = cd.get("transmission")
    r["f_body_type"] = cd.get("bt")
    r["f_model_year"] = num(cd.get("modelYear"))
    r["f_km"] = num(cd.get("km"))
    r["f_owner_no"] = num(cd.get("ownerNo"))
    r["f_seats"] = num(dl.get("seating_capacity_new"))
    r["f_color"] = dl.get("exterior_color")
    r["f_listing_state"] = dl.get("state")
    r["f_locality"] = it.get("locality")
    r["f_lat"] = num(g(it, "storeCoOrdinates", "lat"))
    r["f_lng"] = num(g(it, "storeCoOrdinates", "lng"))

    # new-car prices: facts about the NEW car, not this listing's price
    r["f_new_price_variant"] = num(it.get("pn_numeric")) or num(it.get("orp"))
    r["f_new_price_model_min"] = num(it.get("newModelPriceMin"))

    # exact engine size / range from the specification block
    for kv in lst(it, "carSpecification", "top"):
        k, v = str(kv.get("key", "")).lower(), kv.get("value")
        if k == "engine":
            r["f_engine_cc"] = num(v)
        elif k == "range":
            r["f_ev_range_km"] = num(v)
    r.setdefault("f_engine_cc", num(dl.get("max_engine_capacity_new")))

    m = re.search(r"([\d.]+)\s*(kmpl|km/kg|km/full charge|km)", str(dl.get("mileage_new") or ""))
    r["f_mileage_official"] = float(m.group(1)) if m else None
    r["f_mileage_unit"] = m.group(2) if m else None

    # overview block: registration date and anything else it carries
    for kv in lst(it, "carOverview", "top"):
        k, v = kv.get("key"), kv.get("value")
        if not k:
            continue
        r[f"f_ov_{slug(k)}"] = v
        if slug(k) == "registration_year":
            r["f_reg_year"], r["f_reg_month"] = month_year(v)

    rto = cd.get("rtoCode")
    r["f_rto_code"] = rto
    r["f_reg_state_code"] = re.sub(r"[^A-Za-z]", "", rto)[:2].upper() if rto else None

    # seller / source
    tpl = str(dl.get("template_name_new") or "")
    r["f_template"] = tpl
    r["f_certified"] = int("certified" in tpl and "non-certified" not in tpl)
    r["f_inventory_type"] = it.get("inventoryTypeLabel")
    r["f_car_type"] = it.get("carType")
    r["f_corporate_id"] = it.get("corporateId")
    icon = str(g(it, "premiumSellerIcons", "icon") or "") + str(g(it, "premiumSellerIcons", "fullIcon") or "")
    r["f_platform"] = "Spinny" if "spinny" in icon.lower() else ("Cars24" if "c24" in icon.lower() else "")
    r["f_dealer_id"] = dl.get("dealer_id")
    r["f_is_premium"] = int(bool(it.get("isPremium")))

    # seller claims and trust signals
    reasons = [str(x.get("name")) for x in lst(it, "reasonsToBuy") if isinstance(x, dict) and x.get("name")]
    r["f_claims"] = " | ".join(reasons)
    low = " ".join(reasons).lower()
    r["f_claim_warranty"] = int("warranty" in low)
    r["f_claim_no_odo_tamper"] = int("odometer" in low)
    r["f_claim_single_owner"] = int("single owner" in low)
    r["f_accident_free_strip"] = int("accident" in str(g(it, "cardTopStrip", "text") or "").lower())
    r["f_has_inspection_report"] = int(bool(it.get("inspectionDetails")))
    tags = [str(t.get("text")) for t in lst(it, "trustTags") if isinstance(t, dict) and t.get("text")]
    r["f_trust_tags"] = " | ".join(tags)
    after = [str(x) for x in lst(it, "afterMarketFitments") if x]
    r["f_aftermarket"] = " | ".join(after)
    r["f_aftermarket_count"] = len(after)

    feats = []
    for sec in lst(it, "carFeatures", "data"):
        for x in (sec.get("list") or []) if isinstance(sec, dict) else []:
            if isinstance(x, dict) and x.get("value"):
                feats.append(str(x["value"]))
    r["f_features_count"] = len(feats)
    r["f_features"] = " | ".join(feats)
    fl = " ".join(feats).lower()
    r["f_has_sunroof"] = int("sunroof" in fl)
    r["f_has_auto_climate"] = int("climate control" in fl)

    # photos and listing age
    photos = 0
    for tab in lst(it, "galleryDto", "tabs"):
        if isinstance(tab, dict) and isinstance(tab.get("list"), list):
            photos = max(photos, len(tab["list"]))
    r["f_photo_count"] = photos
    dates = sorted(str(im.get("uploadDate")) for im in (node.get("image") or [])
                   if isinstance(im, dict) and im.get("uploadDate"))
    r["f_first_photo_date"] = dates[0] if dates else None
    r["f_last_photo_date"] = dates[-1] if dates else None

    # ---------------- benchmarks: CarDekho's own judgements (never features)
    r["b_range_min"] = num(g(ai, "ValueforMoney", "priceRange", "min"))
    r["b_range_max"] = num(g(ai, "ValueforMoney", "priceRange", "max"))
    r["b_pu_avg"] = num(it.get("puAvg"))
    r["b_pu_msp"] = num(it.get("puMsp"))
    r["b_price_badge"] = it.get("aiPriceBadge")
    r["b_resale_score"] = num(g(ai, "FitForYou", "resale", "score"))
    r["b_running_cost_level"] = num(g(ai, "FitForYou", "running_cost", "level"))
    r["b_km_badge"] = cd.get("kmBadge")
    cond = [f"{c.get('headline')}: {c.get('subline_1')}" for c in lst(ai, "CarCondition", "condition")
            if isinstance(c, dict)]
    r["b_condition_text"] = " | ".join(cond)

    # ---------------- status and history (analysis only)
    r["s_active"] = it.get("active")
    r["s_is_booked"] = int(bool(it.get("isBooked")))
    r["s_is_inactive"] = int(bool(it.get("isInactive")))
    r["s_availability"] = str(g(node, "offers", "availability") or "").rsplit("/", 1)[-1]
    r["s_buttons"] = " | ".join(str(b.get("title")) for b in lst(it, "buttonsDto", "curr")
                                if isinstance(b, dict) and b.get("title"))
    r["s_price_pu"] = num(it.get("pu"))                     # asking price, for cross-checking only
    r["s_price_before_discount"] = money(cd.get("priceActual"))
    r["s_price_saving"] = money(cd.get("priceSaving"))
    events = [e for e in lst(ai, "PaperworkTimeline", "timeline") if isinstance(e, dict)]
    r["s_ownership_events"] = len(events)
    ym = [month_year(e.get("date")) for e in events]
    ym = [f"{y}-{m:02d}" if m else str(y) for y, m in ym if y]
    r["s_first_event"] = min(ym) if ym else None
    r["s_last_event"] = max(ym) if ym else None
    r["s_events_text"] = " | ".join(str(e.get("text")) for e in events if e.get("text"))
    r["s_views"] = num(it.get("views"))
    return r


# ------------------------------------------------------------------ main
def main():
    files = sorted(RAW.glob("*.html"))
    rows, no_state = [], 0
    for i, f in enumerate(files, 1):
        state = load_state(f.read_text(encoding="utf-8"))
        if not isinstance(state, dict) or not state.get("item"):
            no_state += 1
        else:
            rows.append({"listing_id": f.stem, **extract(state)})
        if i % 1000 == 0:
            print(f"  {i}/{len(files)}")

    cols = ["listing_id"]
    for r in rows:
        for k in r:
            if k not in cols:
                cols.append(k)
    cols = ["listing_id"] + sorted(c for c in cols if c.startswith("f_")) + \
           sorted(c for c in cols if c.startswith("b_")) + sorted(c for c in cols if c.startswith("s_"))
    with OUT.open("w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        w.writeheader(); w.writerows(rows)

    n = len(rows)
    pct = lambda k: 100 * sum(1 for r in rows if r.get(k) not in (None, "", 0)) / max(n, 1)
    share = lambda cond: 100 * sum(1 for r in rows if cond(r)) / max(n, 1)
    print(f"\nextracted {n:,} listings -> {OUT}   (pages without item data: {no_state})")

    print("\nKey fact coverage:")
    for k in ["f_new_price_variant", "f_new_price_model_min", "f_engine_cc", "f_mileage_official",
              "f_variant_id", "f_reg_year", "f_reg_month", "f_rto_code", "f_body_type", "f_seats",
              "f_color", "f_photo_count", "f_first_photo_date", "f_dealer_id", "f_features_count"]:
        print(f"  {k:<26} {pct(k):5.1f}%")

    ov = sorted(c for c in cols if c.startswith("f_ov_"))
    print("\nOverview-block fields found: " + ", ".join(f"{c[5:]} ({pct(c):.0f}%)" for c in ov))

    print("\nListing status:")
    print(f"  active = 0          {share(lambda r: str(r.get('s_active')) == '0'):5.1f}%")
    print(f"  OutOfStock         {share(lambda r: r.get('s_availability') == 'OutOfStock'):5.1f}%")
    print(f"  'Sold Out' button  {share(lambda r: 'sold' in str(r.get('s_buttons')).lower()):5.1f}%")
    print(f"  booked             {share(lambda r: r.get('s_is_booked') == 1):5.1f}%")
    print(f"  inactive           {share(lambda r: r.get('s_is_inactive') == 1):5.1f}%")
    print(f"  any of the above   {share(lambda r: str(r.get('s_active')) == '0' or r.get('s_availability') == 'OutOfStock' or 'sold' in str(r.get('s_buttons')).lower() or r.get('s_is_booked') == 1 or r.get('s_is_inactive') == 1):5.1f}%")

    print("\nSeller / trust:")
    print(f"  certified          {share(lambda r: r.get('f_certified') == 1):5.1f}%")
    for p in ["Spinny", "Cars24"]:
        print(f"  from {p:<13} {share(lambda r, p=p: r.get('f_platform') == p):5.1f}%")
    inv = {}
    for r in rows:
        inv[r.get("f_inventory_type")] = inv.get(r.get("f_inventory_type"), 0) + 1
    print("  inventory types:   " + ", ".join(f"{k}={v}" for k, v in sorted(inv.items(), key=lambda x: -x[1])))
    print(f"  warranty claim     {share(lambda r: r.get('f_claim_warranty') == 1):5.1f}%")
    print(f"  no-odometer claim  {share(lambda r: r.get('f_claim_no_odo_tamper') == 1):5.1f}%")
    print(f"  accident-free tag  {share(lambda r: r.get('f_accident_free_strip') == 1):5.1f}%")
    print(f"  inspection report  {share(lambda r: r.get('f_has_inspection_report') == 1):5.1f}%")

    cuts = [(r["s_price_before_discount"] - r["s_price_pu"]) / r["s_price_before_discount"] * 100
            for r in rows if r.get("s_price_before_discount") and r.get("s_price_pu")
            and r["s_price_before_discount"] > r["s_price_pu"]]
    if cuts:
        cuts.sort()
        print(f"\nPrice cuts: {len(cuts)} listings show an earlier higher price; "
              f"median cut {cuts[len(cuts) // 2]:.1f}%")

    inr = [r for r in rows if r.get("b_range_min") and r.get("b_range_max") and r.get("s_price_pu")]
    if inr:
        within = sum(r["b_range_min"] <= r["s_price_pu"] <= r["b_range_max"] for r in inr)
        width = sorted((r["b_range_max"] - r["b_range_min"]) / ((r["b_range_max"] + r["b_range_min"]) / 2) * 100
                       for r in inr)
        print(f"\nCarDekho's own valuation range (benchmark): present on {100 * len(inr) / n:.0f}%; "
              f"asking price inside it for {100 * within / len(inr):.0f}%; "
              f"median range width {width[len(width) // 2]:.0f}% of midpoint")
        badges = {}
        for r in rows:
            badges[r.get("b_price_badge")] = badges.get(r.get("b_price_badge"), 0) + 1
        print("  price badges: " + ", ".join(f"{k}={v}" for k, v in sorted(badges.items(), key=lambda x: -x[1])))

    # alignment check against clean.csv
    if CLEAN.exists():
        clean = {}
        with CLEAN.open(encoding="utf-8-sig") as fh:
            for r in csv.DictReader(fh):
                clean[r["listing_id"]] = r
        both = [r for r in rows if r["listing_id"] in clean]
        def agree(a, b, tol=0.01):
            try:
                a, b = float(a), float(b)
                return abs(a - b) <= tol * max(abs(b), 1)
            except (TypeError, ValueError):
                return False
        print(f"\nAlignment with clean.csv ({len(both):,} listings in both):")
        print(f"  price matches   {100 * sum(agree(r['s_price_pu'], clean[r['listing_id']]['price']) for r in both) / max(len(both), 1):5.1f}%")
        print(f"  km matches      {100 * sum(agree(r['f_km'], clean[r['listing_id']]['km_driven']) for r in both) / max(len(both), 1):5.1f}%")
        print(f"  year matches    {100 * sum(agree(r['f_model_year'], clean[r['listing_id']]['year'], 0) for r in both) / max(len(both), 1):5.1f}%")


if __name__ == "__main__":
    main()
