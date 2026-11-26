"""
Used-car listing collection pipeline for CarDekho (sitemap-based).

URL discovery uses the published sitemap. /cars-search/*, /searchuc?city=,
/used-cars*?* and /api/* are Disallow'd for general crawlers, so search
pagination and internal JSON endpoints are not used.

Stages:
    python collect.py urls     sitemap -> data/urls.txt
    python collect.py fetch    detail pages -> data/raw/{id}.html
    python collect.py parse    saved HTML -> data/listings.csv

Data sources inside each page, in order of trust:
    1. JSON-LD "Car" object (nested inside @graph)
    2. <title>             year, engine cc, fuel, transmission, city, price
    3. meta description    variant, generation, locality, lister, discount

Before running:
  - read the site's Terms of Use, not just robots.txt
  - keep DELAY at 2s or more, run overnight in batches
  - do NOT set USER_AGENT to a named bot from the robots.txt allow list
"""

import csv
import gzip
import hashlib
import json
import random
import re
import sys
import time
import xml.etree.ElementTree as ET
from datetime import date
from pathlib import Path
from urllib.parse import urlparse

import requests
from bs4 import BeautifulSoup

# ----------------------------------------------------------------------
# CONFIG
# ----------------------------------------------------------------------

SITEMAP_INDEX = "https://www.cardekho.com/sitemap.xml"
SITEMAP_FILTERS = ["used-car-urls"]

# Anchored to the domain so Hindi (/hi/...) duplicates are excluded.
LISTING_URL_PATTERN = re.compile(r"^https://www\.cardekho\.com/used-car-details/")

DISALLOWED = [
    re.compile(r"/cars-search/"),
    re.compile(r"/compare-used-car/"),
    re.compile(r"/usedcar-pictures/"),
    re.compile(r"/used-car-finance/"),
    re.compile(r"/usedcarwidget"),
    re.compile(r"/searchuc\?city="),
    re.compile(r"/api/"),
    re.compile(r"/used-cars[^?]*\?"),
    re.compile(r"/hi/used-cars[^?]*\?"),
]

USER_AGENT = ("college-ml-project/1.0 "
              "(final year academic project; contact: you@college.edu)")
HEADERS = {"User-Agent": USER_AGENT}

DELAY = (2.0, 4.0)
TIMEOUT = 25
MAX_LISTINGS = 200000

# ----------------------------------------------------------------------

DATA = Path("data")
RAW = DATA / "raw"
URLS_FILE = DATA / "urls.txt"
FAILED_FILE = DATA / "failed.jsonl"
OUT_CSV = DATA / "listings.csv"
STATE_SAMPLE = DATA / "state_sample.json"
NS = {"sm": "http://www.sitemaps.org/schemas/sitemap/0.9"}

FIELDS = [
    "listing_id", "scrape_date", "price", "year", "km_driven",
    "brand", "model", "variant", "generation",
    "engine_cc", "engine_cc_imputed",
    "fuel", "transmission", "owner_count",
    "city", "locality", "seller_type", "listed_by", "discounted",
    "vehicle_raw", "title_raw", "meta_description", "source_url",
]


def nap():
    time.sleep(random.uniform(*DELAY))


def listing_id(url):
    return hashlib.md5(url.encode()).hexdigest()[:16]


def allowed(url):
    p = urlparse(url)
    target = p.path + (("?" + p.query) if p.query else "")
    return not any(rx.search(target) for rx in DISALLOWED)


def fetch_bytes(session, url):
    r = session.get(url, headers=HEADERS, timeout=TIMEOUT)
    r.raise_for_status()
    body = r.content
    if url.endswith(".gz") or body[:2] == b"\x1f\x8b":
        body = gzip.decompress(body)
    return body


# ----------------------------------------------------------------------
# Stage A -- discover listing URLs via the sitemap
# ----------------------------------------------------------------------

def child_sitemaps(session, index_url):
    root = ET.fromstring(fetch_bytes(session, index_url))
    found = [el.text.strip() for el in root.findall(".//sm:sitemap/sm:loc", NS) if el.text]
    keep = [u for u in found if any(f in u for f in SITEMAP_FILTERS)]
    print(f"sitemap index: {len(found)} children, {len(keep)} match filter")
    for u in keep:
        print(f"   {u}")
    return keep


def urls_from_sitemap(session, url, depth=0):
    if depth > 3:
        return
    root = ET.fromstring(fetch_bytes(session, url))
    nested = [el.text.strip() for el in root.findall(".//sm:sitemap/sm:loc", NS) if el.text]
    if nested:
        for child in nested:
            nap()
            yield from urls_from_sitemap(session, child, depth + 1)
        return
    for el in root.findall(".//sm:url/sm:loc", NS):
        if el.text:
            yield el.text.strip()


def stage_urls():
    DATA.mkdir(exist_ok=True)
    session = requests.Session()
    kept, dropped_pattern, dropped_robots = set(), 0, 0
    sample = []

    for sm in child_sitemaps(session, SITEMAP_INDEX):
        nap()
        for url in urls_from_sitemap(session, sm):
            if len(sample) < 5:
                sample.append(url)
            if not LISTING_URL_PATTERN.search(url):
                dropped_pattern += 1
                continue
            if not allowed(url):
                dropped_robots += 1
                continue
            kept.add(url)
            if len(kept) >= MAX_LISTINGS:
                break
        if len(kept) >= MAX_LISTINGS:
            break

    URLS_FILE.write_text("\n".join(sorted(kept)))
    print(f"\nkept {len(kept)} listing urls -> {URLS_FILE}")
    print(f"dropped: {dropped_pattern} (pattern), {dropped_robots} (disallowed)")
    if not kept:
        print("\nNothing kept. Sample of sitemap entries:")
        for s in sample:
            print("  ", s)


# ----------------------------------------------------------------------
# Stage B -- fetch detail pages to disk
# ----------------------------------------------------------------------

def stage_fetch():
    RAW.mkdir(parents=True, exist_ok=True)
    urls = [u for u in URLS_FILE.read_text().split() if u]
    session = requests.Session()
    saved = skipped = failed = 0

    for i, url in enumerate(urls, 1):
        path = RAW / f"{listing_id(url)}.html"
        if path.exists():
            skipped += 1
            continue
        try:
            r = session.get(url, headers=HEADERS, timeout=TIMEOUT)
            r.raise_for_status()
            path.write_text(r.text, encoding="utf-8")
            (RAW / f"{listing_id(url)}.url").write_text(url)
            saved += 1
        except Exception as e:
            failed += 1
            with FAILED_FILE.open("a") as f:
                f.write(json.dumps({"url": url, "error": str(e)}) + "\n")
            if failed > 30 and failed > saved:
                print("\nToo many failures -- stopping. You may be rate-limited; "
                      "wait and slow down before retrying.")
                break
        if i % 50 == 0:
            print(f"{i}/{len(urls)}  saved={saved} skipped={skipped} failed={failed}")
        nap()

    print(f"done. saved={saved} skipped={skipped} failed={failed}")


# ----------------------------------------------------------------------
# Stage C -- parse
# ----------------------------------------------------------------------

def to_int(text):
    digits = re.sub(r"[^\d]", "", str(text or ""))
    return int(digits) if digits else None


def parse_price(text):
    """'4.57 Lakh' / '457000' / '1.2 Crore' -> int rupees."""
    if text in (None, ""):
        return None
    t = str(text).lower().replace(",", "")
    m = re.search(r"([\d.]+)", t)
    if not m:
        return None
    val = float(m.group(1))
    if "crore" in t:
        return int(val * 1e7)
    if "lakh" in t or "lac" in t:
        return int(val * 1e5)
    return int(val)


ORDINALS = {"first": 1, "1st": 1, "second": 2, "2nd": 2, "third": 3,
            "3rd": 3, "fourth": 4, "4th": 4, "fifth": 5, "5th": 5}


def parse_owner(v):
    if v in (None, ""):
        return None
    s = str(v).lower()
    for word, n in ORDINALS.items():
        if word in s:
            return n
    return to_int(s)


def get(obj, *keys):
    """Safe nested lookup: get(d, 'brand', 'name')."""
    for k in keys:
        if isinstance(obj, list):
            obj = obj[0] if obj else None
        if not isinstance(obj, dict):
            return None
        obj = obj.get(k)
    return obj


def json_ld_car(soup):
    """Find the Car object, walking into @graph wrappers and lists."""
    for tag in soup.find_all("script", type="application/ld+json"):
        try:
            blob = json.loads(tag.string or "")
        except Exception:
            continue
        stack = [blob]
        while stack:
            item = stack.pop()
            if isinstance(item, list):
                stack.extend(item)
                continue
            if not isinstance(item, dict):
                continue
            if "@graph" in item:
                stack.extend(item["@graph"] if isinstance(item["@graph"], list) else [item["@graph"]])
            t = item.get("@type")
            types = t if isinstance(t, list) else [t]
            if "Car" in types or "Vehicle" in types:
                return item
    return {}


def search(pattern, text, group=1):
    m = re.search(pattern, text or "")
    return m.group(group).strip() if m else ""


FUEL_RX = r"(?:Petrol|Diesel|CNG|LPG|Electric|Hybrid)"


def parse_title(title):
    # Dealer:  Used 2017 Maruti Swift 1197 cc Petrol Manual Car in Chennai at ₹4.57 Lakh ...
    # Private: Used 2017 Hyundai i10 Petrol Manual in Lucknow at ₹3 Lakh - CarDekho
    return {
        "year":         search(r"^Used\s+(\d{4})\b", title),
        "engine_cc":    search(r"(\d{3,4})\s*cc\b", title),
        "fuel":         search(rf"\b({FUEL_RX})\b", title),
        "transmission": search(r"\b(Manual|Automatic)\b", title),
        "city":         search(r"\sin\s+(.+?)\s+at\s*₹", title),
        "price":        search(r"₹\s*([\d.,]+\s*(?:Lakh|Crore))", title),
    }


def strip_prefix(vehicle, brand, model):
    """'Hyundai i10 Magna 1.1L Petrol' minus brand and model -> 'Magna 1.1L Petrol'."""
    v = vehicle
    cands = {c for c in (brand, (brand or "").split(" ")[0], model) if c}
    changed = True
    while changed:
        changed = False
        for c in sorted(cands, key=len, reverse=True):
            if v.lower().startswith(c.lower() + " "):
                v = v[len(c) + 1:]
                changed = True
    return v.strip()


def split_place(place):
    """'Kondapur, Hyderabad' -> ('Kondapur', 'Hyderabad'); 'Lucknow' -> ('', 'Lucknow')."""
    parts = [p.strip() for p in (place or "").split(",") if p.strip()]
    if not parts:
        return "", ""
    return ", ".join(parts[:-1]), parts[-1]


def parse_meta(desc, brand="", model=""):
    # Dealer:  Buy used 2017 Maruti Swift (2014-2021) VXI Optional with 1,48,200 km in
    #          Sholinganallur, Chennai starting from ₹4.57 Lakh. Discounted Listed by ...
    # Private: Buy used 2017 Hyundai i10 Magna 1.1L Petrol with 1,50,000 km. Contact &
    #          buy directly from the seller in Lucknow, no middleman commission.
    desc = desc or ""
    vehicle = search(r"Buy used \d{4}\s+(.+?)\s+with\s+[\d,]+\s*km", desc)

    generation = search(r"\((\d{4}-\d{4})\)", vehicle)
    if generation:
        variant = vehicle.split(")", 1)[1].strip()
    else:
        variant = strip_prefix(vehicle, brand, model)
    variant = re.sub(rf"\s+{FUEL_RX}$", "", variant).strip()

    place = (search(r"km in (.+?)\s+starting from", desc)
             or search(r"seller in (.+?),\s*no middleman", desc))
    locality, city = split_place(place)

    private = bool(re.search(r"directly from the seller|no middleman", desc, re.I))
    listed_by = search(r"Listed by (.+?)(?:[,.]|$)", desc)

    return {
        "vehicle":     vehicle,
        "generation":  generation,
        "variant":     variant,
        "km":          search(r"with\s+([\d,]+)\s*km", desc),
        "locality":    locality,
        "city":        city,
        "seller_type": "individual" if private else ("dealer" if listed_by else ""),
        "listed_by":   listed_by,
        "discounted":  "discount" in desc.lower(),
    }


def city_from_url(url):
    """...-cars-New-Delhi_3f23...htm -> 'New Delhi'."""
    c = search(r"-cars-([A-Za-z-]+)_[0-9a-fA-F-]+\.htm", url)
    return c.replace("-", " ").strip() if c else ""


def impute_engine(rows):
    """Fill missing engine_cc from other listings of the same variant, then
    the same model + fuel. Flags every imputed value so it can be reported
    and, if needed, excluded."""
    from collections import Counter, defaultdict
    by_variant, by_fuel = defaultdict(Counter), defaultdict(Counter)
    for r in rows:
        if r["engine_cc"]:
            by_variant[(r["brand"], r["model"], r["variant"])][r["engine_cc"]] += 1
            by_fuel[(r["brand"], r["model"], r["fuel"])][r["engine_cc"]] += 1
    for r in rows:
        r["engine_cc_imputed"] = ""
        if r["engine_cc"]:
            continue
        for key, table, how in (
            ((r["brand"], r["model"], r["variant"]), by_variant, "variant"),
            ((r["brand"], r["model"], r["fuel"]), by_fuel, "model+fuel"),
        ):
            if table.get(key):
                r["engine_cc"] = table[key].most_common(1)[0][0]
                r["engine_cc_imputed"] = how
                break


def dump_state_sample(html):
    """Save the __INITIAL_STATE__ blob from one page for later inspection."""
    idx = html.find("__INITIAL_STATE__")
    if idx < 0:
        return False
    eq = html.find("=", idx)
    start = html.find("{", eq)
    if eq < 0 or start < 0:
        return False
    try:
        obj, _ = json.JSONDecoder().raw_decode(html[start:])
    except Exception:
        return False
    STATE_SAMPLE.write_text(json.dumps(obj, indent=2, ensure_ascii=False)[:2_000_000],
                            encoding="utf-8")
    return True


def parse_listing(html, url=""):
    """Parse ONE saved page into a row. Used by stage_parse() and by recrawl.py,
    so new listings are parsed exactly like the original ones."""
    soup = BeautifulSoup(html, "html.parser")
    car = json_ld_car(soup)
    title = soup.title.get_text(strip=True) if soup.title else ""
    meta_tag = soup.find("meta", attrs={"name": "description"})
    meta = meta_tag.get("content", "") if meta_tag else ""

    brand = get(car, "brand", "name") or (car.get("brand") if isinstance(car.get("brand"), str) else "")
    model = get(car, "model", "name") or (car.get("model") if isinstance(car.get("model"), str) else "")
    price = get(car, "offers", "price")
    km = get(car, "mileageFromOdometer", "value") or car.get("mileageFromOdometer")
    t = parse_title(title)
    m = parse_meta(meta, brand or "", model or "")

    return {
        "scrape_date":       date.today().isoformat(),
        "price":             parse_price(price) or parse_price(t["price"]),
        "year":              to_int(car.get("modelDate") or car.get("vehicleModelDate") or t["year"]),
        "km_driven":         to_int(km if not isinstance(km, dict) else None) or to_int(m["km"]),
        "brand":             brand or "",
        "model":             model or "",
        "variant":           m["variant"],
        "generation":        m["generation"],
        "engine_cc":         to_int(t["engine_cc"]),
        "engine_cc_imputed": "",
        "fuel":              t["fuel"],
        "transmission":      t["transmission"],
        "owner_count":       parse_owner(car.get("numberOfPreviousOwners")),
        "city":              t["city"] or m["city"] or city_from_url(url),
        "locality":          m["locality"],
        "seller_type":       m["seller_type"],
        "listed_by":         m["listed_by"],
        "discounted":        m["discounted"],
        "vehicle_raw":       m["vehicle"],
        "title_raw":         title,
        "meta_description":  meta,
        "source_url":        url,
    }


def stage_parse():
    today = date.today().isoformat()
    rows = []
    state_dumped = STATE_SAMPLE.exists()

    for html_path in sorted(RAW.glob("*.html")):
        url_file = html_path.with_suffix(".url")
        url = url_file.read_text().strip() if url_file.exists() else ""
        html = html_path.read_text(encoding="utf-8")
        if not state_dumped:
            state_dumped = dump_state_sample(html)
        rows.append({"listing_id": html_path.stem, **parse_listing(html, url)})

    DATA.mkdir(exist_ok=True)
    with OUT_CSV.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)

    total = max(len(rows), 1)
    print(f"parsed {len(rows)} rows -> {OUT_CSV}\n")
    for key in ("price", "year", "km_driven", "brand", "model", "variant",
                "engine_cc", "fuel", "transmission", "owner_count",
                "city", "locality", "seller_type"):
        n = sum(1 for r in rows if r[key] not in (None, "", False))
        print(f"  {key:<14} {n:>5}/{len(rows)}  ({n / total:.0%})")
    imputed = sum(1 for r in rows if r["engine_cc_imputed"])
    print(f"\n  engine_cc imputed for {imputed} rows (flagged in engine_cc_imputed)")
    kinds = {}
    for r in rows:
        kinds[r["seller_type"] or "unknown"] = kinds.get(r["seller_type"] or "unknown", 0) + 1
    print("  seller mix: " + ", ".join(f"{k}={v}" for k, v in sorted(kinds.items())))
    if state_dumped:
        print(f"\nembedded state sample saved -> {STATE_SAMPLE}")


if __name__ == "__main__":
    stage = sys.argv[1] if len(sys.argv) > 1 else ""
    if stage == "urls":
        stage_urls()
    elif stage == "fetch":
        stage_fetch()
    elif stage == "parse":
        stage_parse()
    else:
        print(__doc__)
