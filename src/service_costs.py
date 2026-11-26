"""
Collect service schedules and official mileage per car model, for the
ownership-cost engine.

Stages:
    python service_costs.py test     fetch + parse 3 models, print what was found
    python service_costs.py urls     build the candidate URL list
    python service_costs.py fetch    download service-cost and mileage pages
    python service_costs.py parse    write the CSVs below

Outputs (data/svc/):
    service_schedule.csv   one row per scheduled service (km, months, paid, cost)
    service_summary.csv    one row per model + fuel: N-year total, no. of services
    mileage.csv            one row per model + fuel + transmission: ARAI mileage
    pages.csv              which models were found, and how they map to your data

URL sources:
    1. English service-cost URLs from the published sitemap
       (service-cost-spare-part-sitemap.xml -- listed in robots.txt's sitemap).
       spare-parts-price URLs are skipped: they redirect to the model page.
    2. The standard /brand/model/service-cost pattern for every model with
       enough listings in data/clean.csv. Missing pages are simply recorded.
    Mileage pages are found via the model's own links on its service page.
"""

import csv
import hashlib
import json
import random
import re
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import requests
from bs4 import BeautifulSoup

BASE = "https://www.cardekho.com"
SITEMAP = BASE + "/service-cost-spare-part-sitemap.xml"
USER_AGENT = ("college-ml-project/1.0 "
              "(final year academic project; contact: you@college.edu)")
HEADERS = {"User-Agent": USER_AGENT}
DELAY = (2.0, 4.0)
TIMEOUT = 25
MIN_LISTINGS = 10          # try the URL pattern for models with at least this many listings

OUT = Path("data/svc")
RAW = OUT / "raw"
URLS = OUT / "urls.jsonl"
META = OUT / "fetch_log.jsonl"
NS = {"sm": "http://www.sitemaps.org/schemas/sitemap/0.9"}
LANG_PREFIX = re.compile(r"^https://www\.cardekho\.com/(hi|te|ta|ml|kn|mr|bn|gu)/")
FUELS = {"petrol", "diesel", "cng", "electric", "hybrid", "lpg"}


def nap():
    time.sleep(random.uniform(*DELAY))


def key(url):
    return hashlib.md5(url.encode()).hexdigest()[:16]


def slug(s):
    s = str(s).lower().replace("&", "and")
    s = re.sub(r"[^a-z0-9\s-]", "", s)
    return re.sub(r"[\s-]+", "-", s).strip("-")


def get(session, url):
    r = session.get(url, headers=HEADERS, timeout=TIMEOUT)
    return r


# ----------------------------------------------------------------------
# URL list
# ----------------------------------------------------------------------

def sitemap_urls(session):
    root = ET.fromstring(get(session, SITEMAP).content)
    out = []
    for el in root.findall(".//sm:url/sm:loc", NS):
        u = (el.text or "").strip()
        if "service-cost" in u and not LANG_PREFIX.match(u):
            out.append(u)
    return out


def pattern_urls():
    clean = Path("data/clean.csv")
    if not clean.exists():
        print("data/clean.csv not found -- only sitemap URLs will be used")
        return []
    counts = {}
    with clean.open(encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            k = (row["brand"], row.get("model_base") or row["model"])
            counts[k] = counts.get(k, 0) + 1
    out = []
    for (brand, model), n in sorted(counts.items(), key=lambda x: -x[1]):
        if n >= MIN_LISTINGS:
            out.append({"url": f"{BASE}/{slug(brand)}/{slug(model)}/service-cost",
                        "source": "pattern", "brand": brand, "model_base": model,
                        "listings": n})
    return out


def stage_urls():
    OUT.mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    rows = [{"url": u, "source": "sitemap"} for u in sitemap_urls(session)]
    rows += pattern_urls()
    seen, uniq = set(), []
    for r in rows:
        if r["url"] not in seen:
            seen.add(r["url"]); uniq.append(r)
    with URLS.open("w", encoding="utf-8") as f:
        for r in uniq:
            f.write(json.dumps(r) + "\n")
    n_site = sum(r["source"] == "sitemap" for r in uniq)
    print(f"{len(uniq)} candidate service-cost URLs "
          f"({n_site} from sitemap, {len(uniq) - n_site} from listing models)")


# ----------------------------------------------------------------------
# Parsing
# ----------------------------------------------------------------------

def to_int(s):
    d = re.sub(r"[^\d]", "", s or "")
    return int(d) if d else None


def model_path(html, url):
    """'maruti/baleno' -- the model's canonical path, used as its key."""
    m = re.search(r'https://www\.cardekho\.com/([a-z0-9-]+)/([a-z0-9-]+)/variants\.htm', html)
    if m:
        return f"{m.group(1)}/{m.group(2)}"
    m = re.search(r"cardekho\.com/([a-z0-9-]+)/([a-z0-9-]+)/(service-cost|mileage)", url)
    return f"{m.group(1)}/{m.group(2)}" if m else ""


def parse_service(html, url):
    soup = BeautifulSoup(html, "html.parser")
    title = soup.h1.get_text(" ", strip=True) if soup.h1 else ""
    title = re.sub(r"\s*(Maintenance|Service) Cost.*$", "", title, flags=re.I)

    tables = []
    for t in soup.find_all("table"):
        rows = [[c.get_text(" ", strip=True) for c in tr.find_all(["th", "td"])]
                for tr in t.find_all("tr")]
        if rows and "service" in " ".join(rows[0]).lower() and "cost" in " ".join(rows[0]).lower():
            tables.append(rows[1:])

    fuels = []
    lab = soup.find(string=re.compile(r"Select Engine\s*/\s*Fuel Type", re.I))
    if lab:
        ul = lab.find_next("ul")
        if ul:
            fuels = [li.get_text(" ", strip=True) for li in ul.find_all("li")]
    fuels = [f.title() if f.lower() != "cng" else "CNG" for f in fuels if f.lower() in FUELS]
    if len(fuels) < len(tables):
        fuels = fuels + [f"fuel_{i + 1}" for i in range(len(fuels), len(tables))]

    text = soup.get_text(" ", strip=True)
    totals = re.findall(r"Approximate Service Cost for .+? in (\d+) year\s*Rs\.?\s*([\d,]+)", text)

    schedule, summary = [], []
    path = model_path(html, url)
    for i, rows in enumerate(tables):
        fuel = fuels[i]
        for r in rows:
            if len(r) < 4:
                continue
            km, _, months = r[1].partition("/")
            schedule.append({"model_path": path, "fuel": fuel, "service_no": to_int(r[0]),
                             "km": to_int(km), "months": to_int(months),
                             "paid": r[2].strip().lower() == "paid", "cost": to_int(r[3])})
        yrs, tot = (int(totals[i][0]), to_int(totals[i][1])) if i < len(totals) else (None, None)
        paid_rows = [s for s in schedule if s["fuel"] == fuel and s["model_path"] == path]
        summary.append({"model_path": path, "title": title, "fuel": fuel, "years": yrs,
                        "total_cost": tot, "n_services": len(rows),
                        "n_free": sum(not s["paid"] for s in paid_rows),
                        "max_km": max((s["km"] or 0 for s in paid_rows), default=None)})
    return path, title, schedule, summary


def parse_mileage(html, path):
    soup = BeautifulSoup(html, "html.parser")
    out = []
    for t in soup.find_all("table"):
        rows = [[c.get_text(" ", strip=True) for c in tr.find_all(["th", "td"])]
                for tr in t.find_all("tr")]
        if not rows:
            continue
        head = [h.lower() for h in rows[0]]
        if not any("fuel" in h for h in head) or not any("arai" in h for h in head):
            continue
        fi = next(i for i, h in enumerate(head) if "fuel" in h)
        ti = next((i for i, h in enumerate(head) if "transmission" in h), None)
        ai = next(i for i, h in enumerate(head) if "arai" in h)
        for r in rows[1:]:
            m = re.search(r"([\d.]+)\s*(kmpl|km/kg|km/full charge|km)", r[ai] if ai < len(r) else "")
            if m:
                out.append({"model_path": path, "fuel": r[fi],
                            "transmission": r[ti] if ti is not None and ti < len(r) else "",
                            "mileage": float(m.group(1)), "unit": m.group(2)})
        break
    return out


def mileage_url(path):
    return f"{BASE}/{path}/mileage" if path else ""


# ----------------------------------------------------------------------
# Fetch
# ----------------------------------------------------------------------

def log(entry):
    with META.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")


def fetch_one(session, row, fetched_mileage):
    url = row["url"]
    svc_file = RAW / f"{key(url)}_service.html"
    if svc_file.exists():
        html = svc_file.read_text(encoding="utf-8")
        final = url
    else:
        try:
            r = get(session, url)
        except Exception as e:
            log({**row, "status": "error", "error": str(e)}); nap(); return "error"
        nap()
        if r.status_code != 200 or "service-cost" not in r.url:
            log({**row, "status": r.status_code, "final_url": r.url, "found": False})
            return "missing"
        html, final = r.text, r.url
        svc_file.write_text(html, encoding="utf-8")

    path, _, schedule, _ = parse_service(html, final)
    log({**row, "status": 200, "final_url": final, "found": bool(schedule),
         "model_path": path, "file": svc_file.name})
    if not schedule:
        return "no_table"

    if path and path not in fetched_mileage:
        fetched_mileage.add(path)
        mfile = RAW / f"{path.replace('/', '__')}_mileage.html"
        if not mfile.exists():
            try:
                r = get(session, mileage_url(path))
                if r.status_code == 200:
                    mfile.write_text(r.text, encoding="utf-8")
            except Exception:
                pass
            nap()
    return "ok"


def stage_fetch(limit=None):
    RAW.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(l) for l in URLS.read_text(encoding="utf-8").splitlines() if l.strip()]
    if limit:
        rows = rows[:limit]
    session = requests.Session()
    done = set()
    stats = {}
    for i, row in enumerate(rows, 1):
        res = fetch_one(session, row, done)
        stats[res] = stats.get(res, 0) + 1
        if i % 20 == 0 or i == len(rows):
            print(f"{i}/{len(rows)}  " + "  ".join(f"{k}={v}" for k, v in sorted(stats.items())))


# ----------------------------------------------------------------------
# Parse all
# ----------------------------------------------------------------------

def write_csv(path, rows):
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)


def stage_parse():
    schedule, summary, mileage, pages, seen = [], [], [], [], set()
    log_rows = [json.loads(l) for l in META.read_text(encoding="utf-8").splitlines() if l.strip()]
    latest = {}
    for r in log_rows:
        latest[r["url"]] = r

    for r in latest.values():
        pages.append({k: r.get(k, "") for k in
                      ["url", "source", "brand", "model_base", "listings", "found", "model_path", "status"]})
        if not r.get("found"):
            continue
        html = (RAW / r["file"]).read_text(encoding="utf-8")
        path, title, sch, summ = parse_service(html, r.get("final_url", r["url"]))
        if path in seen:
            continue                      # same model reached via sitemap and pattern
        seen.add(path)
        schedule += sch; summary += summ
        mfile = RAW / f"{path.replace('/', '__')}_mileage.html"
        if mfile.exists():
            mileage += parse_mileage(mfile.read_text(encoding="utf-8"), path)

    write_csv(OUT / "service_schedule.csv", schedule)
    write_csv(OUT / "service_summary.csv", summary)
    write_csv(OUT / "mileage.csv", mileage)
    write_csv(OUT / "pages.csv", pages)

    tried = [p for p in pages if p["source"] == "pattern"]
    found = [p for p in tried if p["found"]]
    cover = sum(int(p["listings"] or 0) for p in found)
    total = sum(int(p["listings"] or 0) for p in tried)
    print(f"models with service data: {len(seen)}")
    print(f"  service rows: {len(schedule)}   model+fuel summaries: {len(summary)}   "
          f"mileage rows: {len(mileage)} (for {len({m['model_path'] for m in mileage})} models)")
    if tried:
        print(f"  pattern URLs: {len(found)}/{len(tried)} found, covering "
              f"{cover}/{total} listings ({cover / max(total, 1):.0%}) of the models tried")
    unlabelled = sum(s["fuel"].startswith("fuel_") for s in summary)
    if unlabelled:
        print(f"  note: {unlabelled} tables had no fuel label (stored as fuel_1, fuel_2...)")


# ----------------------------------------------------------------------
# Test: 3 models end to end, printed
# ----------------------------------------------------------------------

def stage_test():
    OUT.mkdir(parents=True, exist_ok=True); RAW.mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    tests = [f"{BASE}/maruti-baleno/service-cost.htm",
             f"{BASE}/hyundai/creta/service-cost",
             f"{BASE}/maruti/swift/service-cost"]
    for url in tests:
        print(f"\n=== {url}")
        r = get(session, url); nap()
        print(f"status {r.status_code}, final url {r.url}")
        if r.status_code != 200:
            continue
        path, title, sch, summ = parse_service(r.text, r.url)
        print(f"model_path={path!r}  title={title!r}")
        for s in summ:
            print(f"  {s['fuel']:<8} {s['n_services']} services, {s['years']}-yr total Rs {s['total_cost']}")
        for s in sch[:3]:
            print(f"    {s}")
        if path:
            m = get(session, mileage_url(path)); nap()
            rows = parse_mileage(m.text, path) if m.status_code == 200 else []
            print(f"  mileage page {m.status_code}: {rows[:4]}")


if __name__ == "__main__":
    stage = sys.argv[1] if len(sys.argv) > 1 else ""
    {"test": stage_test, "urls": stage_urls, "fetch": stage_fetch,
     "parse": stage_parse}.get(stage, lambda: print(__doc__))()
