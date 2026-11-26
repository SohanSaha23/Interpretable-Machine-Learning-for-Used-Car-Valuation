"""
Fuel-efficiency data for the ownership-cost engine, plus a template for
hand-collected service costs.

Stages:
    python mileage.py urls       one mileage URL per model with enough listings
    python mileage.py fetch      download the mileage pages
    python mileage.py parse      -> data/svc/mileage.csv
    python mileage.py template   -> data/svc/service_manual.csv (fill by hand)

Why service costs are collected by hand: CarDekho's service-cost pages are
served to automated clients with the schedule removed (the embedded
`serviceCostDetail` field is empty for crawlers). We identify our crawler
honestly and do not disguise it, so that data is recorded manually by a
person reading the pages in a normal browser instead.
"""

import csv
import hashlib
import json
import random
import re
import sys
import time
from pathlib import Path

import requests
from bs4 import BeautifulSoup

BASE = "https://www.cardekho.com"
USER_AGENT = ("college-ml-project/1.0 "
              "(final year academic project; contact: you@college.edu)")
HEADERS = {"User-Agent": USER_AGENT}
DELAY = (2.0, 4.0)
TIMEOUT = 25
MIN_LISTINGS = 10            # crawl mileage for models with at least this many listings
TEMPLATE_MODELS = 40         # how many top models go in the manual service-cost sheet

OUT = Path("data/svc")
RAW = OUT / "raw_mileage"
URLS = OUT / "mileage_urls.jsonl"
LOG = OUT / "mileage_log.jsonl"
TEMPLATE = OUT / "service_manual.csv"


def slug(s):
    s = str(s).lower().replace("&", "and")
    s = re.sub(r"[^a-z0-9\s-]", "", s)
    return re.sub(r"[\s-]+", "-", s).strip("-")


def key(url):
    return hashlib.md5(url.encode()).hexdigest()[:16]


def model_counts():
    counts = {}
    with open("data/clean.csv", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            k = (row["brand"], row.get("model_base") or row["model"])
            counts[k] = counts.get(k, 0) + 1
    return sorted(counts.items(), key=lambda x: -x[1])


def parse_mileage(html):
    soup = BeautifulSoup(html, "html.parser")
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
        out = []
        for r in rows[1:]:
            m = re.search(r"([\d.]+)\s*(kmpl|km/kg|km/full charge|km)", r[ai] if ai < len(r) else "")
            if m:
                out.append({"fuel": r[fi],
                            "transmission": r[ti] if ti is not None and ti < len(r) else "",
                            "mileage": float(m.group(1)), "unit": m.group(2)})
        return out
    return []


def stage_urls():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = [{"brand": b, "model_base": m, "listings": n,
             "url": f"{BASE}/{slug(b)}/{slug(m)}/mileage"}
            for (b, m), n in model_counts() if n >= MIN_LISTINGS]
    with URLS.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(f"{len(rows)} models with {MIN_LISTINGS}+ listings -> {URLS}")


def stage_fetch():
    RAW.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(l) for l in URLS.read_text(encoding="utf-8").splitlines() if l.strip()]
    session = requests.Session()
    stats = {}
    for i, row in enumerate(rows, 1):
        path = RAW / f"{key(row['url'])}.html"
        if path.exists():
            res = "cached"
        else:
            try:
                r = session.get(row["url"], headers=HEADERS, timeout=TIMEOUT)
                ok = (r.status_code == 200 and
                      re.search(r"(/mileage|-mileage\.htm)/?$", r.url) is not None)
                if ok:
                    path.write_text(r.text, encoding="utf-8")
                res = "ok" if ok else f"missing_{r.status_code}"
                with LOG.open("a", encoding="utf-8") as f:
                    f.write(json.dumps({**row, "status": r.status_code, "final_url": r.url,
                                        "found": ok}) + "\n")
            except Exception as e:
                res = "error"
                with LOG.open("a", encoding="utf-8") as f:
                    f.write(json.dumps({**row, "status": "error", "error": str(e)}) + "\n")
            time.sleep(random.uniform(*DELAY))
        stats[res.split("_")[0]] = stats.get(res.split("_")[0], 0) + 1
        if i % 20 == 0 or i == len(rows):
            print(f"{i}/{len(rows)}  " + "  ".join(f"{k}={v}" for k, v in sorted(stats.items())))


def stage_parse():
    rows = [json.loads(l) for l in URLS.read_text(encoding="utf-8").splitlines() if l.strip()]
    out, found, cover, total, no_table = [], 0, 0, 0, []
    for row in rows:
        total += row["listings"]
        path = RAW / f"{key(row['url'])}.html"
        if not path.exists():
            continue
        recs = parse_mileage(path.read_text(encoding="utf-8"))
        if not recs:
            no_table.append((row["listings"], row["brand"], row["model_base"], path.name))
        if recs:
            found += 1; cover += row["listings"]
            model_path = row["url"].replace(BASE + "/", "").rsplit("/mileage", 1)[0]
            out += [{"brand": row["brand"], "model_base": row["model_base"],
                     "model_path": model_path, **r} for r in recs]
    if out:
        with (OUT / "mileage.csv").open("w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=list(out[0].keys()))
            w.writeheader(); w.writerows(out)
    print(f"mileage found for {found}/{len(rows)} models, {len(out)} rows -> {OUT / 'mileage.csv'}")
    print(f"these models cover {cover}/{total} listings ({cover / max(total, 1):.0%}) "
          f"of the models tried")
    if no_table:
        print(f"\n{len(no_table)} pages were saved but had no mileage table (largest first):")
        for n, b, m, fname in sorted(no_table, reverse=True)[:10]:
            print(f"  {n:>4}  {b} {m}   -> {RAW / fname}")


def stage_template():
    OUT.mkdir(parents=True, exist_ok=True)
    if TEMPLATE.exists():
        print(f"{TEMPLATE} already exists -- not overwritten (it may hold your entries).")
        return
    top = model_counts()[:TEMPLATE_MODELS]
    all_n = sum(n for _, n in model_counts())
    with TEMPLATE.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["brand", "model_base", "listings", "open_this_page",
                    "petrol_5yr_rs", "diesel_5yr_rs", "cng_5yr_rs", "years_if_not_5", "notes"])
        for (b, m), n in top:
            w.writerow([b, m, n, f"{BASE}/{slug(b)}/{slug(m)}/service-cost", "", "", "", "", ""])
    cov = sum(n for _, n in top)
    print(f"wrote {len(top)} models -> {TEMPLATE}")
    print(f"they cover {cov}/{all_n} listings ({cov / all_n:.0%})")


if __name__ == "__main__":
    stage = sys.argv[1] if len(sys.argv) > 1 else ""
    {"urls": stage_urls, "fetch": stage_fetch, "parse": stage_parse,
     "template": stage_template}.get(stage, lambda: print(__doc__))()
