"""
October re-crawl -- two jobs, four to six weeks after the first collection.

  A. REVISIT the September listings: which are gone (likely sold), which changed price.
  B. NEW listings posted since September: an independent time-based test set.

Stages:
    python recrawl.py plan       choose which listings to revisit, and write the sampling rule
    python recrawl.py revisit    visit them, record what happened          (~3 hours)
    python recrawl.py new        sitemap -> listings we have never seen    (~1 hour per 1000)
    python recrawl.py report     summarise the revisit

Everything lands in data/recrawl/<date>/ so the September data is never touched.
Each stage can be stopped (Ctrl+C) and resumed: finished work is skipped.

Same rules as the first crawl: robots.txt respected, honest user-agent, 2-4 s between requests.
"""

import gzip
import json
import random
import re
import sys
import time
from datetime import date
from pathlib import Path

import pandas as pd
import requests

import collect          # the September crawler: sitemap walk + page parser
import extract_state    # the embedded-data extractor

BASE = "https://www.cardekho.com"
TODAY = date.today().isoformat()


def _run_folder():
    """One folder per re-crawl run. `plan` creates it (dated today); the later stages -- which may
    run weeks afterwards -- reuse the newest folder that already holds a plan. Override with a
    second argument: python recrawl.py revisit 2026-10-25"""
    if len(sys.argv) > 2:
        return Path("data/recrawl") / sys.argv[2]
    existing = sorted(p for p in Path("data/recrawl").glob("*") if (p / "revisit_plan.csv").exists())
    return existing[-1] if existing else Path("data/recrawl") / TODAY


OUT = _run_folder()
STAMP = OUT.name
RAW_NEW = OUT / "raw_new"
CHANGED = OUT / "raw_changed"
PLAN = OUT / "revisit_plan.csv"
VISITS = OUT / "revisits.jsonl"
NEW_URLS = OUT / "new_urls.txt"

N_RANDOM = 3500                     # random control listings to revisit, on top of every flagged one
N_NEW = 3000                        # how many never-seen listings to collect
HEADERS = collect.HEADERS
DELAY = collect.DELAY
TIMEOUT = collect.TIMEOUT


def nap():
    time.sleep(random.uniform(*DELAY))


def jsonl(path):
    if not path.exists():
        return []
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def append(path, row):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row) + "\n")


# ------------------------------------------------------------------ A1. plan
def stage_plan():
    OUT.mkdir(parents=True, exist_ok=True)
    if PLAN.exists():
        print(f"{PLAN} already exists -- keeping it (the sample must not change mid-crawl)")
        return
    clean = pd.read_csv("data/clean.csv", encoding="utf-8-sig", low_memory=False)
    keep = ["listing_id", "source_url", "price", "brand", "model_base", "year", "km_driven",
            "city", "seller_type"]
    d = clean[keep].copy()

    flags = Path("data/v2/redflags_final.csv")
    if flags.exists():
        rf = pd.read_csv(flags, encoding="utf-8-sig")[["listing_id", "risk_score", "resid_pct"]]
        d = d.merge(rf, on="listing_id", how="left")
    else:
        d["risk_score"], d["resid_pct"] = 0, pd.NA
        print("[plan] redflags_final.csv not found -- revisiting a random sample only")

    flagged = d["risk_score"].fillna(0) >= 3
    rest = d[~flagged].sample(min(N_RANDOM, (~flagged).sum()), random_state=42)
    d["stratum"] = "not selected"
    d.loc[flagged, "stratum"] = "flagged (all)"
    d.loc[rest.index, "stratum"] = "random control"
    plan = d[d["stratum"] != "not selected"].reset_index(drop=True)
    plan.to_csv(PLAN, index=False, encoding="utf-8-sig")

    (OUT / "plan.json").write_text(json.dumps({
        "created": TODAY, "rule": "every listing scored medium/high risk, plus a random control sample",
        "n_flagged": int(flagged.sum()), "n_random": len(rest), "n_total": len(plan),
        "random_seed": 42, "source": "data/clean.csv + data/v2/redflags_final.csv"}, indent=1))
    print(f"revisit plan: {len(plan):,} listings "
          f"({int(flagged.sum())} flagged + {len(rest)} random) -> {PLAN}")


# ------------------------------------------------------------------ A2. revisit
def classify(status, final_url, state):
    """What happened to this listing?"""
    if status in (404, 410):
        return "gone (404)", {}
    if status != 200:
        return f"error ({status})", {}
    if "/used-car-details/" not in final_url:
        return "gone (redirected)", {}
    item = (state or {}).get("item") or {}
    if not item:
        return "no data on page", {}
    rec = extract_state.extract(state)
    sold = (rec.get("s_availability") == "OutOfStock"
            or "sold" in str(rec.get("s_buttons", "")).lower()
            or rec.get("s_is_booked") == 1 or rec.get("s_is_inactive") == 1)
    return ("marked sold/booked" if sold else "still listed"), rec


def stage_revisit():
    plan = pd.read_csv(PLAN, encoding="utf-8-sig")
    done = {v["listing_id"] for v in jsonl(VISITS)}
    todo = plan[~plan["listing_id"].isin(done)]
    print(f"{len(plan):,} in plan, {len(done):,} already visited, {len(todo):,} to go")
    session = requests.Session()
    counts = {}
    for i, row in enumerate(todo.itertuples(), 1):
        try:
            r = session.get(row.source_url, headers=HEADERS, timeout=TIMEOUT)
            state = extract_state.load_state(r.text) if r.status_code == 200 else None
            outcome, rec = classify(r.status_code, r.url, state)
            now = rec.get("s_price_pu")
            visit = {"listing_id": row.listing_id, "outcome": outcome, "status": r.status_code,
                     "price_sept": row.price, "price_now": now,
                     "price_change_pct": (None if not now else round((now / row.price - 1) * 100, 2)),
                     "views": rec.get("s_views"), "buttons": rec.get("s_buttons"),
                     "availability": rec.get("s_availability"),
                     "price_before_discount": rec.get("s_price_before_discount"),
                     "checked_on": TODAY}
            if now and abs(visit["price_change_pct"] or 0) >= 0.5:      # keep the page when the price moved
                CHANGED.mkdir(parents=True, exist_ok=True)
                (CHANGED / f"{row.listing_id}.html.gz").write_bytes(gzip.compress(r.text.encode("utf-8")))
        except Exception as e:
            visit = {"listing_id": row.listing_id, "outcome": "request failed", "error": str(e),
                     "checked_on": TODAY}
        append(VISITS, visit)
        counts[visit["outcome"]] = counts.get(visit["outcome"], 0) + 1
        if i % 50 == 0 or i == len(todo):
            print(f"  {i}/{len(todo)}  " + "  ".join(f"{k}={v}" for k, v in sorted(counts.items())))
        nap()


# ------------------------------------------------------------------ B. new listings
def stage_new():
    OUT.mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    if NEW_URLS.exists():
        urls = [u for u in NEW_URLS.read_text().split() if u]
        print(f"{len(urls):,} new-listing URLs already chosen -- keeping them")
    else:
        seen = set(pd.read_csv("data/clean.csv", encoding="utf-8-sig", usecols=["source_url"])["source_url"])
        old_file = Path("data/urls_full.txt")
        if old_file.exists():
            seen |= set(old_file.read_text().split())
        found = []
        for sm in collect.child_sitemaps(session, collect.SITEMAP_INDEX):
            nap()
            for u in collect.urls_from_sitemap(session, sm):
                if collect.LISTING_URL_PATTERN.search(u) and collect.allowed(u) and u not in seen:
                    found.append(u)
        random.Random(42).shuffle(found)
        urls = found[:N_NEW]
        NEW_URLS.write_text("\n".join(urls))
        print(f"sitemap now lists {len(found):,} listings we have never seen; keeping {len(urls):,} -> {NEW_URLS}")

    RAW_NEW.mkdir(parents=True, exist_ok=True)
    saved = skipped = failed = 0
    for i, url in enumerate(urls, 1):
        path = RAW_NEW / f"{collect.listing_id(url)}.html.gz"
        if path.exists():
            skipped += 1
            continue
        try:
            r = session.get(url, headers=HEADERS, timeout=TIMEOUT)
            r.raise_for_status()
            path.write_bytes(gzip.compress(r.text.encode("utf-8")))
            (RAW_NEW / f"{collect.listing_id(url)}.url").write_text(url)
            saved += 1
        except Exception as e:
            failed += 1
            append(OUT / "new_failed.jsonl", {"url": url, "error": str(e)})
        if i % 50 == 0 or i == len(urls):
            print(f"  {i}/{len(urls)}  saved={saved} skipped={skipped} failed={failed}")
        nap()
    print(f"done. saved={saved} skipped={skipped} failed={failed}")


def stage_parse_new():
    """Parse the new pages exactly as the September ones were parsed."""
    rows, facts = [], []
    for f in sorted(RAW_NEW.glob("*.html.gz")):
        html = gzip.decompress(f.read_bytes()).decode("utf-8")
        url_file = f.with_suffix("").with_suffix(".url")
        url = url_file.read_text().strip() if url_file.exists() else ""
        listing_id = f.name.split(".")[0]
        rows.append({"listing_id": listing_id, **collect.parse_listing(html, url)})
        state = extract_state.load_state(html)
        if isinstance(state, dict) and state.get("item"):
            facts.append({"listing_id": listing_id, **extract_state.extract(state)})
    pd.DataFrame(rows).to_csv(OUT / "listings_new.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(facts).to_csv(OUT / "state_facts_new.csv", index=False, encoding="utf-8-sig")
    print(f"parsed {len(rows)} new listings -> {OUT/'listings_new.csv'} and {OUT/'state_facts_new.csv'}")


# ------------------------------------------------------------------ report
def stage_report():
    v = pd.DataFrame(jsonl(VISITS))
    if v.empty:
        print("no visits recorded yet")
        return
    plan = pd.read_csv(PLAN, encoding="utf-8-sig")
    v = v.merge(plan[["listing_id", "stratum", "risk_score", "brand", "model_base", "price"]],
                on="listing_id", how="left")
    when = sorted(set(v["checked_on"].dropna())) if "checked_on" in v else []
    print(f"{len(v):,} listings revisited (plan from {STAMP}"
          + (f", visited {when[0]}" + (f" to {when[-1]}" if when[-1] != when[0] else "") if when else "") + ")\n")
    print("what happened:")
    print(v["outcome"].value_counts().to_string())

    print("\nby group (% of each):")
    print(pd.crosstab(v["stratum"], v["outcome"], normalize="index").mul(100).round(1).to_string())

    live = v[v["price_now"].notna()]
    if len(live):
        cut = live[live["price_change_pct"] < -0.5]
        print(f"\nstill listed with a price: {len(live):,}")
        print(f"  price cut: {len(cut):,} ({len(cut)/len(live)*100:.1f}%), median cut "
              f"{cut['price_change_pct'].median():.1f}%" if len(cut) else "  no price cuts")
        print(f"  price raised: {(live['price_change_pct'] > 0.5).sum():,}")
        print("\nmedian price change by group (%):")
        print(live.groupby("stratum")["price_change_pct"].agg(["size", "median"]).round(2).to_string())
    print(f"\nsaved pages for changed listings: {len(list(CHANGED.glob('*.gz'))) if CHANGED.exists() else 0}")


if __name__ == "__main__":
    stage = sys.argv[1] if len(sys.argv) > 1 else ""
    {"plan": stage_plan, "revisit": stage_revisit, "new": stage_new,
     "parse-new": stage_parse_new, "report": stage_report}.get(stage, lambda: print(__doc__))()
