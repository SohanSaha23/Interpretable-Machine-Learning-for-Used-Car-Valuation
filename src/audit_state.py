"""
Phase B, step 1 -- audit the embedded __INITIAL_STATE__ data in saved listing pages.

Run:   python audit_state.py
Reads: data/raw/*.html (no new requests)
Writes data/state_fields.csv -- every field path, how often it's filled, example values

Most of the blob is page furniture (menus, other cars' cards). The listing's
own data sits in one or two sub-trees; the output helps find them.
"""

import json
import random
import re
from collections import defaultdict
from pathlib import Path

RAW = Path("data/raw")
OUT = Path("data/state_fields.csv")
SAMPLE = 300
MAX_DEPTH = 9
LIST_PEEK = 3          # look inside the first few items of any list

KEYWORDS = ["inspect", "condition", "rating", "score", "insur", "regist", "rto", "accident",
            "flood", "service", "warrant", "feature", "image", "photo", "colou", "color",
            "seat", "body", "owner", "desc", "comment", "seller", "dealer", "posted", "date",
            "view", "certif", "trust", "emi", "loan", "tyre", "battery", "km", "mileage"]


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


def walk(obj, path, depth, found):
    """Record every leaf path -> example value. Lists collapse to [] ."""
    if depth > MAX_DEPTH:
        return
    if isinstance(obj, dict):
        for k, v in obj.items():
            walk(v, f"{path}.{k}", depth + 1, found)
    elif isinstance(obj, list):
        if not obj:
            found.setdefault(path + "[]", "[]")
        for v in obj[:LIST_PEEK]:
            walk(v, path + "[]", depth + 1, found)
    else:
        if obj not in (None, "", 0, False) and path not in found:
            found[path] = obj


def main():
    files = sorted(RAW.glob("*.html"))
    random.seed(0)
    files = random.sample(files, min(SAMPLE, len(files)))

    filled = defaultdict(int)
    examples = defaultdict(list)
    top_sizes = defaultdict(list)
    parsed = 0

    for f in files:
        state = load_state(f.read_text(encoding="utf-8"))
        if not isinstance(state, dict):
            continue
        parsed += 1
        for k, v in state.items():
            top_sizes[k].append(len(json.dumps(v, ensure_ascii=False)))
        found = {}
        walk(state, "$", 0, found)
        for p, v in found.items():
            filled[p] += 1
            if len(examples[p]) < 3 and str(v) not in examples[p]:
                examples[p].append(str(v)[:70])

    if not parsed:
        print("No __INITIAL_STATE__ found in the sampled pages.")
        return

    rows = sorted(({"path": p, "fill_pct": round(100 * n / parsed, 1),
                    "examples": " | ".join(examples[p])} for p, n in filled.items()),
                  key=lambda r: (-r["fill_pct"], r["path"]))
    with OUT.open("w", encoding="utf-8-sig", newline="") as fh:
        import csv
        w = csv.DictWriter(fh, fieldnames=["path", "fill_pct", "examples"])
        w.writeheader(); w.writerows(rows)

    print(f"parsed state from {parsed}/{len(files)} sampled pages; {len(rows)} distinct field paths")
    print(f"full list -> {OUT}\n")

    print("Largest top-level sections (avg characters) -- the listing's own data is usually one of these:")
    for k, sizes in sorted(top_sizes.items(), key=lambda x: -sum(x[1]) / len(x[1]))[:15]:
        print(f"  {k:<32} {sum(sizes) // len(sizes):>8,}")

    kw = re.compile("|".join(KEYWORDS), re.I)
    hits = [r for r in rows if kw.search(r["path"].split(".")[-1]) and r["fill_pct"] >= 20]
    print(f"\nFields whose name suggests something useful, filled on 20%+ of pages ({len(hits)}; top 70):")
    for r in hits[:70]:
        print(f"  {r['fill_pct']:>5.1f}%  {r['path'][:75]:<75}  e.g. {r['examples'][:60]}")


if __name__ == "__main__":
    main()
