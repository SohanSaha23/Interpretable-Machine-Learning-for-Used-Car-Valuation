"""
Inspect saved listing pages to find where the car data actually lives.
Run:  python inspect_page.py
Paste the full output back into the chat.
"""

import json
import re
from pathlib import Path

from bs4 import BeautifulSoup

RAW = Path("data/raw")
files = sorted(RAW.glob("*.html"))
if not files:
    raise SystemExit("No HTML files in data/raw -- run fetch first.")

path = files[0]
html = path.read_text(encoding="utf-8")
soup = BeautifulSoup(html, "html.parser")

print(f"file: {path.name}   size: {len(html) // 1024} KB")
print(f"url:  {(path.with_suffix('.url')).read_text().strip() if path.with_suffix('.url').exists() else '?'}")
print(f"title: {soup.title.get_text(strip=True) if soup.title else '(none)'}")
print(f"h1:    {soup.h1.get_text(' ', strip=True) if soup.h1 else '(none)'}")

# 1. JSON-LD blocks and their types
print("\n--- JSON-LD ---")
blocks = soup.find_all("script", type="application/ld+json")
print(f"{len(blocks)} block(s)")
for i, tag in enumerate(blocks):
    try:
        data = json.loads(tag.string or "")
    except Exception as e:
        print(f"  [{i}] unparseable: {e}")
        continue
    items = data if isinstance(data, list) else data.get("@graph", [data])
    for item in items:
        if isinstance(item, dict):
            keys = list(item.keys())[:12]
            print(f"  [{i}] @type={item.get('@type')}  keys={keys}")

# 2. Big embedded state blobs
print("\n--- embedded state scripts ---")
markers = ["__NEXT_DATA__", "__INITIAL_STATE__", "__PRELOADED_STATE__",
           "__NUXT__", "__APOLLO_STATE__", "window.__"]
for m in markers:
    if m in html:
        print(f"  found marker: {m}")
big = sorted(soup.find_all("script"), key=lambda s: len(s.string or ""), reverse=True)[:3]
for s in big:
    body = s.string or ""
    print(f"  script id={s.get('id')} type={s.get('type')} len={len(body)} "
          f"starts: {body[:90].strip()!r}")

# 3. Where do price / km / year strings appear?
print("\n--- text snippets ---")
for label, pattern in [("price", r"(?:₹|Rs\.?)\s?[\d.,]+\s?(?:Lakh|Crore|L)?"),
                       ("km",    r"[\d,]{3,}\s?(?:kms?|KM)"),
                       ("year",  r"\b(?:20[0-2]\d|199\d)\b")]:
    hits = [m.start() for m in re.finditer(pattern, html)][:2]
    print(f"  {label}: {len(re.findall(pattern, html))} matches")
    for h in hits:
        ctx = html[max(0, h - 60): h + 60].replace("\n", " ")
        print(f"     ...{ctx}...")

print("\n--- visible text sample ---")
text = soup.get_text(" ", strip=True)
print(f"visible text length: {len(text)} chars")
print(text[:400])
