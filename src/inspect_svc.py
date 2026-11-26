"""Find where the service schedule sits in a real service-cost page.
Run:  python inspect_svc.py   and paste the output."""
import re
from pathlib import Path

import requests
from bs4 import BeautifulSoup

URL = "https://www.cardekho.com/maruti/baleno/service-cost"
html = requests.get(URL, headers={"User-Agent": "college-ml-project/1.0"}, timeout=25).text
Path("data/svc").mkdir(parents=True, exist_ok=True)
Path("data/svc/baleno_debug.html").write_text(html, encoding="utf-8")
soup = BeautifulSoup(html, "html.parser")

print(f"page size: {len(html) // 1024} KB, <table> elements: {len(soup.find_all('table'))}")
for probe in ["1st Service", "Approximate Service Cost", "Select Engine", "27,584", "Paid"]:
    print(f"  {probe!r:<28} appears {html.count(probe)} times")

el = soup.find(string=re.compile(r"1st Service"))
if el:
    print("\nparents of the first '1st Service' text:")
    for p in list(el.parents)[:8]:
        print(f"  <{p.name}> class={p.get('class')}")
    block = el.find_parent(lambda t: t.name in ("table", "ul", "div") and len(t.get_text()) > 150)
    if block:
        print("\nHTML of the surrounding block (first 1500 chars):")
        print(str(block)[:1500])
else:
    i = html.find("1st Service")
    print("\n'1st Service' is not in the visible HTML" +
          (" -- it's inside a script/data blob:" if i >= 0 else " at all."))
    if i >= 0:
        print(html[max(0, i - 600): i + 600])
