"""Check whether service-cost data is embedded in the saved page's JSON.
Run:  python inspect_svc2.py   (reads data/svc/baleno_debug.html, no new request)"""
import re
from pathlib import Path

html = Path("data/svc/baleno_debug.html").read_text(encoding="utf-8")

print("number probes (the Baleno figures, without commas):")
for p in ["27584", "26446", "2641", "5943", "10000"]:
    print(f"  {p:<8} appears {html.count(p)} times")

print("\nmarkers:")
for p in ["__INITIAL_STATE__", "serviceCost", "ServiceCost", "serviceSchedule",
          "maintenanceCost", "maintenance", "/api/"]:
    print(f"  {p:<20} appears {html.count(p)} times")

keys = sorted(set(re.findall(r'"([A-Za-z_]*(?:[Ss]ervice|[Mm]aintenance)[A-Za-z_]*)"\s*:', html)))
print(f"\nJSON keys mentioning service/maintenance ({len(keys)}):")
print("  " + ", ".join(keys[:60]) if keys else "  none")

for p in ["27584", "serviceCost", "maintenanceCost", "serviceSchedule"]:
    i = html.find(p)
    if i >= 0:
        print(f"\n--- context around first {p!r} ---")
        print(html[max(0, i - 500): i + 700])
        break

apis = sorted(set(re.findall(r'["\'](/api/[^"\'\s]{0,80})', html)))
if apis:
    print("\n/api/ paths referenced in the page (first 15):")
    for a in apis[:15]:
        print("  ", a)
