"""Print the serviceCostDetail field from the saved page's embedded data.
Run:  python inspect_svc3.py   (reads data/svc/baleno_debug.html, no new request)"""
import json
from pathlib import Path

html = Path("data/svc/baleno_debug.html").read_text(encoding="utf-8")


def load_state(html):
    i = html.find("__INITIAL_STATE__")
    eq = html.find("=", i)
    rest = html[eq + 1:].lstrip()
    dec = json.JSONDecoder()
    if rest.startswith("{"):
        return dec.raw_decode(rest)[0]
    if rest.startswith("JSON.parse("):                 # state stored as an escaped string
        s, _ = dec.raw_decode(rest[len("JSON.parse("):])
        return json.loads(s)
    raise ValueError("unrecognised state format: " + rest[:80])


def find(obj, target, path="$"):
    if isinstance(obj, dict):
        for k, v in obj.items():
            p = f"{path}.{k}"
            if k == target:
                yield p, v
            yield from find(v, target, p)
    elif isinstance(obj, list):
        for i, v in enumerate(obj[:50]):
            yield from find(v, target, f"{path}[{i}]")


state = load_state(html)
print(f"state loaded: top-level keys = {list(state)[:25]}")

hits = list(find(state, "serviceCostDetail"))
print(f"\nserviceCostDetail found at {len(hits)} place(s)")
for path, val in hits:
    size = len(val) if hasattr(val, "__len__") else "-"
    print(f"\n=== {path}   type={type(val).__name__}  len={size}")
    print(json.dumps(val, indent=1, ensure_ascii=False)[:3500])

Path("data/svc/baleno_state.json").write_text(json.dumps(state, indent=1, ensure_ascii=False),
                                              encoding="utf-8")
print("\nfull state saved -> data/svc/baleno_state.json")
