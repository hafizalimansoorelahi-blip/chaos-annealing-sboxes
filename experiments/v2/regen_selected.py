"""Regenerate S-boxes I and II from their keys with sbox12d/gen.py and compare with results/v2/selected.json."""
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from sbox12d import gen  # noqa: E402

sel = json.load(open(os.path.join(ROOT, "results/v2/selected.json")))
out = {}
for name in ("S-box I", "S-box II"):
    s = sel[name]
    S = gen.pipeline(bytes.fromhex(s["key"]), constrained=(s["operating_point"] == "constrained"))
    out[name] = bool(list(map(int, S)) == s["sbox"])
    print(name, "identical:", out[name], flush=True)
json.dump(out, open(os.path.join(ROOT, "results/v2/regen_selected.json"), "w"))
