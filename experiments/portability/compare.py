"""Compare two orbit reports key by key."""
import json
import sys


def load(p):
    d = json.load(open(p))
    return d["meta"], {r["key"]: r for r in d["results"]}


def compare(a, b):
    ma, A = load(a)
    mb, B = load(b)
    keys = [k for k in A if k in B]
    same = {f: 0 for f in ("P", "x_final", "stream_hash", "x_end")}
    n_stream = 0
    first_cp = []
    for k in keys:
        for f in ("P", "x_final"):
            same[f] += A[k][f] == B[k][f]
        if "stream_hash" in A[k] and "stream_hash" in B[k]:
            n_stream += 1
            same["stream_hash"] += A[k]["stream_hash"] == B[k]["stream_hash"]
            same["x_end"] += A[k]["x_end"] == B[k]["x_end"]
            ca, cb = A[k]["checkpoints"], B[k]["checkpoints"]
            d = next((i for i, (u, v) in enumerate(zip(ca, cb)) if u != v), None)
            first_cp.append(None if d is None else (d + 1) * 100_000)
    return {"a": ma, "b": mb, "keys": len(keys), "P_same": same["P"], "x_final_same": same["x_final"],
            "stream_keys": n_stream, "stream_same": same["stream_hash"], "x_end_same": same["x_end"],
            "first_differing_checkpoint": first_cp}


if __name__ == "__main__":
    print(json.dumps(compare(sys.argv[1], sys.argv[2]), indent=1))
