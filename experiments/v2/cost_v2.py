"""Cost of the revised generator.

timing : one process, no other load, 5 keys; wall time of every stage (after Numba compilation) and the
         peak working set of the process; sizes of the arrays the annealing keeps.
timing_pinned : the same with the process pinned to one logical processor at a time (e.g. one performance and one
         efficiency core of a hybrid processor; see cpu_classes.py), each final S-box checked against the batch.
budget : quality versus annealing budget; Stage 3 and Stage 4 each run B swaps (B from 62 500 to
         2 000 000), constrained Stage 4, 40 keys of the batch; NLv, DU and average coordinate NL.
Writes results/v2/cost_v2.json (both parts merged).
"""
import ctypes
import json
import os
import platform
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from sbox12d import gen  # noqa: E402
from sbox12d.core import ALL_COMPONENTS, N_ITER, N_OUT, NEIGH_W, SELF_W, SIGNS32  # noqa: E402
from sbox12d.metrics import analyse  # noqa: E402

KEYS = json.load(open(os.path.join(ROOT, "experiments/portability/keys300.json")))
OUT = os.path.join(ROOT, "results/v2/cost_v2.json")
BUDGETS = [62_500, 125_000, 250_000, 500_000, 1_000_000, 2_000_000]


def peak_working_set_mb():
    if platform.system() != "Windows":
        import resource
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    class PMC(ctypes.Structure):
        _fields_ = [("cb", ctypes.c_ulong), ("PageFaultCount", ctypes.c_ulong),
                    ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]
    c = PMC()
    c.cb = ctypes.sizeof(PMC)
    k32 = ctypes.WinDLL("kernel32")
    k32.GetCurrentProcess.restype = ctypes.c_void_p
    k32.K32GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.POINTER(PMC), ctypes.c_ulong]
    k32.K32GetProcessMemoryInfo.restype = ctypes.c_int
    if not k32.K32GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(c), c.cb):
        return float("nan")
    return c.PeakWorkingSetSize / 2 ** 20


def pin_to_cpu(cpu):
    """Restrict this process to one logical processor (Windows), so that a hybrid processor does not move it
    between performance and efficiency cores during the measurement."""
    k32 = ctypes.WinDLL("kernel32")
    k32.GetCurrentProcess.restype = ctypes.c_void_p
    k32.SetProcessAffinityMask.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    k32.SetProcessAffinityMask.restype = ctypes.c_int
    if not k32.SetProcessAffinityMask(k32.GetCurrentProcess(), 1 << cpu):
        raise OSError("SetProcessAffinityMask failed")


def timing_pinned(cpus, n_keys=5):
    """Time the pipeline with the process pinned to each logical processor in turn (one key set per processor).
    Every final S-box is compared with the batch (results/v2/batch.jsonl)."""
    sys.path.insert(0, os.path.join(ROOT, "experiments", "v2"))
    from cpu_classes import cpu_sets
    eff = {c["logical"]: c["efficiency_class"] for c in cpu_sets()}
    top = max(eff.values())
    batch = {r["key"]: r["constrained"]["final"] for r in map(json.loads, open(os.path.join(ROOT, "results/v2/batch.jsonl")))}
    names = ["orbit and ranking", "Stage 3 (1e6 swaps)", "Stage 4a (1e6 swaps)", "output basis and constant"]
    out = {"machine": platform.processor(), "python": sys.version.split()[0], "keys": n_keys, "by_cpu": {}}
    for cpu in cpus:
        pin_to_cpu(cpu)
        timed_pipeline(bytes.fromhex(KEYS[0]))        # compile / warm up on this processor
        rows = []
        for k in range(n_keys):
            dt, S = timed_pipeline(bytes.fromhex(KEYS[k]))
            assert np.array_equal(S, np.array(batch[KEYS[k]])), k
            rows.append(dt)
        R = np.array(rows)
        label = f"{'performance' if eff[cpu] == top else 'efficiency'} core (logical processor {cpu})"
        out["by_cpu"][label] = {
            "efficiency_class": eff[cpu],
            "seconds_mean": {n: float(v) for n, v in zip(names, R.mean(axis=0))},
            "seconds_min": {n: float(v) for n, v in zip(names, R.min(axis=0))},
            "seconds_max": {n: float(v) for n, v in zip(names, R.max(axis=0))},
            "total_per_key": [float(v) for v in R.sum(axis=1)],
            "total_mean": float(R.sum(axis=1).mean()),
            "per_swap_microseconds": float(R[:, 1:3].sum(axis=1).mean() / 2e6 * 1e6)}
        print(label, json.dumps(out["by_cpu"][label]), flush=True)
    out["peak_working_set_mib_process"] = peak_working_set_mb()
    out["annealing_state_bytes"] = {"Walsh matrix (int32, 256x256)": 256 * 256 * 4, "DDT (int64, 256x256)": 256 * 256 * 8,
                                    "sign table (int32, 256x256)": SIGNS32.nbytes, "S-box, best S-box, counters": 6 * 256 * 8}
    out["annealing_state_total_kib"] = sum(out["annealing_state_bytes"].values()) / 1024
    return out


def timed_pipeline(key):
    t = [time.perf_counter()]
    s, x = gen.run_orbit(gen.key_to_state(key), N_ITER, N_OUT, SELF_W, NEIGH_W)
    P = gen.ranking(s)
    t.append(time.perf_counter())
    S3, _, _, _, _ = gen.anneal(P, x, gen.STAGE3, ALL_COMPONENTS)
    t.append(time.perf_counter())
    S4, _, _, _, _ = gen.anneal(S3, x, gen.STAGE4, gen.STAGE4_WEIGHTS, gen.walsh_max(S3),
                                gen.differential_uniformity(S3))
    t.append(time.perf_counter())
    T = gen.apply_output_rows(S4, gen.best_output_basis(S4))
    c, _, _ = gen.output_constant(T)
    t.append(time.perf_counter())
    return np.diff(t), T ^ c


def timing(n_keys=5):
    timed_pipeline(bytes.fromhex(KEYS[0]))            # compile
    rows = []
    for k in range(n_keys):
        dt, S = timed_pipeline(bytes.fromhex(KEYS[k]))
        assert np.array_equal(S, gen.pipeline(bytes.fromhex(KEYS[k])))
        rows.append(dt)
    R = np.array(rows)
    names = ["orbit and ranking", "Stage 3 (1e6 swaps)", "Stage 4a (1e6 swaps)", "output basis and constant"]
    W = gen.walsh_max  # noqa: F841  (arrays below are those cd_sa allocates)
    arrays = {"Walsh matrix (int32, 256x256)": 256 * 256 * 4, "DDT (int64, 256x256)": 256 * 256 * 8,
              "sign table (int32, 256x256)": SIGNS32.nbytes, "S-box, best S-box, counters": 6 * 256 * 8}
    return {"machine": platform.processor(), "python": sys.version.split()[0], "keys": n_keys,
            "seconds_mean": {n: float(v) for n, v in zip(names, R.mean(axis=0))},
            "seconds_min": {n: float(v) for n, v in zip(names, R.min(axis=0))},
            "seconds_max": {n: float(v) for n, v in zip(names, R.max(axis=0))},
            "total_mean": float(R.sum(axis=1).mean()),
            "per_swap_microseconds": float(R[:, 1:3].mean() / 1e6 * 1e6),
            "annealing_state_bytes": arrays, "annealing_state_total_kib": sum(arrays.values()) / 1024,
            "peak_working_set_mib_process": peak_working_set_mb()}


def budget_task(args):
    idx, B = args
    key = bytes.fromhex(KEYS[idx])
    st3 = dict(gen.STAGE3, n_iters=B, epoch=max(1, B // 200))
    st4 = dict(gen.STAGE4, n_iters=B, epoch=max(1, B // 200))
    s, x = gen.run_orbit(gen.key_to_state(key), N_ITER, N_OUT, SELF_W, NEIGH_W)
    S3, _, _, _, _ = gen.anneal(gen.ranking(s), x, st3, ALL_COMPONENTS)
    S4, _, _, _, _ = gen.anneal(S3, x, st4, gen.STAGE4_WEIGHTS, gen.walsh_max(S3), gen.differential_uniformity(S3))
    T = gen.apply_output_rows(S4, gen.best_output_basis(S4))
    c, _, _ = gen.output_constant(T)
    a3, a = analyse(S3, full=False), analyse(T ^ c, full=False)
    return idx, B, a3["nl_vectorial"], a3["du"], a["nl_vectorial"], a["du"], a["nl_coord_avg"], a["nl_coord_min"]


def budget(n_keys=40):
    tasks = [(i, B) for B in BUDGETS for i in range(n_keys)]
    with ProcessPoolExecutor(int(os.environ.get("NPROC", os.cpu_count()))) as ex:
        res = list(ex.map(budget_task, tasks))
    out = {"keys": n_keys, "note": "epoch = B/200 so that every budget runs the same temperature schedule"}
    for B in BUDGETS:
        r = np.array([x[2:] for x in res if x[1] == B], float)
        out[str(B)] = {"stage3_nlv_mean": float(r[:, 0].mean()),
                       "stage3_nlv_hist": {str(int(v)): int(np.sum(r[:, 0] == v)) for v in np.unique(r[:, 0])},
                       "stage3_du_hist": {str(int(v)): int(np.sum(r[:, 1] == v)) for v in np.unique(r[:, 1])},
                       "final_nlv_mean": float(r[:, 2].mean()),
                       "final_du_hist": {str(int(v)): int(np.sum(r[:, 3] == v)) for v in np.unique(r[:, 3])},
                       "final_avg_mean": float(r[:, 4].mean()), "final_min_coord_mean": float(r[:, 5].mean())}
        print(B, out[str(B)], flush=True)
    return out


def main():
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    res = json.load(open(OUT)) if os.path.exists(OUT) else {}
    if what in ("timing", "all"):
        res["timing"] = timing()
        print(json.dumps(res["timing"], indent=1), flush=True)
    if what == "timing_pinned":                      # e.g. cost_v2.py timing_pinned 10 4
        cpus = [int(v) for v in sys.argv[2:]] or [10, 4]
        res["timing_pinned"] = timing_pinned(cpus)
        res = {**json.load(open(OUT)), "timing_pinned": res["timing_pinned"]} if os.path.exists(OUT) else res
    if what in ("budget", "all"):
        res["budget"] = budget()
    json.dump(res, open(OUT, "w"), indent=1)


if __name__ == "__main__":
    main()
