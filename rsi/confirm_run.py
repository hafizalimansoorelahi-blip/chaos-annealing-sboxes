"""Confirmatory ablation of the orbit source: 200 new keys, the same six sources, the unchanged pipeline of
experiments/v2/ablation_v2.py. Protocol: rsi/confirm_PREREG.md. Resumable: finished (source, key) pairs are skipped.
  .venv/Scripts/python.exe rsi/confirm_run.py reproduce    # one stored S-box per source, old keys only
  .venv/Scripts/python.exe rsi/confirm_run.py run
"""
import ctypes, json, os, sys, time
from concurrent.futures import ProcessPoolExecutor, as_completed
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, 'experiments', 'v2')]
import ablation_v2 as A                              # noqa: E402
from sbox12d.batch import batch_keys                 # noqa: E402
SEED, N, WORKERS = 20261228, 200, 12
OUT = os.path.join(ROOT, 'results/v2/confirm_sboxes.jsonl')


def low_priority():                                  # leave the computer usable while the runs go on
    ctypes.windll.kernel32.SetPriorityClass(ctypes.c_void_p(-1), 0x4000)


def keys():
    return [k.hex() for k in batch_keys(N, seed=SEED)]


def reproduce():
    old = {}
    for l in open(A.OUT, encoding='utf8'):
        r = json.loads(l); old.setdefault(r['variant'], r)
    with ProcessPoolExecutor(6, initializer=low_priority) as ex:
        for new in ex.map(A.sbox_task, [(v, r['key']) for v, r in old.items()]):
            r = old[new['variant']]
            same = all(new[k] == r[k] for k in r if not k.startswith('t_'))
            print(f"{new['variant']:28s} identical to the stored row: {same}  {new['t_stage3'] + new['t_stage4']:.0f} s", flush=True)


def run():
    done = {(r['variant'], r['key']) for r in map(json.loads, open(OUT))} if os.path.exists(OUT) else set()
    tasks = [(v, k) for k in keys() for v in A.VARIANTS if (v, k) not in done]
    print(len(tasks), 'tasks', flush=True); t0 = time.time()
    with ProcessPoolExecutor(WORKERS, initializer=low_priority) as ex, open(OUT, 'a') as f:
        for n, fu in enumerate(as_completed([ex.submit(A.sbox_task, t) for t in tasks]), 1):
            f.write(json.dumps(fu.result()) + '\n'); f.flush()
            if n % 60 == 0 or n == len(tasks):
                print(f'{n}/{len(tasks)} {time.time() - t0:.0f} s', flush=True)


if __name__ == '__main__':
    {'reproduce': reproduce, 'run': run}[sys.argv[1]]()
