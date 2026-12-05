"""Supplementary run: end-to-end blocked GREEDY (distances included, low
memory) on every instance, and naive GREEDY on selected n=20000 seeds.
usage: python supp.py N S0 S1 [--naive]
Appends to results/supp_n{N}.jsonl; checks allocation equals the
neighbour-list GREEDY / naive GREEDY wherever those were saved."""
import sys, json, gc, os, time, resource, numpy as np
from auction import *
n, s0, s1 = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]); naive = "--naive" in sys.argv
out = open(f"results/supp_n{n}.jsonl", "a")
for k in range(s0, s1):
    inst = make_instance(n, k)
    rec = dict(n=n, seed=k)
    gc.collect(); t = time.perf_counter(); g = greedy_blocked(inst); rec["t_greedy_blocked"] = time.perf_counter() - t
    f = f"results/alloc/n{n}_s{k}.npz"
    prev = dict(np.load(f)) if os.path.exists(f) else {}
    if "greedy_owner" in prev: rec["blocked_equals_greedy"] = bool(np.array_equal(g, prev["greedy_owner"]))
    if naive:
        gc.collect(); t = time.perf_counter(); g2 = greedy_naive(inst); rec["t_naive"] = time.perf_counter() - t
        rec["blocked_equals_naive"] = bool(np.array_equal(g, g2))
        prev["naive_owner"] = g2.astype(np.int8)
    prev["greedy_blocked_owner"] = g.astype(np.int8); prev.setdefault("idx", inst["idx"])
    np.savez_compressed(f, **prev)
    rec["maxrss_gb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
    out.write(json.dumps(rec) + "\n"); out.flush()
    print(json.dumps(rec), flush=True)
