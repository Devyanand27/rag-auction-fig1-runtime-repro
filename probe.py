import sys, time, numpy as np, psutil, os
from auction import *
n = int(sys.argv[1]); seeds = [int(s) for s in sys.argv[2].split(",")]
naive = len(sys.argv) > 3
load_cifar()
for seed in seeds:
    inst = make_instance(n, seed)
    t = time.perf_counter(); A = neighbor_matrices(inst); tpre = time.perf_counter() - t
    deg = [a.nnz / n for a in A]
    t = time.perf_counter(); out = lpr_mono(inst, A, np.random.default_rng(seed)); tl = time.perf_counter() - t
    Ac = [a.tocsc() for a in A]
    t = time.perf_counter(); g = greedy(inst, Ac); tg = time.perf_counter() - t
    s = f"n={n} seed={seed} alpha={np.round(inst['alpha'],2)} theta={inst['theta']} deg={np.round(deg,1)} pre={tpre:.2f}s lpr={tl:.2f}s ({out['lp_status']}, nnz={out['lp_nnz']}) greedy={tg:.3f}s"
    if naive:
        t = time.perf_counter(); g2 = greedy_naive(inst); tn = time.perf_counter() - t
        s += f" naive={tn:.2f}s same={np.array_equal(g, g2)}"
    W_lp = out["lp_obj"]; Wg = (inst["theta"] * coverage(inst, A, g)).sum()
    s += f" W_greedy/LP={Wg / W_lp if W_lp else float('nan'):.4f} rss={psutil.Process().memory_info().rss/1e9:.2f}GB"
    print(s, flush=True)
