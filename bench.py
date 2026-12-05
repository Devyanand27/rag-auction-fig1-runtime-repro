"""Runtime benchmark: LPRMono vs GREEDY on identical CIFAR-10 instances.

usage: python bench.py N SEED_FROM SEED_TO [--naive] [--lp-nnz-cap X] [--lp-time-limit S]

Per instance (seed k, size N) it records, in seconds (time.perf_counter):
  t_pre      neighbour structure (pairwise distances + thresholds), shared input
  t_lprmono  LP build + HiGHS solve + rounding + E[C_i] + burning (Alg. 2)
  t_greedy   CSR->CSC transpose + item-order greedy using the same neighbours
  t_naive    item-order greedy computing distances on the fly (no t_pre needed)
Outputs: results/raw_n{N}.jsonl (one line per instance) and
results/alloc/n{N}_s{k}.npz (allocations, LP solution summaries).
"""
import argparse, gc, json, os, resource, time, platform
import numpy as np
import highspy, scipy
import auction
from auction import *

p = argparse.ArgumentParser()
p.add_argument("n", type=int); p.add_argument("s0", type=int); p.add_argument("s1", type=int)
p.add_argument("--naive", action="store_true")
p.add_argument("--lp-nnz-cap", type=float, default=3e7, help="skip LP (IPM ~70 B/nnz) above this")
p.add_argument("--nbr-nnz-cap", type=float, default=4e7, help="skip whole instance above this (neighbour lists do not fit)")
p.add_argument("--lp-time-limit", type=float, default=3600.0)
p.add_argument("--simplex-nnz-cap", type=float, default=1.5e7)
a = p.parse_args()

os.makedirs("results/alloc", exist_ok=True)
out = open(f"results/raw_n{a.n}.jsonl", "a")

load_cifar()
env = dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
           highspy=getattr(highspy, "__version__", "?"), cpu=platform.processor() or platform.machine(),
           threads=os.environ.get("OMP_NUM_THREADS"), lp="VBS via escalating race over primal/dual simplex and IPM")
T = time.perf_counter
for k in range(a.s0, a.s1):
    inst = make_instance(a.n, k)
    rec = dict(n=a.n, seed=k, theta=inst["theta"].tolist(), alpha=inst["alpha"].tolist(),
               R=inst["R"].tolist(), env=env)
    gc.collect(); t = T()
    try:
        A = neighbor_matrices(inst, nnz_cap=a.nbr_nnz_cap)
    except auction.NnzCapExceeded as ex:
        # Instance too large for this 3 GB machine: neither neighbour-based
        # algorithm can run.  Optionally still time the memory-light naive greedy.
        rec["t_pre"] = None; rec["skipped"] = str(ex)
        rec["t_lprmono"] = rec["t_greedy"] = None
        if a.naive:
            gc.collect(); t = T(); g2 = greedy_naive(inst); rec["t_naive"] = T() - t
            np.savez_compressed(f"results/alloc/n{a.n}_s{k}.npz", idx=inst["idx"], naive_owner=g2.astype(np.int8))
        rec["maxrss_gb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
        out.write(json.dumps(rec) + "\n"); out.flush()
        print(f"n={a.n} s={k} SKIPPED {ex} naive={rec.get('t_naive')}", flush=True)
        continue
    rec["t_pre"] = T() - t
    rec["deg_mean"] = [x.nnz / a.n for x in A]
    lp_nnz_est = sum(x.nnz for x in A) + 3 * a.n * 2
    rec["lp_nnz"] = int(lp_nnz_est)
    save = {}
    order = ["lpr", "greedy"] if k % 2 == 0 else ["greedy", "lpr"]  # alternate order
    for alg in order:
        gc.collect()
        if alg == "lpr":
            if rec["lp_nnz"] > a.lp_nnz_cap:
                rec["t_lprmono"] = None; rec["lp_status"] = "skipped_memory_cap"; continue
            # Virtual best solver over HiGHS {primal simplex, dual simplex, IPM}.
            # Simplex needs ~120 B/nnz in HiGHS, so it is only attempted below
            # --simplex-nnz-cap (3 GB machine).
            cfgs = [("primal", dict(solver="simplex", simplex_strategy=4)),
                    ("dual", dict(solver="simplex", simplex_strategy=1)),
                    ("ipm", dict(solver="ipm"))]
            if rec["lp_nnz"] > a.simplex_nnz_cap:
                cfgs = [("ipm", dict(solver="ipm"))]; rec["simplex_skipped_memory"] = True
            # Escalating race: each round runs every solver with the same time
            # cap T (1 s, 2 s, 4 s, ...).  In the first round where any solver
            # finishes, the fastest finisher is the exact per-instance minimum
            # (all others needed > T).  Robust to simplex stalls.
            best = None; rounds = []
            cap = 1.0 if len(cfgs) > 1 else a.lp_time_limit  # nothing to race with one solver
            while best is None and cap <= a.lp_time_limit:
                for nm, opt in cfgs:
                    gc.collect()
                    res = solve_lp(inst, A, options=dict(opt, time_limit=cap))
                    rounds.append([nm, cap, res[3], res[5]])
                    if res[3] == "Optimal":
                        rec[f"lp_{nm}_obj"] = res[2]; rec[f"t_lp_{nm}"] = res[5]
                        if best is None or res[5] < best[1][5]:
                            best = (nm, res)
                    del res
                cap *= 2
            rec["lp_race"] = rounds
            if best is None:
                rec["t_lprmono"] = None; rec["lp_status"] = "no_solver_finished"; continue
            rec["lp_best_solver"] = best[0]; rec["t_lp_best"] = best[1][5]
            o = lpr_mono_post(inst, A, np.random.default_rng(10_000 + k), best[1])
            rec["t_post"] = o["t_post"]
            rec["t_lprmono"] = o["t_lp"] + o["t_post"]   # headline LPRMono time
            rec.update(lp_status=o["lp_status"], lp_obj=o["lp_obj"], rho=o["rho"].tolist(),
                       keep=o["keep"].tolist(), Cbar_i=o["Cbar_i"].tolist(), ECi=o["ECi"].tolist())
            C_r = coverage(inst, A, o["owner_rounded"]); C_f = coverage(inst, A, o["owner_final"])
            rec["W_lpr_realised"] = float((inst["theta"] * C_r).sum())
            rec["W_lprmono_realised"] = float((inst["theta"] * C_f).sum())
            rec["W_lprmono_expected"] = float((inst["theta"] * o["rho"] * o["ECi"]).sum())
            save.update(lpr_owner_rounded=o["owner_rounded"].astype(np.int8),
                        lprmono_owner_final=o["owner_final"].astype(np.int8))
        else:
            t = T(); Ac = [x.tocsc() for x in A]; g = greedy(inst, Ac); rec["t_greedy"] = T() - t
            del Ac
            rec["W_greedy"] = float((inst["theta"] * coverage(inst, A, g)).sum())
            save["greedy_owner"] = g.astype(np.int8)
    if a.naive:
        del A; gc.collect()
        t = T(); g2 = greedy_naive(inst); rec["t_naive"] = T() - t
        rec["naive_equals_greedy"] = bool(np.array_equal(g2, save["greedy_owner"]))
    rec["maxrss_gb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
    np.savez_compressed(f"results/alloc/n{a.n}_s{k}.npz", idx=inst["idx"], **save)
    out.write(json.dumps(rec) + "\n"); out.flush()
    print(f"n={a.n} s={k} pre={rec['t_pre']:.2f} lpr={rec.get('t_lprmono')} greedy={rec['t_greedy']:.3f} "
          f"naive={rec.get('t_naive')} status={rec.get('lp_status')} nnz={rec['lp_nnz']:.3g}", flush=True)
