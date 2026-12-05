"""Compare HiGHS LP algorithms on given instances (used to pick the LP solver
configuration for LPRMono; logged in results/solver_probe.log)."""
import sys, time, numpy as np, highspy
from auction import *
n = int(sys.argv[1]); seeds = [int(s) for s in sys.argv[2].split(",")]
configs = [c.split(":") for c in sys.argv[3].split(",")] if len(sys.argv) > 3 else [["simplex"], ["ipm"], ["pdlp"]]
tl = float(sys.argv[4]) if len(sys.argv) > 4 else 600
orig = highspy.Highs.passModel
for seed in seeds:
    inst = make_instance(n, seed); A = neighbor_matrices(inst)
    for cfg in configs:
        solver = cfg[0]; extra = dict(kv.split("=") for kv in cfg[1:])
        def pm(self, lp, solver=solver, extra=extra):
            self.setOptionValue("solver", solver)
            for k, v in extra.items():
                try: v = int(v)
                except ValueError: pass
                self.setOptionValue(k, v)
            self.setOptionValue("time_limit", tl)
            return orig(self, lp)
        highspy.Highs.passModel = pm
        t = time.perf_counter(); Xb, Cb, obj, st, nnz = solve_lp(inst, A); dt = time.perf_counter() - t
        print(f"n={n} seed={seed} alpha={np.round(inst['alpha'],2)} {cfg} {dt:.2f}s status={st} obj={obj:.6f} nnz={nnz}", flush=True)
