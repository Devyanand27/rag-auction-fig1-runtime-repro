import sys, resource, json, numpy as np, time
from auction import *
n, s, solver = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
inst = make_instance(n, s); A = neighbor_matrices(inst)
pk0 = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1e6
opt = {"ipm": dict(solver="ipm"), "dual": dict(solver="simplex", simplex_strategy=1), "primal": dict(solver="simplex", simplex_strategy=4)}[solver]
opt["time_limit"] = float(sys.argv[4]) if len(sys.argv) > 4 else 60.0
r = solve_lp(inst, A, options=opt)
print(n, s, solver, f"status={r[3]} t={r[5]:.1f}s nnz={r[4]:.3g} peak_before_lp={pk0:.2f}GB peak={resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1e6:.2f}GB", flush=True)
