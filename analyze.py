"""Summarise results/raw_n*.jsonl -> results/summary.csv, results/summary.md, results/fig_runtime.png"""
import glob, json, math
import numpy as np, pandas as pd
from scipy import stats
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

PAPER = {1000: (-0.7, 1.3), 5000: (1.9, 4.9), 10000: (3.1, 6.4), 15000: (4.1, 7.5), 20000: (4.65, 8.2)}  # approx. plot readings (LPRMono, GREEDY)
recs = [json.loads(l) for f in sorted(glob.glob("results/raw_n*.jsonl")) for l in open(f)]
df = pd.DataFrame(recs)
# supplementary: blocked (end-to-end) greedy for every instance; naive greedy at n=20000 on 3 seeds
sup = [json.loads(l) for f in sorted(glob.glob("results/supp_n*.jsonl")) for l in open(f)]
if sup:
    sd = pd.DataFrame(sup)
    blk = sd.groupby(["n", "seed"])["t_greedy_blocked"].first().rename("t_greedy_blocked")
    df = df.merge(blk.reset_index(), on=["n", "seed"], how="left")
    if "t_naive" in sd:
        nv = sd.dropna(subset=["t_naive"]).groupby(["n", "seed"])["t_naive"].first().rename("t_naive_supp")
        df = df.merge(nv.reset_index(), on=["n", "seed"], how="left")
        df["t_naive"] = df["t_naive"].fillna(df.pop("t_naive_supp")) if "t_naive" in df else df.pop("t_naive_supp")
df["t_lprmono_e2e"] = df["t_pre"] + df["t_lprmono"]       # neighbours + LPRMono
df["t_greedy_e2e"] = df["t_pre"] + df["t_greedy"]         # neighbours + GREEDY
df.to_csv("results/all_instances.csv", index=False)

def ci_mean(x):
    x = np.asarray(x, float); k = len(x)
    if k < 2: return (x.mean() if k else np.nan, np.nan, np.nan)
    h = stats.t.ppf(0.975, k - 1) * x.std(ddof=1) / math.sqrt(k)
    return x.mean(), x.mean() - h, x.mean() + h

rows = []
for n, g in df.groupby("n"):
    r = dict(n=n, instances=len(g))
    r["skipped_memory"] = int(g["t_pre"].isna().sum())
    r["lp_skipped_memory"] = int(g["t_lprmono"].isna().sum())
    for col, name in [("t_pre", "pre"), ("t_lprmono", "lprmono"), ("t_greedy", "greedy"), ("t_naive", "naive"),
                      ("t_greedy_blocked", "blocked"), ("t_lprmono_e2e", "lprmono_e2e"), ("t_greedy_e2e", "greedy_e2e")]:
        if col not in g: continue
        x = g[col].dropna().astype(float).values
        if len(x) == 0: continue
        m, lo, hi = ci_mean(x); lm, llo, lhi = ci_mean(np.log(x))
        r.update({f"{name}_k": len(x), f"{name}_mean_s": m, f"{name}_ci_lo": lo, f"{name}_ci_hi": hi,
                  f"{name}_median_s": float(np.median(x)), f"{name}_min_s": x.min(), f"{name}_max_s": x.max(),
                  f"{name}_mean_ln": lm, f"{name}_mean_ln_lo": llo, f"{name}_mean_ln_hi": lhi,
                  f"{name}_ln_of_mean": math.log(m)})
    # paired speedups on instances where both ran
    for a, b, lab in [("t_lprmono", "t_greedy", "lprmono_over_greedy"), ("t_naive", "t_lprmono", "naive_over_lprmono"),
                      ("t_naive", "t_greedy", "naive_over_greedy"),
                      ("t_lprmono_e2e", "t_greedy_blocked", "lprmono_e2e_over_blocked"),
                      ("t_lprmono_e2e", "t_greedy_e2e", "lprmono_e2e_over_greedy_e2e")]:
        if a in g and b in g:
            gg = g[[a, b]].dropna().astype(float)
            if len(gg):
                lr = np.log(gg[a] / gg[b]); m, lo, hi = ci_mean(lr)
                r[f"{lab}_geo"] = math.exp(m); r[f"{lab}_geo_lo"] = math.exp(lo) if not np.isnan(lo) else np.nan
                r[f"{lab}_geo_hi"] = math.exp(hi) if not np.isnan(hi) else np.nan
                r[f"{lab}_ratio_of_means"] = gg[a].mean() / gg[b].mean()
                r[f"{lab}_frac_gt1"] = float((gg[a] > gg[b]).mean())
                r[f"{lab}_k"] = len(gg)
    if "W_greedy" in g and "lp_obj" in g:
        gg = g[["W_greedy", "lp_obj", "W_lprmono_expected"]].dropna()
        gg = gg[gg.lp_obj > 0]
        r["greedy_over_lp_mean"] = (gg.W_greedy / gg.lp_obj).mean()
        r["lprmono_expected_over_lp_mean"] = (gg.W_lprmono_expected / gg.lp_obj).mean()
    if "lp_status" in g: r["lp_status"] = dict(g["lp_status"].value_counts(dropna=False))
    if "naive_equals_greedy" in g: r["naive_equals_greedy_all"] = bool(g["naive_equals_greedy"].dropna().all())
    r["maxrss_gb"] = g["maxrss_gb"].max()
    if n in PAPER: r["paper_ln_lprmono"], r["paper_ln_greedy"] = PAPER[n]
    rows.append(r)
S = pd.DataFrame(rows)
S.to_csv("results/summary.csv", index=False)
with open("results/summary.md", "w") as f:
    for r in rows:
        f.write(f"## n = {r['n']}  ({r['instances']} instances, {r['skipped_memory']} skipped by memory cap)\n")
        for k, v in r.items():
            if k not in ("n",): f.write(f"- {k}: {v:.4g}\n" if isinstance(v, float) else f"- {k}: {v}\n")
        f.write("\n")
print(S.T.to_string())

fig, ax = plt.subplots(figsize=(6, 4.5))
for name, lab, c in [("lprmono", "LPRMono (ours)", "C0"), ("greedy", "GREEDY, shared neighbours (ours)", "C1"),
                     ("naive", "GREEDY, on-the-fly distances (ours)", "C2"), ("blocked", "GREEDY, blocked e2e (ours, all instances)", "C3"),
                     ("lprmono_e2e", "neighbours + LPRMono e2e (ours)", "C9"), ("pre", "neighbour precompute (ours)", "C7")]:
    if f"{name}_mean_ln" not in S: continue
    s = S.dropna(subset=[f"{name}_mean_ln"])
    ax.plot(s.n, s[f"{name}_mean_ln"], "o-", color=c, label=lab)
    ax.fill_between(s.n, s[f"{name}_mean_ln_lo"], s[f"{name}_mean_ln_hi"], color=c, alpha=0.25)
pn = sorted(PAPER)
ax.plot(pn, [PAPER[k][0] for k in pn], "x--", color="C0", alpha=.6, label="LPRMono (paper, read off plot)")
ax.plot(pn, [PAPER[k][1] for k in pn], "x--", color="C1", alpha=.6, label="GREEDY (paper, read off plot)")
ax.set_xlabel("n"); ax.set_ylabel("mean ln(runtime / s), 95% CI"); ax.legend(fontsize=7); ax.grid(alpha=.3)
ax.set_title("CIFAR-10, m=3: our measurements vs paper Fig. 1")
fig.tight_layout(); fig.savefig("results/fig_runtime.png", dpi=130)
