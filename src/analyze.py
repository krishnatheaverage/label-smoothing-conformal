"""
analyze.py -- FMLDS 2026 label-smoothing x conformal-adaptivity.

Matched-accuracy protocol (same as phase0): pick the common reachable target
accuracy, take each run's earliest epoch reaching it, evaluate split-conformal
APS/RAPS with multiple conformal splits per run, aggregate mean +/- std over SEEDS.

Emits:
  results/metrics.json         per-(eps,method) mean/std + trend stats + per-stratum
  paper/table_main.tex         booktabs main results table
  figures/fig_trend.png        set size & SSCV vs eps (APS/RAPS by linetype+shape)
  figures/fig_strata.png       per-set-size stratum coverage, eps=0 vs eps=max

Figure style: plotnine theme_bw, grayscale, series by linetype+shape (no color).
"""
import os, sys, glob, json
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
import conformal as C

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = os.path.join(ROOT, "results")
FIG = os.path.join(ROOT, "figures")
PAP = os.path.join(ROOT, "paper")
os.makedirs(FIG, exist_ok=True); os.makedirs(PAP, exist_ok=True)
ALPHA = 0.1
N_SPLIT = 10          # conformal split repeats per run
MIN_COUNT = 20        # min stratum size for SSCV
EPS_KEEP = (0.0, 0.05, 0.1)  # eps=0.2 excluded (training-unstable); guards against stray backfill npz


def load_runs():
    yte = np.load(os.path.join(R, "labels.npz"))["yte"]
    runs = {}
    for f in sorted(glob.glob(os.path.join(R, "probs_eps*_seed*.npz"))):
        d = np.load(f)
        eps = float(d["eps"]); seed = int(d["seed"])
        if eps not in EPS_KEEP:
            print(f"skipping {os.path.basename(f)} (eps={eps} not in EPS_KEEP)")
            continue
        runs.setdefault(eps, []).append({"P": d["P"].astype(np.float32), "acc": d["acc"], "seed": seed})
    return yte, runs


def strata_coverage(P, y, alpha, method, seed, n_cal=5000, lam=0.01, kreg=5):
    """One conformal split; return (metrics dict, {size: (cov, count)})."""
    rng = np.random.RandomState(seed)
    n = len(y); perm = rng.permutation(n)
    cal, te = perm[:n_cal], perm[n_cal:]
    Pc, yc, Pt, yt = P[cal], y[cal], P[te], y[te]
    uc = rng.uniform(size=len(cal)); ut = rng.uniform(size=len(te))
    target = 1 - alpha
    if method == "aps":
        sc = C.aps_scores(Pc, yc, uc); qh = C.qhat_from_scores(sc, alpha)
        sets = C.build_sets_aps(Pt, qh, ut)
    else:
        sc = C.raps_true_scores(Pc, yc, uc, lam, kreg); qh = C.qhat_from_scores(sc, alpha)
        sets = C.build_sets_raps(Pt, qh, ut, lam, kreg)
    info = C.size_stratified_coverage(sets, yt)
    m = {"cov": info["cov"], "size": info["size"], "sscv": C.sscv(info, target, MIN_COUNT),
         "ece": C.ece(Pt, yt), "acc": float((Pt.argmax(1) == yt).mean())}
    return m, info["strata"]


def main():
    yte, runs = load_runs()
    eps_levels = sorted(runs.keys())
    nseeds = {e: len(runs[e]) for e in eps_levels}
    peak = min(min(r["acc"].max() for r in runs[e]) for e in eps_levels)
    target = peak - 0.01
    print(f"eps levels: {eps_levels}  seeds/eps: {nseeds}")
    print(f"matched-accuracy target = {target:.4f}\n")

    # per-seed metrics, aggregated over conformal splits; keep seed-level values for stats
    per = {m: {e: {"sscv": [], "size": [], "cov": [], "ece": [], "acc": []}
               for e in eps_levels} for m in ("aps", "raps")}
    strata_acc = {m: {e: {} for e in eps_levels} for m in ("aps", "raps")}  # size -> [cov...]
    strata_cnt = {m: {e: {} for e in eps_levels} for m in ("aps", "raps")}
    matched_ep = {e: [] for e in eps_levels}
    for e in eps_levels:
        for r in runs[e]:
            ep = int(np.argmax(r["acc"] >= target))
            if r["acc"][ep] < target:
                ep = int(np.argmax(r["acc"]))
            matched_ep[e].append(ep + 1)  # 1-indexed for reporting
            P = r["P"][ep]
            for m in ("aps", "raps"):
                mm = [strata_coverage(P, yte, ALPHA, m, s) for s in range(N_SPLIT)]
                for k in ("sscv", "size", "cov", "ece", "acc"):
                    per[m][e][k].append(float(np.mean([x[0][k] for x in mm])))
                # accumulate per-stratum coverage weighted mean across splits
                acc_s = {}; cnt_s = {}
                for _, strata in mm:
                    for sz, (cov, cnt) in strata.items():
                        acc_s[sz] = acc_s.get(sz, 0.0) + cov * cnt
                        cnt_s[sz] = cnt_s.get(sz, 0) + cnt
                for sz in acc_s:
                    strata_acc[m][e].setdefault(sz, []).append(acc_s[sz] / cnt_s[sz])
                    strata_cnt[m][e].setdefault(sz, []).append(cnt_s[sz] / N_SPLIT)

    from scipy import stats

    def agg(vals):
        a = np.array(vals); n = len(a)
        return {"mean": float(a.mean()), "std": float(a.std(ddof=1)) if n > 1 else 0.0, "n": n}

    out = {"target_acc": float(target), "alpha": ALPHA, "eps_levels": eps_levels,
           "nseeds": nseeds, "n_split": N_SPLIT,
           "matched_epochs": {str(e): matched_ep[e] for e in eps_levels},
           "metrics": {}, "trend": {}, "strata": {}}
    print(f"{'eps':>6} | {'method':>5} | {'acc':>13} | {'ECE':>13} | {'SSCV':>15} | {'size':>13} | {'cov':>13}")
    print("-" * 96)
    for m in ("aps", "raps"):
        out["metrics"][m] = {}
        for e in eps_levels:
            g = {k: agg(per[m][e][k]) for k in ("sscv", "size", "cov", "ece", "acc")}
            out["metrics"][m][e] = g
            print(f"{e:>6} | {m:>5} | {g['acc']['mean']:.4f}+/-{g['acc']['std']:.3f} | "
                  f"{g['ece']['mean']:.4f}+/-{g['ece']['std']:.3f} | "
                  f"{g['sscv']['mean']:.4f}+/-{g['sscv']['std']:.4f} | "
                  f"{g['size']['mean']:.3f}+/-{g['size']['std']:.3f} | "
                  f"{g['cov']['mean']:.4f}+/-{g['cov']['std']:.4f}")

    # trend stats: pool seed-level points (eps, value), Spearman rho + p; and
    # paired test eps_min vs eps_max across seeds (matched seed indices where possible)
    print("\n=== TREND STATS (seed-level points pooled) ===")
    for m in ("aps", "raps"):
        out["trend"][m] = {}
        for k in ("sscv", "size", "cov", "ece"):
            xs, ys = [], []
            for e in eps_levels:
                for v in per[m][e][k]:
                    xs.append(e); ys.append(v)
            rho, p = stats.spearmanr(xs, ys)
            # paired lowest vs highest eps across common seeds
            lo, hi = per[m][eps_levels[0]][k], per[m][eps_levels[-1]][k]
            npair = min(len(lo), len(hi))
            if npair >= 2:
                w = stats.wilcoxon(np.array(lo[:npair]), np.array(hi[:npair]))
                wp = float(w.pvalue)
            else:
                wp = float("nan")
            out["trend"][m][k] = {"spearman_rho": float(rho), "spearman_p": float(p),
                                  "wilcoxon_p_lo_vs_hi": wp,
                                  "delta_hi_minus_lo": float(np.mean(hi) - np.mean(lo))}
            print(f"[{m}] {k:>5}: rho={rho:+.3f} p={p:.3g} | "
                  f"delta(eps{eps_levels[-1]}-eps{eps_levels[0]})={np.mean(hi)-np.mean(lo):+.4f} "
                  f"wilcoxon_p={wp:.3g}")

    # strata (mean coverage per size, averaged over seeds) for eps_min and eps_max
    for m in ("aps", "raps"):
        out["strata"][m] = {}
        for e in (eps_levels[0], eps_levels[-1]):
            out["strata"][m][e] = {int(sz): {"cov": float(np.mean(v)),
                                             "count": float(np.mean(strata_cnt[m][e][sz]))}
                                   for sz, v in sorted(strata_acc[m][e].items())}

    json.dump(out, open(os.path.join(R, "metrics.json"), "w"), indent=2)
    print(f"\nwrote {os.path.join(R,'metrics.json')}")

    make_table(out)
    make_figures(out, eps_levels)


def make_table(out):
    """One row per eps. Coverage/size shown once (APS; RAPS default-penalty coincides
    to <0.01, disclosed in Sec. III-C of the paper); SSCV shown for both methods.
    Includes the matched-epoch column."""
    eps_levels = out["eps_levels"]
    me = out.get("matched_epochs", {})
    lines = [
        r"\begin{tabular}{lccccccc}",
        r"\toprule",
        r"$\varepsilon$ & Epoch & Acc. & ECE & Coverage & Set size & SSCV (APS) & SSCV (RAPS) \\",
        r"\midrule",
    ]
    for e in eps_levels:
        ga, gr = out["metrics"]["aps"][e], out["metrics"]["raps"][e]
        def cell(g, k, dp):
            x = g[k]
            return f"{x['mean']:.{dp}f}$\\pm${x['std']:.{dp}f}"
        ep = np.array(me.get(str(e), me.get(e, [])), dtype=float)
        epcell = f"{ep.mean():.1f}$\\pm${ep.std(ddof=1):.1f}" if len(ep) > 1 else "--"
        lines.append(
            f"{e:g} & {epcell} & {cell(ga,'acc',3)} & {cell(ga,'ece',3)} & "
            f"{cell(ga,'cov',3)} & {cell(ga,'size',2)} & {cell(ga,'sscv',3)} & {cell(gr,'sscv',3)} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    open(os.path.join(PAP, "table_main.tex"), "w").write("\n".join(lines))
    print(f"wrote {os.path.join(PAP,'table_main.tex')}")


def make_figures(out, eps_levels):
    from plotnine import (ggplot, aes, geom_line, geom_point, geom_errorbar, geom_col,
                          facet_wrap, theme_bw, theme, labs, scale_linetype_manual,
                          scale_shape_manual, scale_fill_manual, element_text, position_dodge)

    # ---- Fig 1: SSCV and mean set size vs eps, APS/RAPS by linetype+shape ----
    rows = []
    for m in ("aps", "raps"):
        for e in eps_levels:
            g = out["metrics"][m][e]
            for metric, key in (("Mean set size", "size"), ("SSCV", "sscv")):
                rows.append({"eps": e, "Method": m.upper(), "panel": metric,
                             "mean": g[key]["mean"], "std": g[key]["std"]})
    df = pd.DataFrame(rows)
    df["lo"] = df["mean"] - df["std"]; df["hi"] = df["mean"] + df["std"]
    p1 = (ggplot(df, aes("eps", "mean", linetype="Method", shape="Method"))
          + geom_line(size=0.7)
          + geom_errorbar(aes(ymin="lo", ymax="hi"), width=0.006, size=0.4)
          + geom_point(size=2.6, fill="white")
          + facet_wrap("panel", scales="free_y")
          + scale_linetype_manual(values=["solid", "dashed"])
          + scale_shape_manual(values=["o", "s"])
          + theme_bw()
          + theme(figure_size=(6.4, 2.8), legend_position="top",
                  strip_text=element_text(weight="bold"))
          + labs(x="Label-smoothing $\\varepsilon$", y=""))
    p1.save(os.path.join(FIG, "fig_trend.png"), dpi=200, verbose=False)
    print(f"wrote {os.path.join(FIG,'fig_trend.png')}")

    # ---- Fig 2: per-set-size stratum coverage, eps_min vs eps_max (APS) ----
    rows = []
    emin, emax = eps_levels[0], eps_levels[-1]
    for m in ("aps",):
        for e in (emin, emax):
            for sz, d in out["strata"][m][e].items():
                if d["count"] >= MIN_COUNT and sz <= 6:
                    rows.append({"size": int(sz), "cov": d["cov"],
                                 "eps": f"$\\varepsilon$={e:g}", "method": m.upper()})
    df2 = pd.DataFrame(rows)
    p2 = (ggplot(df2, aes("factor(size)", "cov", fill="eps"))
          + geom_col(position=position_dodge(width=0.8), width=0.7, color="black", size=0.3)
          + scale_fill_manual(values=["#FFFFFF", "#7F7F7F"])
          + theme_bw()
          + theme(figure_size=(4.6, 2.8), legend_position="top")
          + labs(x="Prediction-set size (stratum)", y="Coverage within stratum",
                 fill=""))
    # target line at 1-alpha
    from plotnine import geom_hline
    p2 = p2 + geom_hline(yintercept=1 - out["alpha"], linetype="dotted", size=0.5)
    p2.save(os.path.join(FIG, "fig_strata.png"), dpi=200, verbose=False)
    print(f"wrote {os.path.join(FIG,'fig_strata.png')}")


if __name__ == "__main__":
    main()
