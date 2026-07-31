"""
analyze_ext.py -- extended analysis for the FMLDS 2026 label-smoothing x conformal paper.

Adds, on top of analyze.py, four things that need NO retraining (all derived from the
logged per-epoch test softmax probabilities):

  1. TEMPERATURE-SCALING CONTROL.  The central alternative explanation for the set-size
     inflation is that label smoothing merely lowers confidence, i.e. acts like a single
     global temperature.  If so, fitting one temperature per model should erase the
     effect.  We fit T by NLL on a held-out slice and redo the whole conformal pipeline.
     Temperature scaling is a monotone map on logits, so top-1 accuracy is UNCHANGED and
     the matched-accuracy control survives into this arm for free.

  2. NON-ADAPTIVE BASELINE (THR / LAC).  score = 1 - p_y.  THR is size-optimal and
     depends only on the true label's probability, not on the spacing of the tail.  If
     smoothing taxes APS/RAPS but not THR, the tax is specific to ADAPTIVE scores, which
     is a far sharper mechanistic claim than "sets get bigger".

  3. MECHANISM MEASUREMENT.  Muller et al. (2019) argue smoothing collapses non-target
     logits.  We measure that directly: the entropy of the renormalized non-top-1
     ("tail") distribution, and its exponential, the effective number of competing
     classes.  Then we test whether tail flatness, not confidence, tracks set size.

  4. CLASS-CONDITIONAL COVERAGE (CovGap) and singleton fraction, as conditional-coverage
     and efficiency axes independent of the size-stratified one.

Protocol note: each conformal split uses three disjoint slices of the 10k test set,
  2000 for temperature/kreg fitting, 3000 for conformal calibration, 5000 for evaluation.
The raw and temperature-scaled arms share identical splits, so the ONLY difference
between the two arms is the temperature.

Writes results/metrics_ext.json.
"""
import os, sys, glob, json
import numpy as np
from scipy import stats, optimize

sys.path.insert(0, os.path.dirname(__file__))
import conformal as C

ROOT = os.path.expanduser("~/fmlds-labelsmoothing-conformal")
R = os.path.join(ROOT, "results")
ALPHA = 0.1
N_SPLIT = 10
MIN_COUNT = 20
N_TSFIT, N_CAL = 2000, 3000
EPS_INCLUDE = os.environ.get("EPS_INCLUDE", "")   # e.g. "0.0,0.05,0.1" to restrict
OUT = os.environ.get("OUT", "metrics_ext.json")

PEPS = 1e-7          # float16 subnormal floor is ~6e-8; clamp above it


# ---------------------------------------------------------------- temperature scaling
def to_logits(P):
    """Recover logits up to an additive constant. softmax(log P) == P exactly."""
    return np.log(np.clip(P, PEPS, 1.0))


def fit_temperature(P, y):
    """Fit one scalar T minimizing NLL of softmax(logits / T). Returns T."""
    Z = to_logits(P)
    n = len(y)

    def nll(logT):
        T = np.exp(logT)
        S = Z / T
        S = S - S.max(1, keepdims=True)
        return float(np.mean(np.log(np.exp(S).sum(1)) - S[np.arange(n), y]))

    r = optimize.minimize_scalar(nll, bounds=(np.log(0.05), np.log(20.0)), method="bounded")
    return float(np.exp(r.x))


def apply_T(P, T):
    S = to_logits(P) / T
    S = S - S.max(1, keepdims=True)
    E = np.exp(S)
    return E / E.sum(1, keepdims=True)


# ---------------------------------------------------------------- extra scores/metrics
def thr_true_scores(P, y):
    """THR / LAC nonconformity for the true label: 1 - p_y."""
    return 1.0 - P[np.arange(len(y)), y]


def build_sets_thr(P, qhat):
    sets = (1.0 - P) <= qhat
    top = P.argmax(1)
    sets[np.arange(len(P)), top] = True        # never return the empty set
    return sets


def tune_kreg(P, y, alpha):
    """RAPS paper heuristic: smallest k whose top-k accuracy reaches 1-alpha."""
    order = np.argsort(-P, axis=1)
    rank_true = np.argmax(order == y[:, None], axis=1) + 1        # 1-indexed
    for k in range(1, P.shape[1] + 1):
        if float((rank_true <= k).mean()) >= 1 - alpha:
            return k
    return P.shape[1]


def tail_stats(P):
    """Shape of the softmax BELOW the top-1 class, which is all APS/RAPS spacing depends on."""
    S = np.sort(P, axis=1)[:, ::-1]
    top1, top2 = S[:, 0], S[:, 1]
    tail = S[:, 1:]
    mass = np.clip(tail.sum(1), 1e-12, None)
    q = tail / mass[:, None]                                       # renormalized tail
    H = -(q * np.log(np.clip(q, 1e-12, None))).sum(1)              # tail entropy (nats)
    return {"conf": float(top1.mean()),
            "gap12": float((top1 - top2).mean()),
            "tail_mass": float(mass.mean()),
            "tail_entropy": float(H.mean()),
            "eff_tail": float(np.exp(H).mean())}                   # effective # competitors


def covgap(sets, y, K, target):
    """Macro class-conditional coverage gap: mean_c |cov_c - (1-alpha)|."""
    cov = sets[np.arange(len(y)), y]
    gaps = [abs(float(cov[y == c].mean()) - target) for c in range(K) if (y == c).sum() >= MIN_COUNT]
    return float(np.mean(gaps)) if gaps else float("nan")


# ---------------------------------------------------------------- one conformal split
def eval_split(P_all, y_all, split_seed, alpha=ALPHA, lam=0.01, kreg_fixed=5):
    rng = np.random.RandomState(split_seed)
    n, K = P_all.shape
    perm = rng.permutation(n)
    i_fit, i_cal, i_te = perm[:N_TSFIT], perm[N_TSFIT:N_TSFIT + N_CAL], perm[N_TSFIT + N_CAL:]
    target = 1 - alpha
    out = {}

    T = fit_temperature(P_all[i_fit], y_all[i_fit])
    kreg_t = tune_kreg(P_all[i_fit], y_all[i_fit], alpha)

    for arm in ("raw", "ts"):
        P = P_all if arm == "raw" else apply_T(P_all, T)
        Pc, yc, Pt, yt = P[i_cal], y_all[i_cal], P[i_te], y_all[i_te]
        uc, ut = rng.uniform(size=len(i_cal)), rng.uniform(size=len(i_te))

        specs = {
            "thr":        (thr_true_scores(Pc, yc),                            None),
            "aps":        (C.aps_scores(Pc, yc, uc),                           None),
            "raps":       (C.raps_true_scores(Pc, yc, uc, lam, kreg_fixed),    kreg_fixed),
            "raps_tuned": (C.raps_true_scores(Pc, yc, uc, lam, kreg_t),        kreg_t),
        }
        for name, (sc, kr) in specs.items():
            qh = C.qhat_from_scores(sc, alpha)
            if name == "thr":
                sets = build_sets_thr(Pt, qh)
            elif name == "aps":
                sets = C.build_sets_aps(Pt, qh, ut)
            else:
                sets = C.build_sets_raps(Pt, qh, ut, lam, kr)
            info = C.size_stratified_coverage(sets, yt)
            out[f"{arm}/{name}"] = {
                "cov": info["cov"], "size": info["size"],
                "sscv": C.sscv(info, target, MIN_COUNT),
                "covgap": covgap(sets, yt, K, target),
                "singleton": float((sets.sum(1) == 1).mean()),
            }
        out[f"{arm}/_model"] = dict(tail_stats(Pt), ece=C.ece(Pt, yt),
                                    acc=float((Pt.argmax(1) == yt).mean()))
    out["_T"] = T
    out["_kreg_tuned"] = kreg_t
    return out


# ---------------------------------------------------------------- main
def main():
    yte = np.load(os.path.join(R, "labels.npz"))["yte"]
    runs = {}
    for f in sorted(glob.glob(os.path.join(R, "probs_eps*_seed*.npz"))):
        d = np.load(f)
        runs.setdefault(float(d["eps"]), []).append(
            {"P": d["P"].astype(np.float32), "acc": d["acc"], "seed": int(d["seed"])})
    if EPS_INCLUDE:
        keep = {float(x) for x in EPS_INCLUDE.split(",")}
        runs = {e: v for e, v in runs.items() if e in keep}
    eps_levels = sorted(runs)
    nseeds = {e: len(runs[e]) for e in eps_levels}

    peak = min(min(r["acc"].max() for r in runs[e]) for e in eps_levels)
    target = peak - 0.01
    print(f"eps levels {eps_levels}  seeds/eps {nseeds}  matched-acc target {target:.4f}\n")

    per = {}          # key -> eps -> metric -> [seed-level values]
    Ts = {e: [] for e in eps_levels}
    kregs = {e: [] for e in eps_levels}
    for e in eps_levels:
        for r in runs[e]:
            ep = int(np.argmax(r["acc"] >= target))
            if r["acc"][ep] < target:
                ep = int(np.argmax(r["acc"]))
            res = [eval_split(r["P"][ep], yte, s) for s in range(N_SPLIT)]
            Ts[e].append(float(np.mean([x["_T"] for x in res])))
            kregs[e].append(float(np.mean([x["_kreg_tuned"] for x in res])))
            for key in res[0]:
                if key.startswith("_"):
                    continue
                per.setdefault(key, {}).setdefault(e, {})
                for mk in res[0][key]:
                    per[key][e].setdefault(mk, []).append(
                        float(np.mean([x[key][mk] for x in res])))

    def agg(v):
        a = np.array(v)
        return {"mean": float(a.mean()),
                "std": float(a.std(ddof=1)) if len(a) > 1 else 0.0, "n": len(a)}

    out = {"target_acc": float(target), "alpha": ALPHA, "eps_levels": eps_levels,
           "nseeds": nseeds, "n_split": N_SPLIT,
           "n_tsfit": N_TSFIT, "n_cal": N_CAL,
           "temperature": {str(e): agg(Ts[e]) for e in eps_levels},
           "kreg_tuned": {str(e): agg(kregs[e]) for e in eps_levels},
           "metrics": {}, "trend": {}, "seed_level": {}}

    for key in sorted(per):
        out["metrics"][key] = {str(e): {mk: agg(per[key][e][mk]) for mk in per[key][e]}
                               for e in eps_levels}
        out["seed_level"][key] = {str(e): per[key][e] for e in eps_levels}
        out["trend"][key] = {}
        for mk in per[key][eps_levels[0]]:
            xs, ys = [], []
            for e in eps_levels:
                xs += [e] * len(per[key][e][mk]); ys += per[key][e][mk]
            rho, p = stats.spearmanr(xs, ys)
            lo, hi = per[key][eps_levels[0]][mk], per[key][eps_levels[-1]][mk]
            npair = min(len(lo), len(hi))
            try:
                wp = float(stats.wilcoxon(np.array(lo[:npair]), np.array(hi[:npair])).pvalue)
            except Exception:
                wp = float("nan")
            a, b = np.array(lo), np.array(hi)
            sp = np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2) if len(a) > 1 else np.nan
            out["trend"][key][mk] = {
                "spearman_rho": float(rho), "spearman_p": float(p),
                "wilcoxon_p_lo_vs_hi": wp,
                "delta_hi_minus_lo": float(b.mean() - a.mean()),
                "pct_change": float(100 * (b.mean() - a.mean()) / a.mean()) if a.mean() else np.nan,
                "cohens_d": float((b.mean() - a.mean()) / sp) if sp and np.isfinite(sp) and sp > 0 else np.nan,
            }

    # ---- headline console report -------------------------------------------------
    print(f"{'key':>18} | " + " | ".join(f"{('e=%g'%e):>22}" for e in eps_levels))
    print("-" * (20 + 25 * len(eps_levels)))
    for key in ("raw/thr", "raw/aps", "raw/raps", "raw/raps_tuned",
                "ts/thr", "ts/aps", "ts/raps", "ts/raps_tuned"):
        row = []
        for e in eps_levels:
            g = out["metrics"][key][str(e)]
            row.append(f"sz {g['size']['mean']:.3f} sscv {g['sscv']['mean']:.3f}")
        t = out["trend"][key]["size"]
        print(f"{key:>18} | " + " | ".join(f"{c:>22}" for c in row) +
              f"   size {t['pct_change']:+.1f}% rho={t['spearman_rho']:+.2f} p={t['spearman_p']:.2g}")

    print("\n--- model-level (raw) ---")
    for e in eps_levels:
        g = out["metrics"]["raw/_model"][str(e)]
        print(f"  eps={e:<5g} acc {g['acc']['mean']:.4f}  ECE {g['ece']['mean']:.4f}  "
              f"conf {g['conf']['mean']:.4f}  tailH {g['tail_entropy']['mean']:.4f}  "
              f"effTail {g['eff_tail']['mean']:.3f}  T {out['temperature'][str(e)]['mean']:.3f}")
    print("\n--- model-level (after temperature scaling) ---")
    for e in eps_levels:
        g = out["metrics"]["ts/_model"][str(e)]
        print(f"  eps={e:<5g} acc {g['acc']['mean']:.4f}  ECE {g['ece']['mean']:.4f}  "
              f"conf {g['conf']['mean']:.4f}  tailH {g['tail_entropy']['mean']:.4f}  "
              f"effTail {g['eff_tail']['mean']:.3f}")

    # ---- mechanism -------------------------------------------------------------
    # Within the raw arm, confidence and tail entropy move together (smoothing lowers one
    # and raises the other), so neither can be credited over the other.  Pooling the raw
    # and temperature-scaled arms breaks that collinearity: temperature scaling matches
    # confidence ACROSS smoothing levels while leaving tail entropy ordered.  A partial
    # correlation on the pooled runs therefore asks the question we actually care about:
    # once confidence is held fixed, does tail flatness still predict set size?
    def partial_r(x, y, z):
        """corr(x, y) controlling for z, via residuals of least-squares fits on z."""
        x, y, z = map(np.asarray, (x, y, z))
        Z = np.c_[np.ones_like(z), z]
        rx = x - Z @ np.linalg.lstsq(Z, x, rcond=None)[0]
        ry = y - Z @ np.linalg.lstsq(Z, y, rcond=None)[0]
        r, p = stats.pearsonr(rx, ry)
        return float(r), float(p)

    mech = {}
    for arm in ("raw", "ts", "pooled"):
        arms = ("raw", "ts") if arm == "pooled" else (arm,)
        H, Cf, Sz = [], [], []
        for a in arms:
            for e in eps_levels:
                H += per[f"{a}/_model"][e]["tail_entropy"]
                Cf += per[f"{a}/_model"][e]["conf"]
                Sz += per[f"{a}/aps"][e]["size"]
        rH, pH = stats.pearsonr(H, Sz)
        rC, pC = stats.pearsonr(Cf, Sz)
        d = {"n_runs": len(Sz),
             "tailentropy_vs_size": {"r": float(rH), "p": float(pH)},
             "confidence_vs_size": {"r": float(rC), "p": float(pC)}}
        if arm == "pooled":
            prH, ppH = partial_r(H, Sz, Cf)     # tail entropy, controlling confidence
            prC, ppC = partial_r(Cf, Sz, H)     # confidence, controlling tail entropy
            d["partial_tailentropy_given_conf"] = {"r": prH, "p": ppH}
            d["partial_conf_given_tailentropy"] = {"r": prC, "p": ppC}
        mech[arm] = d
    out["mechanism"] = mech

    print("\n--- mechanism: what predicts APS set size? ---")
    for arm in ("raw", "ts", "pooled"):
        d = mech[arm]
        print(f"  [{arm:>6}] n={d['n_runs']:<3} tailH r={d['tailentropy_vs_size']['r']:+.3f} "
              f"(p={d['tailentropy_vs_size']['p']:.2g})   "
              f"conf r={d['confidence_vs_size']['r']:+.3f} (p={d['confidence_vs_size']['p']:.2g})")
    d = mech["pooled"]
    print(f"  [partial, pooled] tailH | conf : r={d['partial_tailentropy_given_conf']['r']:+.3f} "
          f"p={d['partial_tailentropy_given_conf']['p']:.2g}")
    print(f"  [partial, pooled] conf | tailH : r={d['partial_conf_given_tailentropy']['r']:+.3f} "
          f"p={d['partial_conf_given_tailentropy']['p']:.2g}")

    # ---- how much of the raw inflation does one temperature recover? ------------
    lo, hi = eps_levels[0], eps_levels[-1]
    raw_d = out["trend"]["raw/aps"]["size"]["delta_hi_minus_lo"]
    ts_d = out["trend"]["ts/aps"]["size"]["delta_hi_minus_lo"]
    out["ts_recovery"] = {"raw_delta": raw_d, "ts_delta": ts_d,
                          "frac_removed": float(1 - ts_d / raw_d) if raw_d else np.nan}
    print(f"\n--- temperature recovery (eps {lo} -> {hi}, APS size) ---")
    print(f"  raw delta {raw_d:+.4f}   after TS {ts_d:+.4f}   "
          f"removed {100*(1-ts_d/raw_d):.1f}% of the inflation")

    json.dump(out, open(os.path.join(R, OUT), "w"), indent=2)
    print(f"\nwrote {os.path.join(R, OUT)}")


if __name__ == "__main__":
    main()
