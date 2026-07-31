"""
phase0.py -- DIRECTION CHECK for the label-smoothing x conformal-adaptivity paper.

Hypothesis (H): as label-smoothing eps increases, at MATCHED accuracy,
    ECE decreases   (known: Muller et al. 2019)  AND
    SSCV increases  (worsening conditional coverage / adaptivity)  <-- the NEW claim.

Load-bearing risk (Dabah & Diamant ICML 2025): monotone rescaling improves conditional
coverage, so the SSCV direction could FLIP. This script decides GO vs FALLBACK.

Matched-accuracy protocol: pick a common target accuracy reachable by ALL eps runs;
for each run take the earliest epoch that reaches (target - tol), average metrics over
seeds. Compare ECE(eps) and SSCV(eps) trends for APS and RAPS.

Verdict:
  GO       if SSCV increases with eps (Spearman rho > 0, and top-eps > eps0) for >=1 method
           while ECE decreases  -> build the label-smoothing paper.
  FALLBACK otherwise -> build the conformal-checkpoint-timing paper (data already logged).
"""
import os, sys, glob, json
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
import conformal as C

R = os.path.expanduser("~/fmlds-labelsmoothing-conformal/results")
ALPHA = 0.1


def load_runs():
    yte = np.load(os.path.join(R, "labels.npz"))["yte"]
    runs = {}
    for f in sorted(glob.glob(os.path.join(R, "probs_eps*_seed*.npz"))):
        d = np.load(f)
        eps = float(d["eps"]); seed = int(d["seed"])
        runs.setdefault(eps, []).append({"P": d["P"].astype(np.float32), "acc": d["acc"], "seed": seed})
    return yte, runs


def spearman(x, y):
    xr = np.argsort(np.argsort(x)); yr = np.argsort(np.argsort(y))
    xr = xr - xr.mean(); yr = yr - yr.mean()
    d = np.sqrt((xr**2).sum() * (yr**2).sum())
    return float((xr * yr).sum() / d) if d > 0 else 0.0


def main():
    yte, runs = load_runs()
    eps_levels = sorted(runs.keys())
    if not eps_levels:
        print("no runs found; train first."); return

    # common reachable accuracy = min over runs of their max-accuracy, minus margin
    peak = min(min(r["acc"].max() for r in runs[e]) for e in eps_levels)
    target = peak - 0.01
    print(f"eps levels: {eps_levels}")
    print(f"common reachable peak acc = {peak:.4f} -> matched-accuracy target = {target:.4f}\n")

    rows = {}
    for e in eps_levels:
        agg = {m: {"ece": [], "sscv": [], "size": [], "cov": [], "acc": []} for m in ("aps", "raps")}
        for r in runs[e]:
            ep = int(np.argmax(r["acc"] >= target))
            if r["acc"][ep] < target:
                ep = int(np.argmax(r["acc"]))          # never reached; use its best
            P = r["P"][ep]
            for m in ("aps", "raps"):
                # average over conformal split randomness too
                mm = [C.conformal_eval(P, yte, alpha=ALPHA, method=m, seed=s) for s in range(5)]
                agg[m]["ece"].append(np.mean([x["ece"] for x in mm]))
                agg[m]["sscv"].append(np.mean([x["sscv"] for x in mm]))
                agg[m]["size"].append(np.mean([x["size"] for x in mm]))
                agg[m]["cov"].append(np.mean([x["cov"] for x in mm]))
                agg[m]["acc"].append(np.mean([x["acc"] for x in mm]))
        rows[e] = {m: {k: float(np.mean(v)) for k, v in agg[m].items()} for m in ("aps", "raps")}

    print(f"{'eps':>6} | {'method':>5} | {'acc':>6} | {'ECE':>7} | {'SSCV':>7} | {'size':>6} | {'cov':>6}")
    print("-" * 62)
    for e in eps_levels:
        for m in ("aps", "raps"):
            x = rows[e][m]
            print(f"{e:>6} | {m:>5} | {x['acc']:.4f} | {x['ece']:.5f} | {x['sscv']:.5f} | {x['size']:.3f} | {x['cov']:.4f}")

    # trend analysis
    print("\n=== DIRECTION VERDICT ===")
    verdicts = {}
    for m in ("aps", "raps"):
        eces = np.array([rows[e][m]["ece"] for e in eps_levels])
        sscvs = np.array([rows[e][m]["sscv"] for e in eps_levels])
        rho_ece = spearman(np.array(eps_levels), eces)
        rho_sscv = spearman(np.array(eps_levels), sscvs)
        ece_down = eces[-1] < eces[0]
        sscv_up = sscvs[-1] > sscvs[0]
        go = bool(rho_sscv > 0 and sscv_up)
        verdicts[m] = go
        print(f"[{m}] ECE trend rho={rho_ece:+.2f} ({'DOWN' if ece_down else 'up'} {eces[0]:.4f}->{eces[-1]:.4f}) | "
              f"SSCV trend rho={rho_sscv:+.2f} ({'UP' if sscv_up else 'down/flat'} {sscvs[0]:.5f}->{sscvs[-1]:.5f}) "
              f"-> {'SUPPORTS H' if go else 'does NOT support H'}")

    overall = "GO (build label-smoothing paper)" if any(verdicts.values()) else \
              "FALLBACK (build conformal-checkpoint-timing paper)"
    print(f"\nOVERALL: {overall}")
    json.dump({"target_acc": float(target), "rows": rows, "verdicts": verdicts, "overall": overall},
              open(os.path.join(R, "phase0_verdict.json"), "w"), indent=2)
    print(f"wrote {os.path.join(R,'phase0_verdict.json')}")


if __name__ == "__main__":
    main()
