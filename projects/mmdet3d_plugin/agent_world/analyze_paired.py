"""Scene-level PAIRED bootstrap for the tok_pos A/B.

Judgment is on paired differences, not on overlap of marginal CIs:
  within-arm : d_warp = IoU_correct - IoU_analytic-warp
               d_shuf = IoU_correct - IoU_neighbour-shuffled
               d_rm   = IoU_correct - IoU_neighbour-removed
  across-arm : d_acc       = IoU_correct(ON)  - IoU_correct(OFF)
               d_grounding = (correct-shuf)|ON - (correct-shuf)|OFF   <- interaction effect
Bootstrap resamples SCENES (not samples) to respect within-scene correlation.
"""
import argparse, glob, numpy as np, os

RAW = ["flow_mag","flow_diff_shuf","flow_diff_rm","soft_diff_shuf"]

def load(pat):
    out = {}
    for f in sorted(glob.glob(pat)):
        z = np.load(f); key = (int(z["seed"][0]), int(z["tokpos"][0]))
        d = {k: z[k] for k in ["scene","actor","hor","warp","correct","shuf","rm","ego","nbr"]}
        for k in RAW:                      # older runs lack the raw-output instrumentation
            d[k] = z[k] if k in z.files else np.full(len(d["correct"]), np.nan)
        out[key] = d
    return out

def boot_scene(vals, scenes, n=2000, seed=0):
    """mean + 95% CI of per-sample `vals`, resampling scenes with replacement."""
    v = np.asarray(vals); s = np.asarray(scenes)
    if len(v) == 0: return (np.nan,)*3
    uniq = np.unique(s); idx_by = {u: np.where(s == u)[0] for u in uniq}
    rng = np.random.RandomState(seed); means = []
    for _ in range(n):
        pick = rng.choice(uniq, len(uniq), replace=True)
        sel = np.concatenate([idx_by[u] for u in pick])
        means.append(v[sel].mean())
    return float(v.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))

def fmt(m, lo, hi):
    star = "*" if (lo > 0) else ("-" if hi < 0 else " ")
    return f"{m:+.4f} [{lo:+.4f},{hi:+.4f}]{star}"

ap = argparse.ArgumentParser()
ap.add_argument("--glob", default="work_dirs/agentwm_ab/*.npz")
a = ap.parse_args()
D = load(a.glob)
seeds = sorted({k[0] for k in D})
print(f"loaded arms: {sorted(D.keys())} (seed, tokpos)")

def slice_mask(d, which):
    if which == "ALL": return np.ones(len(d["correct"]), bool)
    return (d["ego"] < 1.0) & (d["nbr"] > 3.0)

for which in ["ALL", "FOCAL-STATIONARY(<1m) + NEIGHBOURS-MOVING(>3m)"]:
    print("\n" + "="*104); print(f"[{which}]"); print("="*104)
    print(f"{'arm':<16}{'analytic-warp':>14}{'correct':>10}{'nbr-shuf':>10}{'nbr-rm':>9}"
          f"{'  correct-warp (95% CI)':>26}{'  correct-shuf (95% CI)':>26}")
    pooled = {}
    for tp, name in [(0, "OFF-matched"), (1, "ON")]:
        cs, dw, ds, dr, sc = [], [], [], [], []
        marg = {k: [] for k in ["warp","correct","shuf","rm"]}
        for s in seeds:
            if (s, tp) not in D: continue
            d = D[(s, tp)]; m = slice_mask(d, which)
            for k in marg: marg[k].append(d[k][m])
            cs.append(d["correct"][m]); dw.append((d["correct"]-d["warp"])[m])
            ds.append((d["correct"]-d["shuf"])[m]); dr.append((d["correct"]-d["rm"])[m])
            sc.append(d["scene"][m] + 10000*s)          # scene ids unique per seed
        if not cs: continue
        cat = lambda L: np.concatenate(L)
        pooled[tp] = dict(correct=cat(cs), dshuf=cat(ds), scene=cat(sc))
        mw = np.mean(cat(marg["warp"])); mc = np.mean(cat(marg["correct"]))
        ms = np.mean(cat(marg["shuf"])); mr = np.mean(cat(marg["rm"]))
        print(f"{name:<16}{mw:>14.4f}{mc:>10.4f}{ms:>10.4f}{mr:>9.4f}"
              f"{'  '+fmt(*boot_scene(cat(dw), cat(sc))):>26}"
              f"{'  '+fmt(*boot_scene(cat(ds), cat(sc))):>26}")
    if 0 in pooled and 1 in pooled:
        on, off = pooled[1], pooled[0]
        n = min(len(on["correct"]), len(off["correct"]))
        assert np.array_equal(on["scene"][:n], off["scene"][:n]), "arm records are not aligned"
        d_acc = on["correct"][:n] - off["correct"][:n]
        d_gr = on["dshuf"][:n] - off["dshuf"][:n]
        print(f"\n  ON vs OFF paired deltas (same samples):")
        print(f"    d_accuracy  = correct(ON) - correct(OFF)                 : {fmt(*boot_scene(d_acc, on['scene'][:n]))}")
        print(f"    d_grounding = (correct-shuf)|ON - (correct-shuf)|OFF     : {fmt(*boot_scene(d_gr, on['scene'][:n]))}")
# --- raw-output diagnostics: distinguish "pathway ignored" from "responds but useless" ---
print("\n" + "="*104)
print("RAW-OUTPUT DIAGNOSTICS (thresholded IoU can hide a live pathway)")
print("="*104)
print(f"{'arm':<16}{'|F_correct|':>14}{'|F_c-F_shuf|':>15}{'|F_c-F_rm|':>13}{'|soft_c-soft_shuf|':>21}")
for tp, name in [(0,"OFF-matched"),(1,"ON")]:
    ks = [k for k in D if k[1]==tp]
    if not ks: continue
    cat = lambda key: np.concatenate([D[k][key] for k in ks])
    fm, fd, fz, sd = cat("flow_mag"), cat("flow_diff_shuf"), cat("flow_diff_rm"), cat("soft_diff_shuf")
    f = lambda v: "n/a" if np.all(np.isnan(v)) else f"{np.nanmean(v):.6f}"
    print(f"{name:<16}{f(fm):>14}{f(fd):>15}{f(fz):>13}{f(sd):>21}")
print("  |F_correct|~0            -> model collapsed to the analytic warp (no residual at all)")
print("  |F_c-F_shuf|~0           -> trajectory pathway genuinely IGNORED")
print("  |F_c-F_shuf|>0, dIoU~0   -> pathway RESPONDS but the response never helps accuracy")
print("\n* = 95% CI strictly > 0   (- = strictly < 0)")
print("PASS requires all of: correct-warp>0, correct-shuf>0 (ON), d_accuracy>0, d_grounding>0")
