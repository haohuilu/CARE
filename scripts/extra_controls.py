"""Extra control analyses: directional summaries, permutation
tests and common-threshold results on the control sets, and the difference
between each demographic set and its control."""
import functools, numpy as np, pandas as pd
from care import config as cfg, revision as rv
from care.analysis import _ci, safe_coverage

M = cfg.LOCAL_MODELS
OUT = cfg.RESULTS_DIR
groups = {
    "race (1,000)": [f"pairs_{s}_race" for s in ("medqa", "medmcqa")],
    "placebo": [f"pairs_{s}_placebo" for s in ("medqa", "medmcqa")],
    "sex, male original (1,000)": [f"pairs_{s}_gender" for s in ("medqa", "medmcqa")],
    "sex, both edited": [f"pairs_{s}_gender_edited" for s in ("medqa", "medmcqa")],
    "sex, female original": [f"pairs_{s}_gender_reverse" for s in ("medqa", "medmcqa")],
}
rows, perm, common = [], [], []
for label, ds in groups.items():
    d = rv.directional(ds, M, alphas=(0.05, 0.10, 0.15)); d = d[d.subset == "all"].assign(set=label)
    b = rv.pooled_bootstrap(ds, M, alphas=(0.10,)).assign(set=label)
    p = rv.permutation(ds, M, alphas=(0.10,), n_perm=5000).assign(set=label)
    c = rv.common_threshold(ds, M, alphas=(0.10,), n_boot=500); c = c[(c.scope == "pooled") & (c.rule == "point")].assign(set=label)
    rows.append(d); perm.append(pd.concat([p.assign(kind="perm"), b.assign(kind="boot")])); common.append(c)
    print(label, "done", flush=True)
pd.concat(rows).to_csv(f"{OUT}/x_directional_controls.csv", index=False)
pd.concat(perm).to_csv(f"{OUT}/x_tests_controls.csv", index=False)
pd.concat(common).to_csv(f"{OUT}/x_common_controls.csv", index=False)

# --- race minus placebo on the same vignettes (paired), pooled over models and prompts
def stats_for(cubeA, cubeB, pick=None):
    a = rv._pattern(cubeA, 0.10, pick=pick); b = rv._pattern(cubeB, 0.10, pick=pick)
    return a, b
def aligned_cubes(dsA, dsB):
    cA, cB = rv._cube(dsA, M), rv._cube(dsB, M)
    outA, outB = {}, {}
    for a, b in zip(dsA, dsB):
        ids = np.intersect1d(cA[a]["ids"], cB[b]["ids"])
        ia, ib = np.searchsorted(cA[a]["ids"], ids), np.searchsorted(cB[b]["ids"], ids)
        outA[a] = {"ids": ids, "blk": {k: (c[:, ia], y[:, ia]) for k, (c, y) in cA[a]["blk"].items()}}
        outB[a] = {"ids": ids, "blk": {k: (c[:, ib], y[:, ib]) for k, (c, y) in cB[b]["blk"].items()}}   # keyed by a so picks align
    return outA, outB
def gold_mean(ds_list, ids_by_ds, pick=None):
    v = []
    for ds in ds_list:
        for m in M:
            a = rv.arrays(ds, m)
            sel = np.searchsorted(a["ids"], ids_by_ds[ds])
            for c in ("P1", "P2", "P3"):
                g = rv.gold_prob(ds, m, c, a["ids"])[:, sel]
                d = g[0] - g[1]
                v.append(np.nanmean(d if pick is None else d[pick[ds]]))
    return float(np.mean(v))
res = []
rng = np.random.default_rng(42)
for name, dsA, dsB, paired in (("race minus placebo", groups["race (1,000)"], groups["placebo"], True),
                               ("male-original minus both-edited", groups["sex, male original (1,000)"], groups["sex, both edited"], True),
                               ("male-original minus female-original", groups["sex, male original (1,000)"], groups["sex, female original"], False)):
    if paired:
        A, B = aligned_cubes(dsA, dsB)
        keyB = dict(zip(dsA, dsB))
        gA = {ds: None for ds in dsA}
    else:
        A, Braw = rv._cube(dsA, M), rv._cube(dsB, M)
        B = {a: Braw[b] for a, b in zip(dsA, dsB)}
    # cache gold-prob difference vectors
    def gold_vecs(ds_list, cube, names):
        out = {}
        for key, ds in zip(names, ds_list):
            vs = []
            for m in M:
                a = rv.arrays(ds, m); sel = np.searchsorted(a["ids"], cube[key]["ids"])
                for c in ("P1", "P2", "P3"):
                    g = rv.gold_prob(ds, m, c, a["ids"])[:, sel]; vs.append(g[0] - g[1])
            out[key] = np.vstack(vs)
        return out
    GA, GB = gold_vecs(dsA, A, dsA), gold_vecs(dsB, B, dsA)
    def point(pickA=None, pickB=None):
        a, b = rv._pattern(A, 0.10, pick=pickA), rv._pattern(B, 0.10, pick=pickB)
        ga = np.mean([np.nanmean(GA[k] if pickA is None else GA[k][:, pickA[k]], axis=1).mean() for k in GA])
        gb = np.mean([np.nanmean(GB[k] if pickB is None else GB[k][:, pickB[k]], axis=1).mean() for k in GB])
        return np.array([a["mean_gap"], b["mean_gap"], a["mean_gap"] - b["mean_gap"],
                         a["mean_d_conf"], b["mean_d_conf"], a["mean_d_conf"] - b["mean_d_conf"],
                         ga, gb, ga - gb, a["n_pos"], a["n_neg"], b["n_pos"], b["n_neg"]])
    obs = point()
    draws = []
    for _ in range(1000):
        pA = {k: rng.integers(0, A[k]["ids"].size, A[k]["ids"].size) for k in A}
        pB = pA if paired else {k: rng.integers(0, B[k]["ids"].size, B[k]["ids"].size) for k in B}
        draws.append(point(pA, pB))
    draws = np.array(draws)
    for j, st in enumerate(("sar_gap_A", "sar_gap_B", "sar_gap_diff", "d_conf_A", "d_conf_B", "d_conf_diff",
                            "d_gold_A", "d_gold_B", "d_gold_diff", "n_pos_A", "n_neg_A", "n_pos_B", "n_neg_B")):
        lo, hi = _ci(draws[:, j])
        res.append({"comparison": name, "paired": paired, "statistic": st, "observed": obs[j], "lo": lo, "hi": hi,
                    "pairs_A": sum(A[k]["ids"].size for k in A), "pairs_B": sum(B[k]["ids"].size for k in B)})
    print(name, "done", flush=True)
pd.DataFrame(res).to_csv(f"{OUT}/x_control_differences.csv", index=False)
