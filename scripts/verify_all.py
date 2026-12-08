#!/usr/bin/env python3
"""Recompute the numbers quoted in the ICASSP 2027 author response from data/.

Usage: python3 scripts/verify_all.py

Each check prints the value computed here and the value quoted in the response.
"""
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"

SCENE = "building_dense_0002__u2"
MAP = "building_dense_0002"

results = []


def check(name, value, expected, tol=0.06, unit=""):
    ok = abs(value - expected) <= tol
    results.append((ok, name, value, expected, unit))
    print(f"{'ok  ' if ok else 'FAIL'} {name:<56s} {value:9.3f}{unit:<3s} quoted {expected}")


# wind-estimate perturbations
def wind_error():
    rows = []
    for f in sorted((DATA / "rebuttal_2027_wind_perturbation").glob("v_*_runs.csv")):
        tag = f.stem.replace("v_", "").replace("_runs", "")
        d = pd.read_csv(f)
        d = d[d.success.astype(bool)]
        p = d.pivot_table(index=["map", "scenario", "run"], columns="planner", values="energy")
        if "cnn_rrt_star" not in p or "rrtformer_3d" not in p:
            continue
        ok = p.rrtformer_3d.notna() & p.cnn_rrt_star.notna()
        red = 100 * (p.loc[ok, "rrtformer_3d"].mean() - p.loc[ok, "cnn_rrt_star"].mean()) / p.loc[ok, "rrtformer_3d"].mean()
        sr = 100 * d[d.planner == "cnn_rrt_star"].success.mean() if "success" in d else 100.0
        rows.append((tag, len(p), red, sr))
    t = pd.DataFrame(rows, columns=["case", "paired_n", "reduction", "wing_success"])
    return t


# cohort solved by all five planners at each budget
def cohort_411():
    dfs = {}
    for b in (300, 600, 1000):
        d = pd.read_csv(DATA / f"fixed_budget__b{b}_runs.csv")
        d = d[d.success.astype(bool)].copy()
        d["k"] = d.scenario.astype(str) + "|" + d.run.astype(str)
        dfs[b] = d
    planners = ["cnn_rrt_star", "wind_cone_rrt_star", "vfrrt", "rrt_sharp", "informed_rrt_star"]
    keys = None
    for b, d in dfs.items():
        p = d.pivot_table(index="k", columns="planner", values="energy")[planners].dropna()
        keys = set(p.index) if keys is None else keys & set(p.index)
    out = {}
    for b, d in dfs.items():
        p = d[d.k.isin(keys)].pivot_table(index="k", columns="planner", values="energy")
        m = p.mean()
        out[b] = {c: 100 * (m[c] - m["cnn_rrt_star"]) / m[c] for c in planners if c != "cnn_rrt_star"}
    return len(keys), out


# full power model constants
P0, Pi, U_TIP, V0, D0, S_SOL, A_DISC, RHO = 6.0, 8.0, 60.0, 4.03, 0.012, 0.05, 0.25, 1.225
KAPPA = 0.01225  # Eq. (1) of the paper
G = 9.80665
ETA = 0.8


def load_scene(scene):
    """One CFD case: wind field, occupancy, endpoints and teacher paths."""
    return np.load(DATA / f"{scene}.npz", allow_pickle=True)["scenarios"]


def mean_wind_along_edge(wind, free, a, b, step=1.0):
    """Mean wind on an edge, sampling every `step` metres and skipping blocked cells.

    Mirrors the planner's average_wind_along_segment: samples are taken at
    arange(steps+1)/steps, truncated to voxel indices, and cells that are
    obstacles contribute a zero vector to the mean rather than being dropped.
    """
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    L = float(np.linalg.norm(b - a))
    n = max(2, int(math.ceil(L / max(step, 1e-6))))
    fractions = np.arange(n + 1, dtype=float) / n
    samples = a[None, :] + (b - a)[None, :] * fractions[:, None]
    idx = samples.astype(np.intp)
    shape = np.asarray(wind.shape[:3])
    inside = np.all((idx >= 0) & (idx < shape), axis=1)
    acc = np.zeros((len(samples), 3))
    if np.any(inside):
        good = idx[inside]
        usable = free[tuple(good.T)]
        rows = np.flatnonzero(inside)[usable]
        acc[rows] = wind[tuple(good[usable].T)]
    return acc.mean(axis=0)


def energy_evaluators():
    """Archive paths scored twice: Eq. (1) from the paper, and a full power model."""
    arr = load_scene(SCENE)
    d = pd.read_csv(DATA / "representative_paths__path_archive_runs.csv")
    sub = d[(d["map"] == MAP) & (d["wind"] == SCENE) & d.success.astype(bool)]
    rows = []
    for _, r in sub.iterrows():
        path = [tuple(float(v) for v in x) for x in json.loads(r.path_json)]
        st = np.array([float(v) for v in str(r.start).strip("()").split(",")])
        idx = int(np.argmin([np.linalg.norm(np.asarray(s["start"], float) - st) for s in arr]))
        wind = np.asarray(arr[idx]["wind_map"], float)
        free = ~np.asarray(arr[idx]["obstacle_map"], bool)
        eq1 = 0.0
        full = 0.0
        for a, b in zip(path[:-1], path[1:]):
            a = np.asarray(a, float)
            b = np.asarray(b, float)
            dd = b - a
            L = float(np.linalg.norm(dd))
            if L < 1e-9:
                continue
            u = dd / L
            w = mean_wind_along_edge(wind, free, a, b)
            along = float(np.dot(w, u))
            cross = float(np.linalg.norm(w - along * u))
            vg = max(2.5, 10.0 + along)
            Va = math.sqrt(100.0 + cross ** 2)
            eq1 += KAPPA * Va ** 3 * L / vg + G / ETA * max(0.0, float(dd[2]))
            P = (
                P0 * (1 + 3 * Va ** 2 / U_TIP ** 2)
                + Pi * math.sqrt(max(0.0, math.sqrt(1 + Va ** 4 / (4 * V0 ** 4)) - Va ** 2 / (2 * V0 ** 2)))
                + 0.5 * D0 * RHO * S_SOL * A_DISC * Va ** 3
            )
            full += P * L / vg + G / ETA * max(0.0, float(dd[2]))
        rows.append(
            dict(
                planner=r.planner,
                scenario=str(r.scenario),
                seed=r.run,
                eq1_recomputed=eq1,
                eq1_logged=float(r.energy),
                full_power=full,
                climb=float(r.cumulative_climb),
            )
        )
    return pd.DataFrame(rows)


def main():
    print("-" * 80)
    print("wind-estimate perturbations, seven conditions")
    print("-" * 80)
    w = wind_error()
    print(w.round(2).to_string(index=False))
    check("wind error, reduction range low", w.reduction.min(), 35.0, 0.1, "%")
    check("wind error, reduction range high", w.reduction.max(), 39.9, 0.1, "%")
    matched = float(w[w.case == "matched"].reduction.iloc[0])
    check("wind error, matched reduction", matched, 37.7, 0.1, "%")
    check("wind error, WING-RRT* success rate", w.wing_success.min(), 100.0, 0.01, "%")

    print()
    print("-" * 80)
    print("common cohort solved by all five planners at all three budgets")
    print("-" * 80)
    n, per_budget = cohort_411()
    check("cohort size", n, 411, 0)
    for b, vals in per_budget.items():
        for c, v in vals.items():
            print(f"      budget {b:5d}  {c:24s} {v:6.2f}%")
    lo = min(min(v.values()) for v in per_budget.values())
    hi = max(max(v.values()) for v in per_budget.values())
    check("cohort reduction low", lo, 29.3, 0.1, "%")
    check("cohort reduction high", hi, 52.0, 0.1, "%")

    print("-" * 80)
    print("energy evaluators: Eq.(1) against full induced+profile+parasite power")
    print("-" * 80)
    e = energy_evaluators()
    if e is not None:
        (ROOT / "results").mkdir(exist_ok=True)
        e.to_csv(ROOT / "results" / "energy_evaluators.csv", index=False)
        g = e.groupby("planner")[["eq1_recomputed", "eq1_logged", "full_power", "climb"]].mean()
        print(g.round(1).to_string())
        check("Eq.(1) reproduces the logged energy", g["eq1_recomputed"].sum(), g["eq1_logged"].sum(), 5.0, " J")
        for col, lo_x, hi_x, vf in [
            ("eq1_recomputed", 60.4, 69.3, 38.0),
            ("full_power", 65.4, 73.7, 43.6),
        ]:
            base = g.loc["cnn_rrt_star", col]
            for target, expected in zip(
                ["energy_frontier_rrt_star", "energy_rrt_star", "wind_cone_rrt_star"], [lo_x, hi_x, vf]
            ):
                if target in g.index and g.loc[target, col] != 0:
                    check(f"{col} vs {target}", 100 * (g.loc[target, col] - base) / g.loc[target, col], expected, 0.1, "%")
        check("climb on WING-RRT* routes (m)", g.loc["cnn_rrt_star", "climb"], 0.4, 0.05, "")

    print("-" * 80)
    print("airspeed envelope and headwind exposure")
    print("-" * 80)
    d = pd.read_csv(DATA / "stage2_combined_main_runs.csv")
    d = d[d.success.astype(bool)].copy()
    d["mh"] = d.headwind_exposure / d.flight_time
    d["mc"] = d.crosswind_exposure / d.flight_time
    d["Va"] = np.sqrt(100 + d.mc ** 2)
    over = d[d.Va > 15]
    check("runs above 15 m/s mean airspeed", len(over), 8, 0)
    check("WING maximum mean airspeed", d[d.planner == "cnn_rrt_star"].Va.max(), 13.63, 0.01, " m/s")
    check("runs above 15 that are ours", int((over.planner == "cnn_rrt_star").sum()), 0, 0)
    tight = d[(d.Va <= 12) & (d.planner == "cnn_rrt_star")]
    check("runs surviving a 12 m/s cap", len(tight), 791, 0)
    check("scenarios surviving the cap", tight["scenario"].nunique(), 265, 0)
    p = d[d.Va <= 12].pivot_table(index=["scenario", "run"], columns="planner", values="energy")
    base = p["cnn_rrt_star"]
    for target, expected in [("rrtformer_3d", 36.9), ("nrrt_star_3d", 34.7)]:
        ok = p[target].notna() & base.notna()
        check(f"12 m/s cap, reduction vs {target}", 100 * (p.loc[ok, target].mean() - base[ok].mean()) / p.loc[ok, target].mean(), expected, 0.1, "%")

    print("-" * 80)
    print("ablation: ranking against projection")
    print("-" * 80)
    # Table 2 of the paper comes from the complete-components ablation batch.
    a = pd.read_csv(DATA / "complete_components_first_b600cap_paired.csv")
    rr = a[a.planner == "cnn_rrt_star_random_rank"].iloc[0]
    check("random ranking energy cost", 100 * float(rr.energy_paired_relative_change), 29.9, 0.1, "%")
    check("random ranking CI low", 100 * float(rr.energy_relative_change_ci95_low), 27.1, 0.1, "%")
    check("random ranking CI high", 100 * float(rr.energy_relative_change_ci95_high), 32.9, 0.1, "%")
    # Removing the projection-aware prefilter: absolute paired difference, and the
    # search-time saving it buys. The response quotes joules, not a percentage.
    b = pd.read_csv(DATA / "supplementary_first_b600cap_paired.csv")
    npf = b[b.planner == "cnn_rrt_star_no_projection_prefilter"].iloc[0]
    check("removing projection, energy", float(npf.energy_paired_difference), 1.7, 0.05, " J")
    check("removing projection, search time", -100 * float(npf.search_time_paired_relative_change), 12.8, 0.1, "%")

    print("-" * 80)
    print("baseline gating: is the ellipsoidal set active before a solution?")
    print("-" * 80)
    d2 = pd.read_csv(DATA / "fixed_budget__b1000_runs.csv")
    da = pd.read_csv(DATA / "stage2_combined_main_runs.csv")
    ea = d2[d2.planner == "energy_astar"][["scenario", "length"]].rename(columns={"length": "L_ea"})
    dastar = da[da.planner == "distance_astar"][["scenario", "length"]].rename(columns={"length": "L_da"})
    m = ea.merge(dastar, on="scenario")
    ratio = m.L_ea / m.L_da
    check("scenarios where Energy-A* route is longer", 100 * (ratio > 1).mean(), 82.6, 0.6, "%")

    print("-" * 80)
    print("success at each iteration budget")
    print("-" * 80)
    for b in (300, 600, 1000):
        d3 = pd.read_csv(DATA / f"fixed_budget__b{b}_runs.csv")
        sr = (d3.groupby("planner").success.mean() * 100).round(1)
        print(f"      budget {b:5d}  " + "  ".join(f"{k}={v}" for k, v in sr.items()))
    d3 = pd.read_csv(DATA / "fixed_budget__b300_runs.csv")
    sr = d3.groupby("planner").success.mean() * 100
    check("WING-RRT* success at 300 iterations", sr["cnn_rrt_star"], 96.4, 0.1, "%")
    check("Informed RRT* success at 300", sr["informed_rrt_star"], 62.6, 0.1, "%")

    print("-" * 80)
    failed = [r for r in results if not r[0]]
    print(f"{len(results) - len(failed)}/{len(results)} checks passed")
    if failed:
        for _, name, value, expected, unit in failed:
            print(f"  FAIL {name}: got {value:.3f}{unit}, response says {expected}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
