"""
Is "no safe restricted response found" an artifact of too little compute?

The paper reports settings where no p > 0 gives safe exploitation (>= 0.05 extra profit
over the best equilibrium-level strategy, worst case no more than 0.05 below its). Those
settings were searched with a limited budget in two different ways, and this script
spends more of each, separately, so the two can be told apart:

  ITERATIONS   every RNR was solved with 600 CFR+ iterations. Re-solve the SAME p values
               with one long run, evaluating at checkpoints 600, 1200, 2400 (and 4800 with
               --checkpoints). The 600 checkpoint is bit-for-bit the original solve (same
               uniform start, deterministic updates, linear averaging), so it doubles as a
               reproduction check. The p = 0 baseline is re-solved the same way, so every
               verdict is reported against both the original 600-iteration baseline and a
               baseline given the same budget as the RNR.
  SEARCH       only a few p values were tried (often 0.5 and 0.9, sometimes 0.1 and 0.25),
               and the safe region can end below p = 0.5. Solve a fine grid of p (default
               0.05, 0.10, ..., 0.95) at the original 600 iterations.
  BOTH         then extend the most promising p values of the fine grid to the full
               iteration budget.
  RESTARTS     optional (--seeds 1 2): re-solve the most promising p from random starts,
               because the modified game is general-sum and CFR+ need not find a unique
               solution.

Worst cases use the PESSIMISTIC punisher (reeval_pessimistic.respond_pess, eps 0.01), as in
Section 7 of the paper; the exact punisher is stored too.

Settings tested: by default every setting in results/pess (pessimistic) or, where no pess
file exists, results/ and results_het/ (exact punisher) that has NO safe exploitation at
the points already computed. Override with --settings FO_a0.35_s2 OC_a0.35_s2 ...

Everything is resumable and extendable: each solve saves its CFR+ state at every
checkpoint, so raising --checkpoints later continues from where it stopped instead of
starting over. Stop with Ctrl+C, rerun the same command.

    python compute_check.py --list                    # detected settings, planned jobs, cost
    python compute_check.py --workers 8               # run stages A (iterations) + B (search) + C (both)
    python compute_check.py --workers 8 --stages A    # iterations only (~4-5 h on 8 workers)
    python compute_check.py --summary                 # verdict table + plot, any time
    python compute_check.py --workers 8 --checkpoints 600 1200 2400 4800   # extend later

Outputs: results_compute/*.json (one per solve), results_compute/state/ (resume state, can be
deleted once finished), results_compute/summary.json and results_compute/margins.png.

Cost: one CFR+ iteration of the modified game is ~1.5 s on one core (8 counterfactual
passes over the 1.83M-node tree), so 600 iterations ~15 min and 2400 ~1 h per solve.
"""

import argparse
import glob
import json
import os
import pickle
import subprocess
import sys
import time

import numpy as np

PY = sys.executable
OUT = "results_compute"
STATE = os.path.join(OUT, "state")
STRAT = os.path.join(OUT, "strat")
LOGS = os.path.join(OUT, "logs")
TOL_GAIN, TOL_WORST, EPS_PESS = 0.05, 0.05, 0.01
SEC_PER_ITER = 1.5                       # measured, one core; only used for --list estimates


# =====================================================================================
# Settings: which (pair, alpha1, alpha2, seat) had no safe exploitation
# =====================================================================================

def skey(pair, a1, a2, seat):
    tag = f"{a1}" if a2 is None or a2 == a1 else f"{a1}-{a2}"
    return f"{pair}_a{tag}_s{seat}"


def parse_skey(k):
    pair, a, s = k.split("_")
    a = a[1:]
    a1, a2 = (float(x) for x in a.split("-")) if "-" in a else (float(a), float(a))
    return pair, a1, a2, int(s[1:])


def is_safe(g, w, gb, wb):
    return g - gb >= TOL_GAIN and w >= wb - TOL_WORST


def margin(g, w, gb, wb):
    """> 0 iff safe. How far the nearer of the two criteria is from being met."""
    return min(g - gb - TOL_GAIN, w - (wb - TOL_WORST))


def seat_values():
    f = "results/linear_OO_a0.35_s{}.json"
    if all(os.path.exists(f.format(s)) for s in range(3)):
        return {s: json.load(open(f.format(s)))["rows"][0]["vs_biased"] for s in range(3)}
    return None


def detect():
    """{setting key: info} for settings whose existing points show no safe exploitation."""
    found, has_pess = {}, set()
    # 1. pessimistic re-evaluations (main study)
    for f in sorted(glob.glob("results/pess/pess_*.json")):
        r = json.load(open(f))
        has_pess.add(skey(r["pair"], r["alpha"], None, r["seat"]))
        if r["pair"] == "OO":
            continue
        base = [r["cfr5k"]] + ([r["cfr1k"]] if "cfr1k" in r else [])
        if "0.0" in r["rnr"]:
            base.append(r["rnr"]["0.0"])
        gb, wb = max(b["gain"] for b in base), max(b["worst"] for b in base)
        pts = {float(p): (v["gain"], v["worst"]) for p, v in r["rnr"].items() if float(p) > 0}
        if pts and not any(is_safe(g, w, gb, wb) for g, w in pts.values()):
            found[skey(r["pair"], r["alpha"], None, r["seat"])] = dict(
                source="pessimistic", tested=sorted(pts), gb=gb, wb=wb,
                best_margin=max(margin(g, w, gb, wb) for g, w in pts.values()))
    # 2. exact-punisher results without a pess file (e.g. alpha 0.2), and results_het
    EQ = seat_values()
    if EQ is None:
        return found
    for folder in ("results", "results_het"):
        lins = glob.glob(f"{folder}/linear_*.json")
        for lf in sorted(lins):
            L = json.load(open(lf))
            pair, s = L["pair"], L["seat"]
            a1, a2 = L["alpha"], L.get("alpha2", L["alpha"])
            k = skey(pair, a1, a2, s)
            if pair == "OO" or k in has_pess:
                continue
            e = EQ[s]
            tag = k[len(pair) + 2:k.rindex("_s")]
            pts = {}
            for f in glob.glob(f"{folder}/rnr_{pair}_a{tag}_s{s}_independent_selfish_p*.json"):
                ptxt = os.path.basename(f)[:-5].split("_p")[-1]
                if ptxt.replace(".", "").isdigit():
                    x = json.load(open(f))
                    pts[x["p"]] = (x["vs_biased"] - e, x["worst_selfish"] - e)
            if 0.0 not in pts or len(pts) < 2:
                continue
            c = L["rows"][0]
            gb = max(c["vs_biased"] - e, pts[0.0][0])
            wb = max(c["worst_selfish"] - e, pts[0.0][1])
            pos = {p: v for p, v in pts.items() if p > 0}
            if not any(is_safe(g, w, gb, wb) for g, w in pos.values()):
                found[k] = dict(source=f"exact ({folder})", tested=sorted(pos), gb=gb, wb=wb,
                                best_margin=max(margin(g, w, gb, wb) for g, w in pos.values()))
    return found


# =====================================================================================
# One solve: CFR+ on the modified game, with checkpoints and resumable state
# =====================================================================================

def jtag(seat, p, setting=None, seed=None):
    """p = 0 solves do not depend on the opponents, so they are shared per seat."""
    t = f"p0_s{seat}" if p == 0 else f"{setting}_p{p:g}"
    return t + (f"_seed{seed}" if seed is not None else "")


def run_job(setting, seat, p, seed, checkpoints, eval_settings, cfr1k):
    from tree_engine import Tree
    from rnr_general import combos, own_reach_sa, mixture
    from reeval_pessimistic import respond_pess
    from q1_alpha_sweep import perturb
    from cfr_path import find_cfr

    tag = jtag(seat, p, setting, seed)
    out_json = os.path.join(OUT, tag + ".json")
    st_file = os.path.join(STATE, tag + ".npz")
    res = json.load(open(out_json)) if os.path.exists(out_json) else {
        "seat": seat, "p": p, "seed": seed, "setting": setting, "checkpoints": {}}

    T = Tree(); U = T.util; s = seat
    base = pickle.load(open(find_cfr(), "rb"))["table"]
    opps = [o for o in range(3) if o != s]

    # Every setting this solve must be evaluated against: its own, or (p = 0) all of the
    # seat's settings. The opponents used IN the solve only matter when p > 0.
    def fixed_for(k):
        pair, a1, a2, _ = parse_skey(k)
        return {o: T.from_table(perturb(base, t, a), o) for o, t, a in zip(opps, pair, (a1, a2))}
    fixes = {k: fixed_for(k) for k in eval_settings}
    fix = fixes[setting] if p > 0 else {o: T.uniform(o) for o in opps}   # unused at p = 0

    def evaluate(strat, fx):
        prof = [None] * 3; prof[s] = strat
        for o in opps:
            prof[o] = fx[o]
        out = {"vs_biased": float(T.ev(prof)[s])}
        for o in opps:
            other = [x for x in opps if x != o][0]
            pr = [None] * 3; pr[s], pr[other] = strat, fx[other]
            out[f"pess_seat{o}"] = float(respond_pess(T, pr, o, U[:, o], U[:, s], EPS_PESS))
            out[f"selfish_seat{o}"] = float(T.respond(pr, o, U[:, o], U[:, s])[1])
        out["worst_pess"] = min(out[f"pess_seat{o}"] for o in opps)
        out["worst_selfish"] = min(out[f"selfish_seat{o}"] for o in opps)
        return out

    # p = 0 job also evaluates the CFR table(s), the other half of the baseline
    if p == 0:
        res.setdefault("cfr", {})
        tables = {"cfr5k": base}
        if cfr1k:
            tables["cfr1k"] = pickle.load(open(cfr1k, "rb"))["table"]
        for name, tab in tables.items():
            for k, fx in fixes.items():
                if k not in res["cfr"].get(name, {}):
                    res["cfr"].setdefault(name, {})[k] = evaluate(T.from_table(tab, s), fx)
        res["cfr_seat_value"] = float(T.ev([T.from_table(base, q) for q in range(3)])[s])

    # --- re-evaluate stored checkpoints against settings added since (p = 0 only) -------
    for it, ck in res["checkpoints"].items():
        miss = [k for k in eval_settings if k not in ck["eval"]]
        if miss:
            strat = np.load(os.path.join(STRAT, f"{tag}_it{it}.npy"))
            for k in miss:
                ck["eval"][k] = evaluate(strat, fixes[k])
    json.dump(res, open(out_json, "w"), indent=1)

    todo = [c for c in checkpoints if str(c) not in res["checkpoints"]]
    if not todo:
        return

    # --- the solver (identical to rnr_general.solve, plus checkpoints and resume) ------
    util_of = {o: U[:, o] for o in opps}                         # selfish free opponents
    cmb = [c for c in combos(opps, p, "independent") if c[0] > 0]
    free_opps = sorted({o for _, m in cmb for o in opps if m[o] == "free"})
    learners = [s] + free_opps
    if os.path.exists(st_file):
        z = np.load(st_file)
        t_done = int(z["t"])
        sig = {q: z[f"sig{q}"] for q in learners}
        R = {q: z[f"R{q}"] for q in learners}
        W = {q: z[f"W{q}"] for q in learners}
        print(f"resuming {tag} from iteration {t_done}", flush=True)
    else:
        t_done = 0
        sig = {q: T.uniform(q) for q in learners}
        if seed is not None:
            rng = np.random.default_rng(seed)
            sig = {q: T.normalize(rng.random(T.nSA[q]) + 1e-3, q) for q in sig}
        R = {q: np.zeros(T.nSA[q]) for q in learners}
        W = {q: np.zeros(T.nSA[q]) for q in learners}

    def profile(modes, cur):
        prof = [None] * 3; prof[s] = cur[s]
        for o in opps:
            prof[o] = fix[o] if modes[o] == "fix" else cur[o]
        return prof

    def gaps(avg):
        pfix = {o: (1.0 if o not in free_opps else sum(pr for pr, m in cmb if m[o] == "fix")) for o in opps}
        mix = {o: mixture(T, o, fix[o], avg.get(o, fix[o]), pfix[o]) for o in opps}
        obj = sum(pr * T.ev(profile(m, avg))[s] for pr, m in cmb)
        pm = [None] * 3
        for o in opps:
            pm[o] = mix[o]
        g = {"learner": float(T.respond(pm, s, U[:, s], U[:, s])[1] - obj)}
        for o in free_opps:
            other = [x for x in opps if x != o][0]
            pr = [None] * 3; pr[s], pr[other] = avg[s], mix[other]
            v_br = T.respond(pr, o, util_of[o], util_of[o])[1]
            pr[o] = avg[o]
            g[f"free_{o}"] = float(v_br - T.values(T.edge_probs(pr), util_of[o])[0])
        return g

    t0 = time.time()
    for t in range(t_done + 1, max(todo) + 1):
        c = np.zeros(T.nSA[s])
        for pr, m in cmb:
            c += pr * T.cfv(profile(m, sig), s, U[:, s])
        ev = np.bincount(T.sai[s], weights=sig[s] * c, minlength=T.nI[s])[T.sai[s]]
        R[s] = np.maximum(R[s] + c - ev, 0)
        sig[s] = T.rm(R[s], s)
        W[s] += t * own_reach_sa(T, sig[s], s) * sig[s]
        for o in free_opps:
            c = np.zeros(T.nSA[o])
            for pr, m in cmb:
                if m[o] == "free":
                    c += pr * T.cfv(profile(m, sig), o, util_of[o])
            ev = np.bincount(T.sai[o], weights=sig[o] * c, minlength=T.nI[o])[T.sai[o]]
            R[o] = np.maximum(R[o] + c - ev, 0)
            sig[o] = T.rm(R[o], o)
            W[o] += t * own_reach_sa(T, sig[o], o) * sig[o]
        if t % 100 == 0:
            print(f"  {tag}: iter {t}/{max(todo)}  [{time.time()-t0:.0f}s]", flush=True)
        if t in todo:
            avg = {q: T.normalize(W[q], q) for q in learners}
            np.save(os.path.join(STRAT, f"{tag}_it{t}.npy"), avg[s])
            ck = {"gaps": gaps(avg) if p > 0 else gaps_p0(T, avg, s, opps, U),
                  "eval": {k: evaluate(avg[s], fixes[k]) for k in eval_settings},
                  "secs": time.time() - t0}
            res["checkpoints"][str(t)] = ck
            np.savez(st_file, t=t, **{f"sig{q}": sig[q] for q in learners},
                     **{f"R{q}": R[q] for q in learners}, **{f"W{q}": W[q] for q in learners})
            json.dump(res, open(out_json, "w"), indent=1)
            print(f"  {tag}: checkpoint {t} saved, gaps "
                  + ", ".join(f"{a} {b:.4f}" for a, b in ck["gaps"].items()), flush=True)


def gaps_p0(T, avg, s, opps, U):
    """At p = 0 the modified game IS the real game: plain per-player best-response gains."""
    prof = [avg[q] for q in range(3)]
    ev = T.ev(prof)
    return {("learner" if q == s else f"free_{q}"): float(T.respond(prof, q, U[:, q], U[:, q])[1] - ev[q])
            for q in range(3)}


# =====================================================================================
# Planning
# =====================================================================================

def fine_grid(step):
    n = int(round(1 / step))
    return [round(k * step, 3) for k in range(1, n)]


def plan(settings, a):
    """[(stage, setting, seat, p, seed, checkpoints)] for the requested stages."""
    full, first = sorted(a.checkpoints), [min(a.checkpoints)]
    jobs = []
    seats = sorted({parse_skey(k)[3] for k in settings})
    if set(a.stages) & {"A", "C"}:
        for s in seats:                                       # baselines at the full budget
            jobs.append(("A", None, s, 0.0, None, full))
    elif "B" in a.stages:
        for s in seats:
            jobs.append(("B", None, s, 0.0, None, first))
    for k, info in settings.items():
        seat = parse_skey(k)[3]
        if "A" in a.stages:
            for p in info["tested"]:
                jobs.append(("A", k, seat, p, None, full))
        if "B" in a.stages:
            for p in fine_grid(a.step):
                if p not in info["tested"]:
                    jobs.append(("B", k, seat, p, None, first))
    return jobs


# =====================================================================================
# Summary
# =====================================================================================

def load_results():
    R = {}
    for f in glob.glob(os.path.join(OUT, "*.json")):
        if os.path.basename(f) == "summary.json":
            continue
        r = json.load(open(f))
        R[os.path.basename(f)[:-5]] = r
    return R


def baselines(R, k, seat, it):
    """(gain, worst) of the best equilibrium-level strategy, using p = 0 at iteration `it`."""
    p0 = R.get(f"p0_s{seat}")
    if not p0 or str(it) not in p0["checkpoints"] or k not in p0["checkpoints"][str(it)]["eval"]:
        return None
    e = p0["cfr_seat_value"]
    cands = [p0["checkpoints"][str(it)]["eval"][k]] + [v[k] for v in p0["cfr"].values() if k in v]
    gb = max(c["vs_biased"] - e for c in cands)
    wb = max(c["worst_pess"] - e for c in cands)
    return gb, wb, e


def points(R, k, seat, it, seed=None):
    """{p: (gain, worst)} for setting k at iteration it (relative to equilibrium value)."""
    out = {}
    for tag, r in R.items():
        if r.get("setting") == k and r["p"] > 0 and r.get("seed") == seed and str(it) in r["checkpoints"]:
            ev = r["checkpoints"][str(it)]["eval"][k]
            out[r["p"]] = (ev["vs_biased"], ev["worst_pess"], r["checkpoints"][str(it)]["gaps"])
    return out


def summarize(settings, a, quiet=False):
    R = load_results()
    if not R:
        raise SystemExit(f"no results in {OUT}/ yet")
    its = sorted({int(i) for r in R.values() for i in r["checkpoints"]})
    i0 = min(a.checkpoints)                  # the original budget: the baseline everyone was judged by
    its = [i for i in its if i >= i0]
    rows, margins_at = [], {}
    for k, info in settings.items():
        seat = parse_skey(k)[3]
        b0 = baselines(R, k, seat, i0)
        if b0 is None:
            continue
        row = {"setting": k, "source": info["source"], "tested": info["tested"], "verdicts": {}}
        e = b0[2]
        for it in its:
            pts = points(R, k, seat, it)
            if not pts:
                continue
            for bname, b in (("baseline@%d" % i0, b0), ("baseline@same", baselines(R, k, seat, it))):
                if b is None:
                    continue
                gb, wb, _ = b
                for scope, ps in (("tested p", [p for p in pts if p in info["tested"]]),
                                  ("all p", list(pts))):
                    if not ps or (scope == "all p" and len(ps) == len(pts) == len(
                            [p for p in pts if p in info["tested"]])):
                        if scope == "all p" and ps:      # nothing beyond the tested p yet
                            m = {p: margin(pts[p][0] - e, pts[p][1] - e, gb, wb) for p in ps}
                            if bname != "baseline@same":
                                margins_at.setdefault(k, {})[it] = m
                        continue
                    m = {p: margin(pts[p][0] - e, pts[p][1] - e, gb, wb) for p in ps}
                    best = max(m, key=m.get)
                    row["verdicts"][f"{it}|{bname}|{scope}"] = dict(
                        safe=[p for p in ps if m[p] > 0], best_p=best, best_margin=m[best],
                        gain=pts[best][0] - e - gb, worst=pts[best][1] - e - wb,
                        max_gap=max(pts[best][2].values()), n=len(ps))
                    if bname.startswith("baseline@") and bname != "baseline@same" and scope == "all p":
                        margins_at.setdefault(k, {})[it] = m
        rows.append(row)
    json.dump(rows, open(os.path.join(OUT, "summary.json"), "w"), indent=1)
    if quiet:
        return margins_at

    print(f"\nSafe = gain >= baseline + {TOL_GAIN} and worst >= baseline - {TOL_WORST} (pessimistic "
          f"punisher). margin = how far the nearer criterion is from being met (> 0 = safe).")
    print("Baseline: best of CFR table(s) and the p = 0 solve, either at the original "
          f"{i0} iterations or at the same budget as the RNR.\n")
    for row in rows:
        k = row["setting"]
        print(f"=== {k}   (originally tested p: {', '.join(f'{p:g}' for p in row['tested'])}; {row['source']})")
        print(f"  {'iters':>6}  {'baseline':<14} {'p searched':<10} {'n':>3}  {'best p':>6}  "
              f"{'margin':>7}  {'gain-gb':>7}  {'worst-wb':>8}  {'gap':>6}  safe p")
        for key, v in row["verdicts"].items():
            it, bname, scope = key.split("|")
            print(f"  {it:>6}  {bname:<14} {scope:<10} {v['n']:>3}  {v['best_p']:>6g}  "
                  f"{v['best_margin']:>+7.3f}  {v['gain']:>+7.3f}  {v['worst']:>+8.3f}  "
                  f"{v['max_gap']:>6.4f}  {', '.join(f'{p:g}' for p in sorted(v['safe'])) or '-'}")
        print()

    # headline: does more compute find a safe response?
    def verdict(row, it, scope, bname):
        v = row["verdicts"].get(f"{it}|{bname}|{scope}")
        return None if v is None else bool(v["safe"])
    print("Settings where a safe response is found (of those with results):")
    for scope in ("tested p", "all p"):
        for it in its:
            for bname in (f"baseline@{i0}", "baseline@same"):
                vs = [verdict(r, it, scope, bname) for r in rows]
                vs = [x for x in vs if x is not None]
                if vs:
                    print(f"  {scope:<9} {it:>5} iters, {bname:<14}: {sum(vs)} of {len(vs)}")
    seeded = [(t, r) for t, r in R.items() if r.get("seed") is not None and r.get("setting") in settings]
    if seeded:
        print("\nRandom restarts (margin vs the uniform-start solve at the same p and iterations, baseline@%d):" % i0)
        for t, r in sorted(seeded):
            k, seat = r["setting"], r["seat"]; gb, wb, e = baselines(R, k, seat, i0)
            for it, ck in r["checkpoints"].items():
                ev = ck["eval"][k]
                ref = points(R, k, seat, int(it)).get(r["p"])
                mr = margin(ev["vs_biased"] - e, ev["worst_pess"] - e, gb, wb)
                mu = margin(ref[0] - e, ref[1] - e, gb, wb) if ref else float("nan")
                print(f"  {k:<16} p {r['p']:<5g} seed {r['seed']:<3} {it:>5} iters: margin {mr:+.3f} (uniform start {mu:+.3f})")
    try:
        plot(margins_at, its)
    except Exception as ex:
        print("(plot skipped:", ex, ")")
    return margins_at


def plot(margins_at, its):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ks = sorted(margins_at)
    if not ks:
        return
    n = len(ks); cols = min(4, n); rows = (n + cols - 1) // cols
    fig, axs = plt.subplots(rows, cols, figsize=(4.2 * cols, 3.2 * rows), squeeze=False, sharey=True)
    cmap = plt.get_cmap("viridis")
    for ax, k in zip(axs.flat, ks):
        for j, it in enumerate(its):
            m = margins_at[k].get(it)
            if m:
                ps = sorted(m)
                ax.plot(ps, [m[p] for p in ps], "-o", ms=3, lw=1.2,
                        color=cmap(j / max(1, len(its) - 1)), label=f"{it} iters")
        ax.axhline(0, color="k", lw=0.8); ax.grid(alpha=0.3)
        ax.set_ylim(-0.25, 0.15)             # the decision is made near 0; far-off p are clipped
        ax.set_title(k, fontsize=10); ax.set_xlabel("p"); ax.set_xlim(0, 1)
    for ax in axs.flat[n:]:
        ax.axis("off")
    for ax in axs[:, 0]:
        ax.set_ylabel("safety margin (> 0 = safe)")
    axs.flat[0].legend(fontsize=8)
    fig.suptitle("Safety margin vs p, by CFR+ iterations\n(baseline at original budget; clipped at -0.25)", fontsize=10)
    plt.tight_layout()
    f = os.path.join(OUT, "margins.png"); plt.savefig(f, dpi=110); plt.close()
    print(f"plot: {f}")


# =====================================================================================
# Runner
# =====================================================================================

def is_done(R, tag, ckpts, eval_keys):
    r = R.get(tag)
    if not r or not all(str(c) in r["checkpoints"] for c in ckpts):
        return False
    return all(k in ck["eval"] for ck in r["checkpoints"].values() for k in eval_keys)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stages", nargs="+", default=["A", "B", "C"], choices=["A", "B", "C"],
                    help="A iterations at tested p; B fine p grid at 600; C extend B's best p")
    ap.add_argument("--checkpoints", type=int, nargs="+", default=[600, 1200, 2400])
    ap.add_argument("--step", type=float, default=0.05, help="fine-grid step in p (stage B)")
    ap.add_argument("--top", type=int, default=2, help="stage C: how many of B's p per setting to extend")
    ap.add_argument("--seeds", type=int, nargs="*", default=[],
                    help="random restarts at the best p per setting (first checkpoint only)")
    ap.add_argument("--settings", nargs="+", default=None, help="e.g. FO_a0.35_s2 (default: detected)")
    ap.add_argument("--cfr1k", default=None, help="optional 1,000-iteration CFR table for the baseline")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--job", nargs=4, metavar=("SETTING", "SEAT", "P", "SEED"), help=argparse.SUPPRESS)
    a = ap.parse_args()
    for d in (OUT, STATE, STRAT, LOGS):
        os.makedirs(d, exist_ok=True)

    found = detect()
    if a.settings:
        settings = {k: found.get(k, dict(source="given", tested=[], gb=None, wb=None, best_margin=None))
                    for k in a.settings}
    else:
        settings = found

    if a.job:
        k, seat, p, seed = a.job
        seat, p = int(seat), float(p)
        seed = None if seed == "none" else int(seed)
        ev = [x for x in settings if parse_skey(x)[3] == seat] if p == 0 else [k]
        run_job(None if p == 0 else k, seat, p, seed, a.checkpoints, ev, a.cfr1k)
        return

    if a.summary:
        summarize(settings, a)
        return

    jobs = plan(settings, a)
    if a.list:
        print(f"{len(settings)} settings with no safe exploitation at the points already computed:")
        for k, v in settings.items():
            bm = f"{v['best_margin']:+.3f}" if v["best_margin"] is not None else "?"
            print(f"  {k:<16} tested p {', '.join(f'{p:g}' for p in v['tested']) or '-':<26} "
                  f"best margin {bm}   ({v['source']})")
        R = load_results()
        for st in sorted({j[0] for j in jobs}):
            J = [j for j in jobs if j[0] == st]
            left = [j for j in J if not is_done(R, jtag(j[2], j[3], j[1], j[4]), j[5], [])]
            hrs = sum(max(j[5]) for j in left) * SEC_PER_ITER / 3600
            print(f"stage {st}: {len(J)} solves, {len(left)} not finished, "
                  f"~{hrs:.0f} CPU-hours left (~{hrs / a.workers:.1f} h on {a.workers} workers)")
        if "C" in a.stages:
            print(f"stage C: after B, the {a.top} best p per setting are extended to {max(a.checkpoints)} "
                  f"iterations (~{len(settings) * a.top * max(a.checkpoints) * SEC_PER_ITER / 3600:.0f} CPU-hours)")
        return

    running = {}

    def launch(job):
        st, k, seat, p, seed, ck = job
        tag = jtag(seat, p, k, seed)
        log = open(os.path.join(LOGS, tag + ".log"), "a")
        argv = [PY, "-u", __file__, "--job", str(k), str(seat), str(p), "none" if seed is None else str(seed),
                "--checkpoints", *map(str, ck)]
        if a.settings:
            argv += ["--settings", *a.settings]
        if a.cfr1k:
            argv += ["--cfr1k", a.cfr1k]
        running[tag] = (subprocess.Popen(argv, stdout=log, stderr=subprocess.STDOUT), log, job)

    def pending(jobs):
        R = load_results()
        out = []
        for j in jobs:
            tag = jtag(j[2], j[3], j[1], j[4])
            ev = [x for x in settings if parse_skey(x)[3] == j[2]] if j[3] == 0 else [j[1]]
            if tag not in running and not is_done(R, tag, j[5], ev):
                out.append(j)
        # p = 0 first (the baselines), then stage order
        return sorted(out, key=lambda j: (j[3] != 0, j[0]))

    t0 = time.time(); last = 0
    queue = pending(jobs)
    extra_planned = False
    print(f"{len(settings)} settings, {len(queue)} solves to run, {a.workers} workers. Ctrl+C to stop.", flush=True)
    try:
        while True:
            while queue and len(running) < a.workers:
                launch(queue.pop(0))
            if not queue and not running:
                # stage C / restarts: once B is in, extend its best p values
                if not extra_planned and ("C" in a.stages or a.seeds):
                    extra_planned = True
                    m = summarize(settings, a, quiet=True)
                    first = min(a.checkpoints)
                    more = []
                    for k, info in settings.items():
                        seat = parse_skey(k)[3]
                        pts = m.get(k, {}).get(first, {})
                        best = sorted(pts, key=pts.get, reverse=True)
                        if "C" in a.stages:
                            more += [("C", k, seat, p, None, sorted(a.checkpoints))
                                     for p in best if p not in info["tested"]][:a.top]
                        for sd in a.seeds:
                            more += [("D", k, seat, p, sd, [first]) for p in best[:1]]
                    jobs += more
                    queue = pending(jobs)
                    print(f"[{(time.time()-t0)/60:6.1f} min] stage C/restarts: {len(queue)} solves", flush=True)
                    if queue:
                        continue
                break
            time.sleep(5)
            for tag in list(running):
                proc, log, job = running[tag]
                if proc.poll() is not None:
                    log.close(); del running[tag]
                    if proc.returncode != 0:
                        print(f"FAILED {tag} (see {LOGS}/{tag}.log)", flush=True)
                    else:
                        print(f"[{(time.time()-t0)/60:6.1f} min] done {tag}; {len(queue)} queued", flush=True)
            if time.time() - last > 900:
                last = time.time()
                print(f"[{(time.time()-t0)/60:6.1f} min] running {len(running)}, queued {len(queue)}", flush=True)
        print(f"finished after {(time.time()-t0)/60:.0f} min")
        summarize(settings, a)
    except KeyboardInterrupt:
        print("\nstopping; rerun the same command to resume (state is saved at each checkpoint)")
        for proc, log, _ in running.values():
            proc.terminate(); log.close()


if __name__ == "__main__":
    main()
