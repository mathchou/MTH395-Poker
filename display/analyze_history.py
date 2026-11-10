"""
Summarise hand histories written by leduc_pygame.py, per session and human seat.

    python analyze_history.py leduc_history.jsonl
    python analyze_history.py leduc_history.jsonl --session 9f440edf3971 --forget 1.0

For each person:
    chips/hand            raw result, with card luck (+/- one standard error)
    luck-adjusted edge    sum of the coach's per-decision advantages over the equilibrium mix, per hand:
                          an unbiased estimate of (their EV - equilibrium EV) against those bots,
                          with far less variance than chips (performance-difference lemma)
    coach shown           share of decisions made with the coach visible (it gives information away)
    identifier            the paper's grid identifier, replayed from an observer seat over the session:
                          what type and alpha the person's play looks like (showdown regime)
"""

import argparse
import math
import os
import sys
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import research_bridge as rb  # noqa: E402


def mean_se(xs):
    n = len(xs)
    if n == 0:
        return float("nan"), float("nan")
    m = sum(xs) / n
    if n < 2:
        return m, float("nan")
    v = sum((x - m) ** 2 for x in xs) / (n - 1)
    return m, math.sqrt(v / n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("history")
    ap.add_argument("--session", default=None)
    ap.add_argument("--forget", type=float, default=1.0, help="identifier forgetting for the replay")
    ap.add_argument("--rnr-dir", default=None)
    a = ap.parse_args()
    path = os.path.abspath(a.history)
    rb.enter_rnr_dir(a.rnr_dir)

    sessions = defaultdict(list)
    for rec in rb.iter_hands(path):
        if a.session is None or rec["session"] == a.session:
            sessions[rec["session"]].append(rec)
    if not sessions:
        sys.exit("no completed hands found")

    import pickle
    import pyspiel
    from cfr_path import find_cfr
    from q2_grid_identify import GridIdentifier
    game = pyspiel.load_game("leduc_poker", {"players": 3})
    base = pickle.load(open(find_cfr(), "rb"))["table"]

    for sid, recs in sessions.items():
        r0 = recs[0]
        print(f"\n=== session {sid}: {len(recs)} hands, seats {r0['seat_specs']}, "
              f"baseline {r0['cfr']['file']} (md5 {r0['cfr']['md5'][:8]})")
        for p in r0["human_seats"]:
            chips = [r["returns"][p] for r in recs]
            edge = [sum(m["coach"]["advantage"] for m in r["moves"]
                        if m["player"] == p and m.get("coach")) for r in recs]
            dec = [m for r in recs for m in r["moves"] if m["player"] == p and m["by"] == "human"]
            shown = sum(1 for m in dec if m.get("coach_shown")) / max(len(dec), 1)
            think = sorted(m["think_ms"] for m in dec if "think_ms" in m)
            obs = (p + 1) % 3
            gi = GridIdentifier(game, base, seat=obs, tremble=rb.TREMBLE, forget=a.forget)
            marks = {}
            for i, r in enumerate(recs, 1):
                gi.update(r["history"], {int(k): v for k, v in r["cards"].items()}, set(r["showdown"]))
                if i in (10, 25, 50, 100, 200, 400) or i == len(recs):
                    marks[i] = rb.read_summary(gi, p)
            m, se = mean_se(chips)
            me, see = mean_se(edge)
            print(f"  seat {p}: chips/hand {m:+.3f} +/- {se:.3f}   luck-adjusted edge {me:+.3f} +/- {see:.3f}"
                  f"   decisions {len(dec)}, coach shown {100 * shown:.0f}%"
                  + (f", median think {think[len(think) // 2] / 1000:.1f}s" if think else ""))
            for i, s in marks.items():
                t = "  ".join(f"{k} {100 * v:.0f}%" for k, v in s["types"].items())
                al = f"  alpha {s['alpha']:.2f} [{s['alpha_lo']:.2f}, {s['alpha_hi']:.2f}]" if "alpha" in s else ""
                print(f"    after {i:>4} hands (seen from seat {obs}): {t}{al}")


if __name__ == "__main__":
    main()
