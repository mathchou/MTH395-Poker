"""
Bridge between the pygame table (leduc_pygame.py) and the research code in ../rnr_package.

Nothing here re-implements the research: bots, the identifier, the adaptive policies and
the exact evaluations all call the same functions the paper's numbers came from.

    tilts         session_sim.Strategies.tilt  (== q1_alpha_sweep.perturb, checked in selftest)
    identifier    q2_grid_identify.GridIdentifier  (showdown regime, 1% tremble)
    adaptive      adapt_policies.choose  ("sel" in seat 0, "step0.5" in seats 1-2), with the
                  pessimistic bank and exponential forgetting (0.98 by default, paper section 6.4);
                  falls back to session_sim's blended best response when the bank is absent
    coach         tree_engine.Tree passes: counterfactual action values at the human's
                  information set against the bots' actual strategies

All research files are read relative to rnr_package/, so call enter_rnr_dir() first
(leduc_pygame.py does this after making its own paths absolute).

Seat specs (command line --seat0/--seat1/--seat2):
    human                     clicked by a person
    O                         the CFR+ baseline (equilibrium player)
    F:0.4  R:0.2  C:0.6       a tilt of the baseline toward fold / raise / call by alpha
    F:0.35>R:0.3@200          switches style after hand 200 (as in session_sim / adapt_policies)
    adaptive                  identifies the other two and adapts (policy chosen by seat)
    adaptive:sel | adaptive:step0.5 | adaptive:bbr   force a policy
    random                    uniform over legal actions
    file:PATH                 a strategy table (.json or .pkl with a "table" key)
"""

import glob
import hashlib
import io
import json
import os
import pickle
import sys
import threading
import time
import zipfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np

RNR_DIR = Path(__file__).resolve().parent.parent / "rnr_package"
SCHEMA = "leduc_pygame/2"
TREMBLE = 0.01                      # identifier's random-play allowance, as in every paper run
REGIME = "showdown"                 # identifier sees cards only at showdown


def enter_rnr_dir(rnr_dir=None):
    """Put rnr_package on sys.path and make it the working directory (its scripts use relative paths)."""
    d = Path(rnr_dir).resolve() if rnr_dir else RNR_DIR
    if not (d / "rnr_general.py").exists():
        raise SystemExit(f"research code not found in {d} (pass --rnr-dir)")
    if str(d) not in sys.path:
        sys.path.insert(0, str(d))
    os.chdir(d)
    return d


# ------------------------------------------------------------------ strategy files

def load_strategy(path):
    """{info_state: {action: prob}} from .json (any of the old layouts) or .pkl ({"table": ...})."""
    if str(path).endswith(".pkl"):
        with open(path, "rb") as f:
            data = pickle.load(f)
        table = data.get("table", data)
        return {k: {int(a): float(q) for a, q in d.items()} for k, d in table.items()}
    with open(path) as f:
        data = json.load(f)
    table = data.get("policy", data)
    out = {}
    for k, probs in table.items():
        items = probs.items() if isinstance(probs, dict) else probs
        out[k] = {int(a): float(q) for a, q in items}
    return out


# ------------------------------------------------------------------ the shared research state

class Research:
    """Game, CFR+ baseline, tree engine and tilts: loaded once, shared by every agent."""

    def __init__(self, cfr=None, log=print):
        import pyspiel
        import tree_engine
        from cfr_path import find_cfr
        from session_sim import Strategies

        self.log = log
        self.game = pyspiel.load_game("leduc_poker", {"players": 3})
        path = find_cfr(cfr)
        raw = open(path, "rb").read()
        blob = pickle.loads(raw)
        self.base = blob["table"]
        self.cfr_info = dict(file=os.path.basename(path), iters=blob.get("iters"),
                             nash_conv=blob.get("nash_conv"), md5=hashlib.md5(raw).hexdigest())
        if not os.path.exists(tree_engine.TREE_FILE):
            log(f"building {tree_engine.TREE_FILE} (one time, ~10-30 s) ...")
            tree_engine.build()
        self.T = tree_engine.Tree()
        self.S = Strategies(self.T, self.base)
        self.eq_ev = self.T.ev(self.S.base)                 # each seat's equilibrium value
        self.key_index = [{k: i for i, k in enumerate(self.T.keys[q])} for q in range(3)]
        self._tables, self._p0 = {}, {}

    # strategies -------------------------------------------------------------
    def tilt(self, seat, t, a):
        """(flat, table) for seat playing the baseline tilted toward t by a."""
        k = (seat, t, round(float(a), 6))
        if k not in self._tables:
            flat = self.S.tilt(seat, t, a)
            self._tables[k] = (flat, self.S.table(seat, flat))
        return self._tables[k]

    def flat_from_table(self, seat, table):
        """Flat array for seat from a dict table; missing information sets play uniformly."""
        T = self.T
        out = T.uniform(seat).copy()
        for i, k in enumerate(T.keys[seat]):
            d = table.get(k)
            if not d:
                continue
            lo, hi = T.off[seat][i], T.off[seat][i + 1]
            vals = np.array([max(d.get(int(T.saa[seat][j]), 0.0), 0.0) for j in range(lo, hi)])
            if vals.sum() > 0:
                out[lo:hi] = vals / vals.sum()
        return out

    def p0(self, seat):
        """The shared p = 0 restricted response for seat (equilibrium-level, solved by rnr_general)."""
        if seat in self._p0:
            return self._p0[seat]
        f = f"results/p0cache_s{seat}_selfish.npz"
        if os.path.exists(f):
            flat = np.load(f, allow_pickle=True)["s0"]
        elif os.path.exists("results.zip") and f in zipfile.ZipFile("results.zip").namelist():
            flat = np.load(io.BytesIO(zipfile.ZipFile("results.zip").read(f)), allow_pickle=True)["s0"]
        else:
            self.log(f"no p=0 solve for seat {seat}; using the CFR table instead")
            flat = self.S.base[seat]
        self._p0[seat] = flat
        return flat


# ------------------------------------------------------------------ agents

class Agent:
    kind = "?"
    busy = False

    def __init__(self, seat, R):
        self.seat, self.R = seat, R
        self.flat, self.tab, self.label = None, None, ""

    def start_hand(self, n):
        pass

    def probs(self, state):
        """{action: prob} at the current information state (renormalised over legal actions)."""
        legal = state.legal_actions()
        d = self.tab.get(state.information_state_string(self.seat)) if self.tab else None
        w = [max(d.get(a, 0.0), 0.0) for a in legal] if d else [0.0] * len(legal)
        if sum(w) <= 0:
            w = [1.0] * len(legal)
        tot = sum(w)
        return {a: x / tot for a, x in zip(legal, w)}

    def observe(self, hist, cards, showdown):
        pass

    def after_hand(self, n):
        pass

    def status(self):
        return dict(kind=self.kind, label=self.label)


class Human(Agent):
    kind = "human"

    def __init__(self, seat, R):
        super().__init__(seat, R)
        self.label = "human"


class Fixed(Agent):
    """A tilt of the baseline, optionally switching style (adapt_policies.style_at semantics)."""
    kind = "fixed"

    def __init__(self, seat, R, spec):
        super().__init__(seat, R)
        import adapt_policies as apol
        self.apol, self.spec = apol, spec
        apol.phases(spec)                                   # validate now, not mid-session
        self.start_hand(1)

    def start_hand(self, n):
        t, a = self.apol.style_at(self.spec, n)
        self.flat, self.tab = self.R.tilt(self.seat, t, a)
        self.label = "O (equilibrium)" if t == "O" else f"{t}:{a:g}"
        if ">" in self.spec:
            self.label += f"  [{self.spec}]"


class FileAgent(Agent):
    kind = "file"

    def __init__(self, seat, R, path):
        super().__init__(seat, R)
        self.tab = load_strategy(path)
        self.flat = R.flat_from_table(seat, self.tab)
        self.label = f"file {os.path.basename(path)}"
        self.path = os.path.abspath(path)


class RandomAgent(Agent):
    kind = "random"

    def __init__(self, seat, R):
        super().__init__(seat, R)
        self.flat, self.tab, self.label = R.T.uniform(seat), {}, "random"


class Adaptive(Agent):
    """
    Identifies the other two seats with the paper's grid identifier and, every `every` hands,
    picks a strategy with adapt_policies.choose:
        sel       seat 0 only: selection from the whole bank, safe against every cell holding
                  90% of the posterior (paper section 6.3; needs cross_eval/evals_s0.json)
        stepT     the most likely cell's largest safe p (pessimistic) once confidence > T
        bbr       no bank: (1 - c) * own base + c * best response to the posterior's prediction
                  (session_sim mode "bbr"; NOT safe -- shown only as a fallback)
    Plays the p = 0 response until the first update, as in adapt_policies.simulate.
    """
    kind = "adaptive"

    def __init__(self, seat, R, policy="auto", every=25, forget=0.98):
        super().__init__(seat, R)
        import adapt_policies as apol
        from q2_grid_identify import GridIdentifier
        self.apol, self.every, self.forget = apol, every, forget
        self.opps = [o for o in range(3) if o != seat]
        self.bank = apol.load_bank(pess=True, seat=seat)
        self.n_bank = sum(len(c["paths"]) for c in self.bank.values())
        self.notes = []
        if policy == "auto":
            policy = "sel" if seat == 0 else "step0.5"
        if policy == "sel" and seat != 0:
            self.notes.append("selection needs the seat-0 bank matrix; using step0.5")
            policy = "step0.5"
        if policy != "bbr" and self.n_bank == 0:
            self.notes.append("strategy bank (*_strategy.npy) not found: falling back to bbr (not safe)")
            policy = "bbr"
        self.policy = policy
        self.lock = threading.Lock()
        if policy == "bbr":
            import session_sim
            args = SimpleNamespace(tremble=TREMBLE, forget=forget, switch=0.0, mode="bbr", beta=1.0,
                                   regime=REGIME, tau=0.5, p_max=0.5)
            self.inner = session_sim.Adaptive(seat, "", R.S, R.game, args, {})
            self.gi = self.inner.gi
            self.flat, self.tab = self.inner.flat, self.inner.tab
            self.key = "base"
        else:
            self.inner = None
            self.gi = GridIdentifier(R.game, R.base, seat=seat, tremble=TREMBLE, forget=forget)
            if policy.startswith("sel"):
                self._matrix()
            self.key = "p0"
            self.flat = R.p0(seat)
            self.tab = R.S.table(seat, self.flat)
        self.conf, self.cell, self.p, self.updates = 0.0, None, 0.0, 0
        self._label()

    def _matrix(self):
        """The bank matrix selection scores against, restricted to strategies we can actually play."""
        apol = self.apol
        cache = {}
        for f in (os.path.join("cross_eval", "evals_s0.json"), "adapt_evals.json"):
            if os.path.exists(f):
                cache.update(json.load(open(f)))
        M = apol.build_matrix(cache)
        have = {"p0"} | {f"{apol.cell_str(c)}|{p:g}" for c, b in self.bank.items() for p in b["paths"]}
        full = sum(len(v) for v in M.values())
        M = {t: {k: v for k, v in D.items() if k in have} for t, D in M.items()}
        kept = sum(len(v) for v in M.values())
        if kept < full:
            self.notes.append(f"bank matrix: {kept}/{full} entries playable (missing strategy files)")
        apol.G["matrix"] = M

    def _flat_for(self, key):
        if key == "p0":
            return self.R.p0(self.seat)
        if key.startswith("br|"):
            t1, a1, t2, a2 = self.apol.cell_from_str(key[3:])
            T, S = self.R.T, self.R.S
            prof = [None] * 3
            prof[self.opps[0]], prof[self.opps[1]] = S.tilt(self.opps[0], t1, a1), S.tilt(self.opps[1], t2, a2)
            return T.respond(prof, self.seat, T.util[:, self.seat], T.util[:, self.seat])[0]
        cell, p = key.split("|")
        return np.load(self.bank[self.apol.cell_from_str(cell)]["paths"][float(p)])

    def _label(self):
        self.label = f"adaptive {self.policy} (forget {self.forget:g}, every {self.every})"

    def observe(self, hist, cards, showdown):
        with self.lock:
            self.gi.update(hist, cards, showdown)        # inner.gi is the same object in bbr mode

    def after_hand(self, n):
        if n % self.every == 0:
            self.busy = True
            threading.Thread(target=self._recompute, daemon=True).start()

    def _recompute(self):
        try:
            with self.lock:
                if self.inner is not None:
                    self.inner.recompute()
                    self.flat, self.tab = self.inner.flat, self.inner.tab
                    self.conf, self.key = self.inner.conf, self.inner.used
                    self.cell = "".join(self.inner.map_types)
                else:
                    key, p, cell, c = self.apol.choose(self.gi, self.policy, self.bank)
                    try:
                        flat = self._flat_for(key)
                    except (KeyError, FileNotFoundError, OSError):
                        self.notes.append(f"missing strategy for {key}; played p0")
                        key, p, flat = "p0", 0.0, self.R.p0(self.seat)
                    self.tab = self.R.S.table(self.seat, flat)
                    self.flat, self.key, self.p, self.conf = flat, key, p, c
                    self.cell = self.apol.cell_str(cell)
                self.updates += 1
        finally:
            self.busy = False

    def status(self):
        return dict(kind=self.kind, label=self.label, policy=self.policy, key=self.key, p=self.p,
                    conf=self.conf, cell=self.cell, updates=self.updates, bank_strategies=self.n_bank,
                    notes=list(self.notes))


def make_agent(seat, spec, R, every=25, forget=0.98):
    spec = spec.strip()
    if spec == "human":
        return Human(seat, R)
    if spec == "random":
        return RandomAgent(seat, R)
    if spec.startswith("file:"):
        return FileAgent(seat, R, spec[5:])
    if spec.startswith("adaptive"):
        pol = spec.partition(":")[2] or "auto"
        return Adaptive(seat, R, pol, every=every, forget=forget)
    return Fixed(seat, R, spec)


# ------------------------------------------------------------------ coach

class Coach:
    """
    Exact action values at a seat's information sets, against the other seats' ACTUAL strategies
    this hand (people are modelled as the equilibrium), with the seat continuing at equilibrium:

        Q(I, a) = sum_h reach_-i(h) v(ha) / sum_h reach_-i(h)        (tree_engine.cfv, normalised)

    The hidden cards are weighted by how likely the bots were to play as they did with them.
    Advantage A(I, a) = Q(I, a) - sum_b sigma*(b|I) Q(I, b). Summed over a person's decisions it
    estimates (their EV - equilibrium EV) against these bots without card luck
    (performance-difference lemma).
    """

    def __init__(self, R):
        self.R = R
        self.Q, self.table_ev = {}, {}

    def prepare(self, seat, flats):
        R, T = self.R, self.R.T
        prof = [flats[q] if (q != seat and flats[q] is not None) else R.S.base[q] for q in range(3)]
        u = T.util[:, seat]
        c = T.cfv(prof, seat, u)
        r = T.reach(T.edge_probs(prof, skip=seat))
        e = T.kmask[seat]
        den = np.bincount(T.esa[e], weights=r[T.parent[e]], minlength=T.nSA[seat])
        self.Q[seat] = np.where(den > 1e-15, c / np.where(den > 1e-15, den, 1), np.nan)
        eq = R.eq_ev[seat]
        ev_eq = T.ev(prof)[seat] - eq
        _, br = T.respond(prof, seat, u, u)
        self.table_ev[seat] = dict(equilibrium=float(ev_eq), best_response=float(br - eq))

    def values(self, seat, info_state):
        """({action: Q}, {action: equilibrium prob}, equilibrium-mix value) or None."""
        R, T = self.R, self.R.T
        if seat not in self.Q or info_state not in R.key_index[seat]:
            return None
        i = R.key_index[seat][info_state]
        lo, hi = T.off[seat][i], T.off[seat][i + 1]
        acts = [int(a) for a in T.saa[seat][lo:hi]]
        q = self.Q[seat][lo:hi]
        if np.isnan(q).any():
            return None
        eqp = R.S.base[seat][lo:hi]
        return dict(zip(acts, map(float, q))), dict(zip(acts, map(float, eqp))), float(eqp @ q)


# ------------------------------------------------------------------ identifier panels

def read_summary(gi, seat_modelled):
    """What identifier gi believes about one seat: type probabilities, most likely type, its alpha."""
    from q2_grid_identify import TYPES
    P, summ = gi.summary(REGIME)
    M = P.sum(1) if seat_modelled == gi.opps[0] else P.sum(0)
    types = {k: float(v) for k, v in summ[seat_modelled]["types"].items()}
    best = max(types, key=types.get)
    out = dict(types=types, map=best, p_map=types[best])
    if best != "O":
        i = TYPES.index(best)
        idx = list(range(1 + i * len(gi.grid), 1 + (i + 1) * len(gi.grid)))
        m = M[idx] / max(M[idx].sum(), 1e-300)
        a = gi.alphas[idx]
        cdf = np.cumsum(m)
        out.update(alpha=float(m @ a), alpha_lo=float(a[min(np.searchsorted(cdf, 0.05), len(a) - 1)]),
                   alpha_hi=float(a[min(np.searchsorted(cdf, 0.95), len(a) - 1)]))
    return out


class Reads:
    """
    'Your read': the identifier from a person's seat, modelling the two others.
    'Table read': how the table reads that person -- an adaptive bot's own identifier if there is
    one, otherwise an observer identifier in the next seat.
    """

    def __init__(self, R, person, agents, forget=0.98):
        from q2_grid_identify import GridIdentifier
        self.person = person
        self.mine = GridIdentifier(R.game, R.base, seat=person, tremble=TREMBLE, forget=forget)
        ad = [a for a in agents if a.kind == "adaptive"]
        if ad:
            self.reader, self.observer = ad[0], None
        else:
            obs = (person + 1) % 3
            self.reader = None
            self.observer = GridIdentifier(R.game, R.base, seat=obs, tremble=TREMBLE, forget=forget)
        self.reader_seat = ad[0].seat if ad else (person + 1) % 3

    def observe(self, hist, cards, showdown):
        self.mine.update(hist, cards, showdown)
        if self.observer is not None:
            self.observer.update(hist, cards, showdown)

    def summary(self):
        out = {"your_read": {o: read_summary(self.mine, o) for o in self.mine.opps}}
        if self.reader is not None:
            with self.reader.lock:
                out["table_read"] = read_summary(self.reader.gi, self.person)
        else:
            out["table_read"] = read_summary(self.observer, self.person)
        out["table_reader_seat"] = self.reader_seat
        return out


# ------------------------------------------------------------------ hand facts and history files

def hand_facts(state):
    """(history, {seat: card}, showdown seats) exactly as q2_identify.play_hand reports them."""
    hist = state.history()
    folded, st = set(), state.get_game().new_initial_state()
    for a in hist:
        if not st.is_chance_node() and a == 0:
            folded.add(st.current_player())
        st.apply_action(a)
    alive = {p for p in range(3) if p not in folded}
    return hist, {p: hist[p] for p in range(3)}, (alive if len(alive) >= 2 else set())


def iter_hands(path, completed_only=True):
    """Hand records written by leduc_pygame.py (schema leduc_pygame/2)."""
    with open(path) as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            if rec.get("schema") != SCHEMA or (completed_only and not rec.get("completed")):
                continue
            yield rec


def now_iso():
    return time.strftime("%Y-%m-%dT%H:%M:%S")
