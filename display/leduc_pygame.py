"""
Three-player Leduc at a pygame table, wired to the research code in ../rnr_package.

    python leduc_pygame.py                                   # you in seat 0 vs two CFR+ bots
    python leduc_pygame.py --seat1 F:0.4 --seat2 R:0.2       # vs the paper's tilted opponents
    python leduc_pygame.py --seat0 adaptive --seat1 human --seat2 R:0.2 --every 10
    python leduc_pygame.py --seat1 F:0.35>R:0.3@50           # an opponent who switches style
    python leduc_pygame.py --no-coach --hide-types           # data collection: nothing given away

Seat specs are documented in research_bridge.py. The old flags (--human, --bots, --strategy,
--seat-strategy) still work.

Panels
    coach        equilibrium probability and exact value of each action against these bots
                 (C toggles; every decision logs whether it was visible)
    identifier   the paper's grid identifier from your seat, and how the table reads you
    adaptive     the adaptive seat's confidence, most likely cell and the bank strategy in play

Keys: H reveal hands  T show bot types  C coach  N/Space new hand  R reset bankrolls
      L load strategy file into random/file seats  Esc quit

Every hand is appended to --history as one JSON line (schema leduc_pygame/2): the full action
history (compatible with q2_identify.play_hand), cards, showdown seats, every decision with the
equilibrium and bot probabilities and the coach's values, adaptive-bot state, identifier reads.
"""

import argparse
import os
import random
import re
import threading
import uuid

import pygame

import research_bridge as rb
from table_view import TableView

# Layout and style
W, H = 1280, 760
FELT = (28, 94, 62)
PANEL = (20, 70, 46)
EDGE = (60, 120, 90)
WHITE = (245, 245, 245)
SOFT = (200, 220, 205)
BLACK = (20, 20, 20)
RED = (200, 40, 40)
GOLD = (240, 200, 70)
ORANGE = (245, 160, 70)
GOOD, BAD = (140, 255, 160), (255, 150, 150)
BACK_BLUE = (40, 70, 150)
CARD_W, CARD_H = 70, 100
N = 3

RANK_LABELS = ["J", "Q", "K", "A"]           # 3-player Leduc: 8 cards, 4 ranks x 2 suits
ACTION_COLORS = {"fold": (200, 80, 80), "call": (90, 170, 100), "check": (90, 170, 100),
                 "raise": (80, 130, 210)}
TYPE_COLORS = {"O": (170, 170, 170), "R": (80, 130, 210), "C": (90, 170, 100), "F": (200, 80, 80)}


def card_rank_suit(card_id, num_suits=2):
    return card_id // num_suits, card_id % num_suits


def chips(x, sign=False):
    """Chip amounts: split pots pay half chips, so show .5 instead of rounding it away."""
    s = f"{x:+.1f}" if sign else f"{x:.1f}"
    return s[:-2] if s.endswith(".0") else s


def action_label(state, player, action):
    """OpenSpiel calls action 1 "Call" even with nothing to call; show "Check" then (no fold legal)."""
    name = state.action_to_string(player, action)
    if name == "Call" and 0 not in state.legal_actions():
        return "Check"
    return name


def rank_label(rank):
    return RANK_LABELS[rank] if rank < len(RANK_LABELS) else str(rank)


def choose_strategy_file():
    """Open a file picker (tkinter) and return the chosen path, or ''."""
    try:
        import tkinter as tk
        from tkinter import filedialog
        root = tk.Tk()
        root.withdraw()
        root.attributes("-topmost", True)
        path = filedialog.askopenfilename(
            title="Load strategy file",
            filetypes=[("Strategy", "*.json *.pkl"), ("All files", "*.*")])
        root.destroy()
        return path
    except Exception:
        return ""


class LeducPygame:
    def __init__(self, R, specs, args):
        self.R, self.args = R, args
        self.game = R.game
        self.n = N
        self.agents = [rb.make_agent(q, s, R, every=args.every, forget=args.forget)
                       for q, s in enumerate(specs)]
        self.specs = list(specs)
        self.human_seats = {q for q, a in enumerate(self.agents) if a.kind == "human"}
        self.person = min(self.human_seats) if self.human_seats else None
        self.reveal_all = False
        self.show_types = not args.hide_types
        self.show_coach = not args.no_coach
        self.rng = random.Random(args.seed)
        self.session = uuid.uuid4().hex[:12]
        self.hand_number = 0
        self.buttons = []
        self.last_bot_move = 0
        self.starting_bankroll = args.bankroll
        self.bankroll = [float(args.bankroll)] * N
        self.settled = False
        self.history_path = args.history
        self.coach = rb.Coach(R)
        self.coach_thread = None
        self.reads = rb.Reads(R, self.person, self.agents, forget=args.forget) \
            if self.person is not None else None
        self.read = self.reads.summary() if self.reads else None
        self.edge = {q: 0.0 for q in self.human_seats}       # summed advantages vs equilibrium
        self.decisions_n = {q: 0 for q in self.human_seats}
        self.hands_done = 0
        self.last_feedback = ""
        self.pending_new_hand = False
        self.log, self.moves, self.dealt = [], [], []
        for a in self.agents:
            for note in getattr(a, "notes", []):
                self.add_log(f"P{a.seat}: {note}")
        self.request_new_hand()
        self.maybe_deal()

    # Game flow -----------------------------------------------------------------
    def busy(self):
        return any(a.busy for a in self.agents)

    def request_new_hand(self):
        """Deal as soon as no adaptive seat is still updating (it must use its new strategy)."""
        if self.moves and not self.settled:
            self.save_hand(completed=False)
            self.moves = []
        self.pending_new_hand = True

    def maybe_deal(self):
        if self.pending_new_hand and not self.busy():
            self.pending_new_hand = False
            self.new_hand()

    def new_hand(self):
        self.state = self.game.new_initial_state()
        self.moves, self.dealt, self.log = [], [], self.log[-4:]
        self.hand_number += 1
        self.settled = False
        for a in self.agents:
            a.start_hand(self.hand_number)
        self.agent_status = [a.status() for a in self.agents]
        self.add_log(f"--- Hand {self.hand_number} ---")
        self.advance_chance()
        m = self.money()
        self.start_money = [x + 1 for x in m] if m else [100] * N   # ante of 1 already posted
        flats = [a.flat for a in self.agents]
        self.coach.Q.clear()
        self.coach_thread = threading.Thread(
            target=lambda: [self.coach.prepare(q, flats) for q in sorted(self.human_seats)], daemon=True)
        self.coach_thread.start()
        self.turn_started = pygame.time.get_ticks()

    def coach_values(self, seat, info_state, wait=False):
        if wait and self.coach_thread is not None:
            self.coach_thread.join()
        return self.coach.values(seat, info_state)

    def add_log(self, msg):
        self.log.append(msg)
        self.log = self.log[-17:]

    def advance_chance(self):
        while not self.state.is_terminal() and self.state.is_chance_node():
            outcomes, probs = zip(*self.state.chance_outcomes())
            action = self.rng.choices(outcomes, weights=probs, k=1)[0]
            self.dealt.append(action)
            if len(self.dealt) > self.n:
                self.add_log(f"Board card: {rank_label(card_rank_suit(action)[0])}")
            self.state.apply_action(action)

    def play(self, action, by="human", probs=None):
        p = self.state.current_player()
        info = self.state.information_state_string(p)
        eq = self.R.base.get(info, {})
        rec = {
            "move": len(self.moves) + 1, "player": p, "by": by, "round": self.state.round(),
            "info_state": info, "legal_actions": list(self.state.legal_actions()),
            "action": action, "action_name": action_label(self.state, p, action),
            "eq_probs": {str(a): q for a, q in eq.items()},
            "policy_probs": {str(a): q for a, q in probs.items()} if probs else None,
            "strategy": self.agent_status[p].get("key") or self.agent_status[p]["label"],
        }
        if by == "human":
            v = self.coach_values(p, info, wait=True)
            rec["think_ms"] = pygame.time.get_ticks() - self.turn_started
            rec["coach_shown"] = self.show_coach
            if v:
                Q, eqp, mix = v
                adv = Q[action] - mix
                rec["coach"] = {"q": {str(a): x for a, x in Q.items()}, "eq_mix": mix, "advantage": adv}
                self.edge[p] += adv
                self.decisions_n[p] += 1
                best = max(Q, key=Q.get)
                self.last_feedback = (f"Last: {rec['action_name']} {adv:+.2f} vs the equilibrium mix"
                                      f" (best was {action_label(self.state, p, best)} "
                                      f"{Q[best] - mix:+.2f})")
        self.moves.append(rec)
        self.add_log(f"P{p}: {rec['action_name']}")
        self.state.apply_action(action)
        self.advance_chance()
        self.turn_started = pygame.time.get_ticks()
        self.settle()

    def settle(self):
        if not (self.state.is_terminal() and not self.settled):
            return
        self.settled = True
        self.hands_done += 1
        for p, r in enumerate(self.state.returns()):
            self.bankroll[p] += r
        self.facts = rb.hand_facts(self.state)
        for a in self.agents:
            a.observe(*self.facts)
        if self.reads:
            self.reads.observe(*self.facts)
            self.read = self.reads.summary()
        sd = sorted(self.facts[2])
        self.add_log("Showdown: " + (", ".join(f"P{p}" for p in sd) if sd else "none"))
        self.add_log("Bankrolls: " + "  ".join(f"P{p}={chips(b)}" for p, b in enumerate(self.bankroll)))
        self.save_hand(completed=True)
        for a in self.agents:
            a.after_hand(self.hand_number)
            if a.busy:
                self.add_log(f"P{a.seat} (adaptive) updating its strategy...")

    def reset_bankrolls(self):
        self.bankroll = [float(self.starting_bankroll)] * self.n
        self.add_log("Bankrolls reset")

    def bot_step(self):
        if self.pending_new_hand or self.state.is_terminal() or self.busy():
            return
        p = self.state.current_player()
        if p in self.human_seats:
            return
        now = pygame.time.get_ticks()
        if now - self.last_bot_move < self.args.bot_delay:
            return
        self.last_bot_move = now
        probs = self.agents[p].probs(self.state)
        acts = list(probs)
        action = self.rng.choices(acts, weights=[probs[a] for a in acts], k=1)[0]
        self.play(action, by="bot", probs=probs)

    def load_file_into_bots(self, path):
        n = 0
        for q, a in enumerate(self.agents):
            if a.kind in ("random", "file"):
                self.agents[q] = rb.FileAgent(q, self.R, path)
                self.specs[q] = f"file:{path}"
                n += 1
        self.add_log(f"Loaded {os.path.basename(path)} into {n} seat(s)" if n else
                     "No random/file seats to load into")

    def save_hand(self, completed):
        st = self.state
        facts = self.facts if completed else (st.history(), None, None)
        record = {
            "schema": rb.SCHEMA, "session": self.session, "time": rb.now_iso(),
            "hand": self.hand_number, "completed": completed,
            "seat_specs": self.specs, "human_seats": sorted(self.human_seats),
            "cfr": self.R.cfr_info, "seed": self.args.seed,
            "settings": {"every": self.args.every, "forget": self.args.forget,
                         "coach_shown": self.show_coach, "types_shown": self.show_types,
                         "hands_revealed": self.reveal_all},
            "history": list(facts[0]),
            "cards": {str(p): c for p, c in facts[1].items()} if facts[1] else None,
            "cards_labels": [rank_label(card_rank_suit(c)[0]) for c in self.dealt],
            "showdown": sorted(facts[2]) if facts[2] is not None else None,
            "moves": self.moves,
            "returns": list(st.returns()) if completed else None,
            "bankroll_after": list(self.bankroll),
            "agents": self.agent_status,
            "table_ev": {str(q): v for q, v in self.coach.table_ev.items()},
            "reads_after": self.read if completed else None,
            "final_state": str(st),
        }
        try:
            import json
            with open(self.history_path, "a") as f:
                f.write(json.dumps(record) + "\n")
        except OSError as e:
            self.add_log(f"Could not save history: {e}")

    # Helpers -------------------------------------------------------------------
    def money(self):
        m = re.search(r"Money[^:\n]*:\s*([\d\- ]+)", str(self.state))
        vals = [int(x) for x in m.group(1).split()] if m else None
        return vals if vals and len(vals) == self.n else None

    def pot(self):
        m = re.search(r"Pot:\s*(\d+)", str(self.state))
        return int(m.group(1)) if m else None

    def face_up(self, p):
        if self.reveal_all:
            return True
        if self.state.is_terminal() and p in self.facts[2]:
            return True
        if len(self.human_seats) == 1:
            return p in self.human_seats
        return (not self.state.is_terminal()) and p == self.state.current_player() \
            and p in self.human_seats

    # Drawing -------------------------------------------------------------------
    def draw(self, surf, mouse):
        self.view.draw(surf, mouse)

    # Events --------------------------------------------------------------------
    def click(self, pos):
        for rect, action, _ in self.buttons:
            if rect.collidepoint(pos):
                if action == "new":
                    self.request_new_hand()
                else:
                    self.play(action)
                return


def seat_specs(args):
    """Seat specs from --seatK, or from the old --human/--bots/--strategy/--seat-strategy flags."""
    explicit = [args.seat0, args.seat1, args.seat2]
    legacy = args.human is not None or args.bots or args.strategy or args.seat_strategy
    if any(explicit) or not legacy:
        default = ["human", "O", "O"]
        return [e or d for e, d in zip(explicit, default)]
    if args.bots or args.human is None:
        human = [0]
    else:
        human = args.human
    specs = ["human" if q in human else (f"file:{args.strategy}" if args.strategy else "random")
             for q in range(N)]
    for spec in args.seat_strategy or []:
        seat, _, path = spec.partition("=")
        specs[int(seat)] = f"file:{path}"
    return specs


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for q in range(N):
        ap.add_argument(f"--seat{q}", help="seat spec (see research_bridge.py)")
    ap.add_argument("--every", type=int, default=25, help="adaptive seats update every N hands (paper: 25)")
    ap.add_argument("--forget", type=float, default=0.98, help="identifier forgetting per hand (paper: 0.98)")
    ap.add_argument("--no-coach", action="store_true", help="start with the coach hidden (C toggles)")
    ap.add_argument("--hide-types", action="store_true", help="start with bot types hidden (T toggles)")
    ap.add_argument("--bot-delay", type=int, default=700, help="ms between bot moves")
    ap.add_argument("--seed", type=int, default=None, help="seed for cards and bot moves")
    ap.add_argument("--cfr", default=None, help="CFR table (default: rnr_package's cfr_path rule)")
    ap.add_argument("--rnr-dir", default=None, help="research code folder (default ../rnr_package)")
    ap.add_argument("--bankroll", type=float, default=100, help="starting bankroll for each seat")
    ap.add_argument("--history", default="leduc_history.jsonl", help="where hand histories are appended")
    # old interface
    ap.add_argument("--human", type=int, nargs="+", help="(old) seats controlled by clicking")
    ap.add_argument("--bots", action="store_true", help="(old) only seat 0 is human, rest random")
    ap.add_argument("--strategy", help="(old) strategy file (.json/.pkl) for all bot seats")
    ap.add_argument("--seat-strategy", action="append", metavar="SEAT=FILE", help="(old) per-seat file")
    ap.add_argument("--players", type=int, default=N, help="must be 3 (the research setup)")
    args = ap.parse_args()
    if args.players != N:
        ap.error("the research integration is for 3-player Leduc only")

    # make user paths absolute before moving into rnr_package
    args.history = os.path.abspath(args.history)
    if args.cfr:
        args.cfr = os.path.abspath(args.cfr)
    specs = seat_specs(args)
    specs = [f"file:{os.path.abspath(s[5:])}" if s.startswith("file:") else s for s in specs]
    args.strategy = os.path.abspath(args.strategy) if args.strategy else None

    rb.enter_rnr_dir(args.rnr_dir)
    print("loading baseline and tree engine ...", flush=True)
    R = rb.Research(args.cfr)
    try:
        app = LeducPygame(R, specs, args)
    except (OSError, ValueError, KeyError) as e:
        ap.error(f"could not set up seats {specs}: {e}")

    pygame.init()
    screen = pygame.display.set_mode((W, H))
    pygame.display.set_caption("Leduc Hold'em - safe exploitation table")
    clock = pygame.time.Clock()
    app.view = TableView(app, (W, H))

    running = True
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                elif event.key == pygame.K_r:
                    app.reset_bankrolls()
                elif event.key == pygame.K_l:
                    path = choose_strategy_file()
                    if path:
                        try:
                            app.load_file_into_bots(path)
                        except (OSError, ValueError, TypeError, AttributeError) as e:
                            app.add_log(f"Load failed: {e}")
                elif event.key == pygame.K_h:
                    app.reveal_all = not app.reveal_all
                elif event.key == pygame.K_t:
                    app.show_types = not app.show_types
                elif event.key == pygame.K_TAB:
                    app.view.toggle_sidebar()
                elif event.key == pygame.K_c:
                    app.show_coach = not app.show_coach
                elif event.key in (pygame.K_n, pygame.K_SPACE):
                    app.request_new_hand()
            elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                app.click(event.pos)

        app.maybe_deal()
        app.bot_step()
        app.draw(screen, pygame.mouse.get_pos())
        pygame.display.flip()
        clock.tick(30)

    if app.moves and not app.settled:
        app.save_hand(completed=False)
    pygame.quit()


if __name__ == "__main__":
    main()
