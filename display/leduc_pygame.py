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

# Layout and style
W, H = 1200, 740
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
    def text(self, surf, font, s, color, pos, max_w=None):
        if max_w is not None and font.size(s)[0] > max_w:
            while s and font.size(s + "…")[0] > max_w:
                s = s[:-1]
            s += "…"
        surf.blit(font.render(s, True, color), pos)

    def draw_card(self, surf, x, y, card_id, face_up, fonts):
        rect = pygame.Rect(x, y, CARD_W, CARD_H)
        if not face_up or card_id is None:
            pygame.draw.rect(surf, BACK_BLUE, rect, border_radius=8)
            pygame.draw.rect(surf, WHITE, rect, 3, border_radius=8)
            pygame.draw.rect(surf, WHITE, rect.inflate(-24, -24), 2, border_radius=4)
            return
        rank, suit = card_rank_suit(card_id)
        pygame.draw.rect(surf, WHITE, rect, border_radius=8)
        pygame.draw.rect(surf, BLACK, rect, 2, border_radius=8)
        color = RED if suit == 1 else BLACK
        label = fonts["card"].render(rank_label(rank), True, color)
        surf.blit(label, label.get_rect(center=rect.center))
        pygame.draw.circle(surf, color, (rect.x + 14, rect.y + 14), 6, 0 if suit == 1 else 2)

    def type_bar(self, surf, x, y, w, types):
        cx = x
        for t in "ORCF":
            seg = int(round(w * types.get(t, 0.0)))
            if seg > 0:
                pygame.draw.rect(surf, TYPE_COLORS[t], pygame.Rect(cx, y, seg, 12))
                cx += seg
        pygame.draw.rect(surf, EDGE, pygame.Rect(x, y, w, 12), 1)

    @staticmethod
    def read_text(r):
        s = f"{r['map']} {100 * r['p_map']:.0f}%"
        if "alpha" in r:
            s += f"  α≈{r['alpha']:.2f} [{r['alpha_lo']:.2f}, {r['alpha_hi']:.2f}]"
        return s

    def draw(self, surf, fonts, mouse):
        surf.fill(FELT)
        if self.pending_new_hand and self.hand_number == 0:
            self.text(surf, fonts["title"], "Adaptive seat updating...", WHITE, (20, 14))
            return
        st = self.state
        terminal = st.is_terminal()
        cur = None if terminal else st.current_player()
        money = self.money()

        status = "Hand over" if terminal else f"Player {cur} to act"
        if not terminal and cur not in self.human_seats:
            status += " (bot)"
        if self.busy():
            status += "  ·  adaptive seat updating..."
        self.text(surf, fonts["title"], f"Hand {self.hand_number}:  {status}", WHITE, (20, 14))
        self.text(surf, fonts["small"],
                  "H reveal hands   T bot types   C coach   N/Space new hand   R reset bankrolls   "
                  "L load strategy   Esc quit", SOFT, (20, 54))

        # Seats
        seat_w, gap, y0 = 200, 14, 86
        for p in range(self.n):
            x = 20 + p * (seat_w + gap)
            box = pygame.Rect(x, y0, seat_w, 200)
            pygame.draw.rect(surf, PANEL, box, border_radius=10)
            pygame.draw.rect(surf, GOLD if p == cur else EDGE, box, 4 if p == cur else 2, border_radius=10)
            a = self.agents[p]
            who = "you" if p in self.human_seats and len(self.human_seats) == 1 else \
                ("human" if p in self.human_seats else "bot")
            self.text(surf, fonts["body"], f"Player {p} ({who})", WHITE, (x + 10, y0 + 8), seat_w - 16)
            self.text(surf, fonts["small"], f"Bank: {chips(self.bankroll[p])}", GOLD, (x + 10, y0 + 34))
            if money and not terminal:
                self.text(surf, fonts["small"], f"In pot: {self.start_money[p] - money[p]}",
                          (210, 230, 215), (x + 100, y0 + 34))
            if self.show_types and p not in self.human_seats:
                self.text(surf, fonts["small"], a.label, SOFT, (x + 10, y0 + 52), seat_w - 16)
            card = self.dealt[p] if p < len(self.dealt) else None
            self.draw_card(surf, x + (seat_w - CARD_W) // 2, y0 + 72, card, self.face_up(p), fonts)
            if terminal:
                r = st.returns()[p]
                self.text(surf, fonts["body"], chips(r, sign=True), GOOD if r > 0 else BAD, (x + 10, y0 + 172))

        # Board, pot, what this table is worth
        bx, by = 20, 300
        self.text(surf, fonts["body"], "Board", WHITE, (bx, by))
        board = self.dealt[self.n] if len(self.dealt) > self.n else None
        self.draw_card(surf, bx, by + 28, board, board is not None, fonts)
        if board is None:
            pygame.draw.rect(surf, EDGE, pygame.Rect(bx, by + 28, CARD_W, CARD_H), 2, border_radius=8)
        pot = self.pot()
        if pot is not None:
            self.text(surf, fonts["title"], f"Pot: {pot}", GOLD, (bx + 100, by + 58))
        if self.show_coach and self.person in self.coach.table_ev:
            te = self.coach.table_ev[self.person]
            self.text(surf, fonts["small"], "This table, per hand vs your equilibrium value (exact):",
                      SOFT, (270, by + 34))
            self.text(surf, fonts["small"], f"  playing equilibrium {te['equilibrium']:+.2f}    "
                      f"best response {te['best_response']:+.2f}", WHITE, (270, by + 54))

        # Actions + coach
        self.buttons = []
        ay = 450
        self.text(surf, fonts["body"], "Actions", WHITE, (20, ay))
        if not terminal and cur in self.human_seats and not self.pending_new_hand:
            v = self.coach_values(cur, st.information_state_string(cur)) if self.show_coach else None
            for i, action in enumerate(st.legal_actions()):
                label = action_label(st, cur, action)
                color = next((c for k, c in ACTION_COLORS.items() if k in label.lower()), (170, 170, 170))
                rect = pygame.Rect(20 + i * 190, ay + 30, 175, 64)
                self.buttons.append((rect, action, label))
                shade = tuple(min(255, c + 30) for c in color) if rect.collidepoint(mouse) else color
                pygame.draw.rect(surf, shade, rect, border_radius=10)
                pygame.draw.rect(surf, WHITE, rect, 2, border_radius=10)
                t = fonts["body"].render(label, True, WHITE)
                surf.blit(t, t.get_rect(center=(rect.centerx, rect.y + (20 if self.show_coach else 32))))
                if v:
                    Q, eqp, mix = v
                    sub = fonts["small"].render(f"eq {100 * eqp[action]:.0f}%   {Q[action] - mix:+.2f}",
                                                True, WHITE)
                    surf.blit(sub, sub.get_rect(center=(rect.centerx, rect.y + 46)))
            if self.show_coach:
                if v:
                    Q, eqp, mix = v
                    best = max(Q, key=Q.get)
                    played = [a for a in Q if eqp[a] > 0.01]          # actions equilibrium actually mixes
                    if Q[best] - min(Q[a] for a in played) < 0.005 and eqp[best] > 0.01:
                        msg = ("Coach: vs these bots the actions equilibrium mixes here are worth the same "
                               "(within 0.005); the mix only keeps you unpredictable")
                    else:
                        msg = (f"Coach: vs these bots {action_label(st, cur, best)} is best, "
                               f"{Q[best] - mix:+.2f} chips over the equilibrium mix (you continuing at equilibrium)")
                else:
                    msg = "Coach: computing..." if self.coach_thread and self.coach_thread.is_alive() \
                        else "Coach: this spot is unreachable under the model"
                self.text(surf, fonts["small"], msg, SOFT, (20, ay + 104), 640)
        elif terminal:
            rect = pygame.Rect(20, ay + 30, 190, 64)
            self.buttons.append((rect, "new", "New hand"))
            shade = (110, 160, 230) if rect.collidepoint(mouse) else (80, 130, 210)
            pygame.draw.rect(surf, shade, rect, border_radius=10)
            pygame.draw.rect(surf, WHITE, rect, 2, border_radius=10)
            t = fonts["body"].render("New hand", True, WHITE)
            surf.blit(t, t.get_rect(center=rect.center))
        if self.show_coach and self.last_feedback:
            self.text(surf, fonts["small"], self.last_feedback, WHITE, (20, ay + 124), 640)

        # Session stats
        sy = 600
        if self.person is not None and self.hands_done:
            p = self.person
            chips = (self.bankroll[p] - self.starting_bankroll) / self.hands_done
            s = f"Hands {self.hands_done}   your chips/hand {chips:+.2f}"
            if self.show_coach:
                s += f"   luck-adjusted edge vs equilibrium play {self.edge[p] / self.hands_done:+.2f}/hand"
            self.text(surf, fonts["small"], s, WHITE, (20, sy), 640)
        cfr = self.R.cfr_info
        self.text(surf, fonts["small"], f"Baseline: {cfr['file']} ({cfr['iters']} iters, nash_conv "
                  f"{cfr['nash_conv']:.4f})", SOFT, (20, sy + 70))
        self.text(surf, fonts["small"], f"History file: {os.path.basename(self.history_path)}  "
                  f"(session {self.session})", SOFT, (20, sy + 90))

        # Identifier / adaptive panel
        px, pw = 670, 510
        panel = pygame.Rect(px, 86, pw, 300)
        pygame.draw.rect(surf, PANEL, panel, border_radius=10)
        pygame.draw.rect(surf, EDGE, panel, 2, border_radius=10)
        self.text(surf, fonts["body"], "Identifier", WHITE, (px + 10, 92))
        self.text(surf, fonts["small"], f"grid posterior, showdown cards, forget {self.args.forget:g}",
                  SOFT, (px + 120, 97))
        yy = 124
        if self.read:
            for o, r in self.read["your_read"].items():
                o = int(o)
                self.text(surf, fonts["small"], f"Your read of P{o}:", WHITE, (px + 10, yy))
                self.type_bar(surf, px + 130, yy + 3, 120, r["types"])
                self.text(surf, fonts["small"], self.read_text(r), WHITE, (px + 260, yy), pw - 270)
                if self.show_types:
                    self.text(surf, fonts["small"], f"true: {self.agents[o].label}", SOFT,
                              (px + 130, yy + 18), pw - 140)
                yy += 42
            rs = self.read["table_reader_seat"]
            r = self.read["table_read"]
            kind = "adaptive" if self.agents[rs].kind == "adaptive" else "observer"
            self.text(surf, fonts["small"], f"P{rs} ({kind}) reads you:", WHITE, (px + 10, yy), 175)
            self.type_bar(surf, px + 190, yy + 3, 60, r["types"])
            self.text(surf, fonts["small"], self.read_text(r), WHITE, (px + 260, yy), pw - 270)
            yy += 30
            leg = px + 10
            for t, name in (("O", "equilibrium"), ("R", "over-raiser"), ("C", "over-caller"), ("F", "over-folder")):
                pygame.draw.rect(surf, TYPE_COLORS[t], pygame.Rect(leg, yy + 4, 10, 10))
                self.text(surf, fonts["small"], name, SOFT, (leg + 14, yy))
                leg += 120
            yy += 26
        for a in self.agents:
            if a.kind != "adaptive":
                continue
            s = a.status()
            line = (f"P{a.seat} {s['policy']}: c={s['conf']:.2f}  cell {s['cell'] or '-'}  "
                    f"plays {s['key']}  ({s['updates']} updates)")
            if self.show_types or a.seat in self.human_seats:
                self.text(surf, fonts["small"], line, GOLD, (px + 10, yy), pw - 20)
                yy += 20
            for note in s["notes"][-2:]:
                self.text(surf, fonts["small"], note, ORANGE, (px + 10, yy), pw - 20)
                yy += 18

        # Log
        panel = pygame.Rect(px, 396, pw, 330)
        pygame.draw.rect(surf, PANEL, panel, border_radius=10)
        pygame.draw.rect(surf, EDGE, panel, 2, border_radius=10)
        self.text(surf, fonts["body"], "Hand log", WHITE, (px + 10, 402))
        for i, line in enumerate(self.log):
            self.text(surf, fonts["small"], line, (220, 235, 225), (px + 10, 432 + i * 17), pw - 20)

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
    pygame.display.set_caption("Leduc Poker - safe exploitation table (OpenSpiel + pygame)")
    clock = pygame.time.Clock()
    fonts = {
        "title": pygame.font.SysFont("arial", 28, bold=True),
        "body": pygame.font.SysFont("arial", 21, bold=True),
        "small": pygame.font.SysFont("arial", 15),
        "card": pygame.font.SysFont("arial", 44, bold=True),
    }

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
                elif event.key == pygame.K_c:
                    app.show_coach = not app.show_coach
                elif event.key in (pygame.K_n, pygame.K_SPACE):
                    app.request_new_hand()
            elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                app.click(event.pos)

        app.maybe_deal()
        app.bot_step()
        app.draw(screen, fonts, pygame.mouse.get_pos())
        pygame.display.flip()
        clock.tick(30)

    if app.moves and not app.settled:
        app.save_hand(completed=False)
    pygame.quit()


if __name__ == "__main__":
    main()
