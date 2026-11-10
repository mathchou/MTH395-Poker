"""
Drawing for leduc_pygame.py: an online-poker-room look (dark room, oval felt table, avatars with
name plates, chips in front of each seat, pot in the middle), with the research panels in a
sidebar that Tab hides.

All static art (room, table, cards, avatars) is drawn once at 2x and smooth-scaled, then cached,
so the per-frame cost is just blits and text.
"""

import math
import sys

import pygame

# palette ----------------------------------------------------------------------
ROOM_TOP, ROOM_BOTTOM = (34, 37, 45), (14, 15, 19)
RIM_OUT, RIM_IN = (58, 60, 68), (22, 23, 28)
FELT_CENTER, FELT_EDGE = (44, 132, 78), (16, 78, 44)
FELT_LINE = (70, 150, 100)
PLATE, PLATE_EDGE = (24, 26, 32), (70, 74, 84)
SIDEBAR, SIDEBAR_EDGE = (20, 22, 27), (44, 47, 55)
WHITE, SOFT, DIM = (240, 242, 245), (170, 178, 190), (110, 116, 128)
STACK = (125, 205, 255)
GOLD, ORANGE = (244, 196, 70), (245, 160, 70)
GOOD, BAD = (120, 230, 150), (255, 120, 120)
CARD_RED, CARD_BLACK = (205, 30, 40), (25, 25, 30)
SEAT_COLORS = [(70, 130, 220), (230, 140, 60), (150, 100, 210)]
TYPE_COLORS = {"O": (160, 164, 172), "R": (80, 140, 230), "C": (80, 185, 110), "F": (220, 80, 80)}
BUTTONS = {"fold": ((196, 52, 52), (130, 28, 32)), "check": ((60, 170, 110), (30, 110, 70)),
           "call": ((60, 170, 110), (30, 110, 70)), "raise": ((235, 150, 45), (170, 95, 20)),
           "new": ((70, 130, 220), (40, 80, 160))}
SIDEBAR_W = 400
SS = 2                                    # supersampling factor for cached art


def lerp(a, b, t):
    return a + (b - a) * t


def signed(x):
    return "0.00" if abs(x) < 0.005 else f"{x:+.2f}"


def wrap(font, s, width):
    words, lines, cur = s.split(), [], ""
    for w in words:
        if font.size((cur + " " + w).strip())[0] <= width:
            cur = (cur + " " + w).strip()
        else:
            lines.append(cur); cur = w
    return lines + ([cur] if cur else [])


def mix(c1, c2, t):
    return tuple(int(lerp(x, y, t)) for x, y in zip(c1, c2))


def smooth(surf, size):
    return pygame.transform.smoothscale(surf, size)


# ------------------------------------------------------------------ cached art

def heart(surf, cx, cy, s, color):
    r = s * 0.27
    pygame.draw.circle(surf, color, (int(cx - r * 0.95), int(cy - r * 0.4)), int(r))
    pygame.draw.circle(surf, color, (int(cx + r * 0.95), int(cy - r * 0.4)), int(r))
    pygame.draw.polygon(surf, color, [(cx - 2 * r * 0.98, cy - r * 0.15), (cx + 2 * r * 0.98, cy - r * 0.15),
                                      (cx, cy + s * 0.5)])


def spade(surf, cx, cy, s, color):
    r = s * 0.27
    pygame.draw.polygon(surf, color, [(cx, cy - s * 0.5), (cx - 2 * r * 0.98, cy + r * 0.15),
                                      (cx + 2 * r * 0.98, cy + r * 0.15)])
    pygame.draw.circle(surf, color, (int(cx - r * 0.95), int(cy + r * 0.4)), int(r))
    pygame.draw.circle(surf, color, (int(cx + r * 0.95), int(cy + r * 0.4)), int(r))
    pygame.draw.polygon(surf, color, [(cx, cy + r * 0.2), (cx - r * 0.9, cy + s * 0.5),
                                      (cx + r * 0.9, cy + s * 0.5)])


class Art:
    def __init__(self, fonts):
        self.fonts = fonts
        self.cache = {}
        self.big = {k: pygame.font.SysFont("segoeui,arial,helvetica", s * SS, bold=True)
                    for k, s in (("rank", 30), ("rank_s", 22), ("glyph", 30))}

    def card(self, card_id, w, h, face_up, rank_label, card_rank_suit):
        key = ("card", card_id if face_up else None, w, h)
        if key in self.cache:
            return self.cache[key]
        W, H = w * SS, h * SS
        s = pygame.Surface((W, H), pygame.SRCALPHA)
        rad = int(W * 0.12)
        if not face_up or card_id is None:
            pygame.draw.rect(s, (150, 30, 40), (0, 0, W, H), border_radius=rad)
            inner = pygame.Rect(0, 0, W, H).inflate(-W * 0.16, -W * 0.16)
            pygame.draw.rect(s, (110, 18, 28), inner, border_radius=rad // 2)
            step = W // 6
            for i in range(-H, W + H, step):            # lattice
                pygame.draw.line(s, (170, 50, 60), (inner.x + i, inner.y), (inner.x + i + inner.h, inner.bottom), SS)
                pygame.draw.line(s, (170, 50, 60), (inner.x + i, inner.bottom), (inner.x + i + inner.h, inner.y), SS)
            # re-mask the lattice to the inner rect
            m = pygame.Surface((W, H), pygame.SRCALPHA)
            pygame.draw.rect(m, (255, 255, 255, 255), (0, 0, W, H), border_radius=rad)
            s.blit(m, (0, 0), special_flags=pygame.BLEND_RGBA_MIN)
            pygame.draw.rect(s, (240, 230, 230), (0, 0, W, H), int(W * 0.05), border_radius=rad)
            pygame.draw.rect(s, (170, 50, 60), inner, SS * 2, border_radius=rad // 2)
        else:
            rank, suit = card_rank_suit(card_id)
            color = CARD_RED if suit == 1 else CARD_BLACK
            pygame.draw.rect(s, (252, 252, 250), (0, 0, W, H), border_radius=rad)
            pygame.draw.rect(s, (200, 200, 205), (0, 0, W, H), SS, border_radius=rad)
            glyph = heart if suit == 1 else spade
            lab = self.big["rank"].render(rank_label(rank), True, color)
            s.blit(lab, (int(W * 0.10), int(H * 0.04)))
            glyph(s, W * 0.21, H * 0.06 + lab.get_height() + W * 0.09, W * 0.2, color)
            glyph(s, W * 0.58, H * 0.62, W * 0.52, color)
        surf = smooth(s, (w, h))
        self.cache[key] = surf
        return surf

    def avatar(self, seat, kind, r):
        key = ("avatar", seat, kind, r)
        if key in self.cache:
            return self.cache[key]
        D = 2 * r * SS
        s = pygame.Surface((D, D), pygame.SRCALPHA)
        base = SEAT_COLORS[seat % 3]
        for i in range(D // 2, 0, -1):                     # radial gradient background
            pygame.draw.circle(s, mix(mix(base, WHITE, 0.25), mix(base, (0, 0, 0), 0.45), i / (D / 2)),
                               (D // 2, D // 2), i)
        c = D / 2
        fg = (245, 245, 250)
        if kind == "human":
            pygame.draw.circle(s, fg, (int(c), int(c * 0.78)), int(D * 0.19))
            pygame.draw.ellipse(s, fg, pygame.Rect(c - D * 0.33, c * 1.12, D * 0.66, D * 0.62))
        else:                                               # a little robot
            head = pygame.Rect(0, 0, D * 0.52, D * 0.40); head.center = (c, c * 1.02)
            pygame.draw.rect(s, fg, head, border_radius=int(D * 0.08))
            pygame.draw.line(s, fg, (c, head.y), (c, head.y - D * 0.10), int(D * 0.035))
            pygame.draw.circle(s, fg, (int(c), int(head.y - D * 0.12)), int(D * 0.045))
            for dx in (-0.12, 0.12):
                pygame.draw.circle(s, mix(base, (0, 0, 0), 0.3), (int(c + dx * D), int(head.centery - D * 0.03)),
                                   int(D * 0.055))
            pygame.draw.rect(s, mix(base, (0, 0, 0), 0.3),
                             pygame.Rect(c - D * 0.12, head.centery + D * 0.08, D * 0.24, D * 0.035))
        m = pygame.Surface((D, D), pygame.SRCALPHA)
        pygame.draw.circle(m, (255, 255, 255, 255), (D // 2, D // 2), D // 2)
        s.blit(m, (0, 0), special_flags=pygame.BLEND_RGBA_MIN)
        surf = smooth(s, (2 * r, 2 * r))
        self.cache[key] = surf
        return surf

    def chip(self, r, color):
        key = ("chip", r, color)
        if key in self.cache:
            return self.cache[key]
        D = 2 * r * SS
        s = pygame.Surface((D, D), pygame.SRCALPHA)
        c = D // 2
        pygame.draw.circle(s, color, (c, c), c)
        for k in range(6):                                   # edge stripes
            a = k * math.pi / 3
            pygame.draw.circle(s, WHITE, (int(c + math.cos(a) * c * 0.8), int(c + math.sin(a) * c * 0.8)), int(c * 0.16))
        pygame.draw.circle(s, mix(color, WHITE, 0.25), (c, c), int(c * 0.58))
        pygame.draw.circle(s, WHITE, (c, c), int(c * 0.58), SS)
        surf = smooth(s, (2 * r, 2 * r))
        self.cache[key] = surf
        return surf


def room_and_table(size, table):
    """The room background with the table baked in (drawn at 2x, then scaled)."""
    w, h = size
    cx, cy, rx, ry = table
    W, H = w * SS, h * SS
    s = pygame.Surface((W, H))
    for y in range(0, H, SS * 2):
        pygame.draw.rect(s, mix(ROOM_TOP, ROOM_BOTTOM, y / H), (0, y, W, SS * 2))
    C = (cx * SS, cy * SS)
    shadow = pygame.Surface((W, H), pygame.SRCALPHA)
    for i in range(14):
        e = pygame.Rect(0, 0, (2 * rx + 70 - i * 4) * SS, (2 * ry + 70 - i * 4) * SS)
        e.center = (C[0], C[1] + 22 * SS)
        pygame.draw.ellipse(shadow, (0, 0, 0, 10), e)
    s.blit(shadow, (0, 0))
    rim = 26
    steps = 18
    for i in range(steps):                                  # rim, outer to inner
        t = i / (steps - 1)
        e = pygame.Rect(0, 0, (2 * (rx + rim) - 2 * i * rim / steps) * SS, (2 * (ry + rim) - 2 * i * rim / steps) * SS)
        e.center = C
        pygame.draw.ellipse(s, mix(RIM_OUT, RIM_IN, t), e)
    e = pygame.Rect(0, 0, (2 * rx + 2) * SS, (2 * ry + 2) * SS); e.center = C
    pygame.draw.ellipse(s, (8, 8, 10), e)
    steps = 40
    for i in range(steps):                                  # felt, radial gradient
        t = i / steps
        e = pygame.Rect(0, 0, 2 * rx * (1 - t) * SS, 2 * ry * (1 - t) * SS)
        e.center = C
        pygame.draw.ellipse(s, mix(FELT_EDGE, FELT_CENTER, min(1, t * 1.6)), e)
    e = pygame.Rect(0, 0, (2 * rx - 70) * SS, (2 * ry - 70) * SS); e.center = C
    pygame.draw.ellipse(s, mix(FELT_LINE, FELT_CENTER, 0.3), e, SS * 2)
    return smooth(s, size)


# ------------------------------------------------------------------ the view

class TableView:
    def __init__(self, app, size):
        self.app = app
        self.mod = sys.modules[type(app).__module__]        # helpers live in leduc_pygame
        self.size = size
        self.sidebar = True
        f = "segoeui,arial,helvetica"
        self.fonts = {
            "title": pygame.font.SysFont(f, 22, bold=True),
            "name": pygame.font.SysFont(f, 16, bold=True),
            "stack": pygame.font.SysFont(f, 17, bold=True),
            "body": pygame.font.SysFont(f, 18, bold=True),
            "small": pygame.font.SysFont(f, 14),
            "smallb": pygame.font.SysFont(f, 14, bold=True),
            "tiny": pygame.font.SysFont(f, 12),
            "pot": pygame.font.SysFont(f, 17, bold=True),
            "win": pygame.font.SysFont(f, 20, bold=True),
            "head": pygame.font.SysFont(f, 13, bold=True),
            "mark": pygame.font.SysFont(f, 30, bold=True),
        }
        self.art = Art(self.fonts)
        self.buttons = []
        self._layout()

    def toggle_sidebar(self):
        self.sidebar = not self.sidebar
        self._layout()

    def _layout(self):
        w, h = self.size
        self.tw = w - SIDEBAR_W if self.sidebar else w
        cx, cy = self.tw // 2, 318
        rx, ry = min(int(self.tw * 0.40), 400), 190
        self.table = (cx, cy, rx, ry)
        self.bg = room_and_table(self.size, self.table)
        self.seat_pos = [(cx, cy + ry + 6), (cx - int(rx * 0.80), cy - int(ry * 0.66)),
                         (cx + int(rx * 0.80), cy - int(ry * 0.66))]

    def pos(self, p):
        """Screen position of seat p: the (first) person always sits at the bottom, play goes clockwise."""
        anchor = self.app.person if self.app.person is not None else 0
        return self.seat_pos[(p - anchor) % 3]

    # small drawing helpers ----------------------------------------------------
    def text(self, surf, font, s, color, pos, max_w=None, center=False, shadow=False):
        if max_w is not None and font.size(s)[0] > max_w:
            while s and font.size(s + "…")[0] > max_w:
                s = s[:-1]
            s += "…"
        img = font.render(s, True, color)
        r = img.get_rect(center=pos) if center else img.get_rect(topleft=pos)
        if shadow:
            surf.blit(font.render(s, True, (0, 0, 0)), r.move(1, 1))
        surf.blit(img, r)
        return r

    def rtext(self, surf, font, s, color, topright):
        img = font.render(s, True, color)
        surf.blit(img, img.get_rect(topright=topright))

    def pill(self, surf, rect, color=(0, 0, 0), alpha=150, radius=None, edge=None):
        rect = pygame.Rect(rect)
        p = pygame.Surface(rect.size, pygame.SRCALPHA)
        rad = rect.h // 2 if radius is None else radius
        pygame.draw.rect(p, (*color, alpha), p.get_rect(), border_radius=rad)
        if edge:
            pygame.draw.rect(p, (*edge, 255), p.get_rect(), 1, border_radius=rad)
        surf.blit(p, rect)

    def chip_stack(self, surf, x, y, amount):
        cols = [(200, 50, 50), (40, 120, 200), (40, 160, 90), (30, 30, 35)]
        n = max(1, min(4, int(math.log2(max(amount, 1))) + 1))
        for i in range(n):
            surf.blit(self.art.chip(9, cols[i % 4]), (x - 9, y - 9 - 3 * i))

    # hand facts for the plates -----------------------------------------------------
    def table_facts(self):
        """Who folded, and each player's latest action this round, from the state's history."""
        st = self.app.state
        game = st.get_game()
        s = game.new_initial_state()
        folded, last, rnd = set(), {}, 1
        for a in st.history():
            if s.is_chance_node():
                s.apply_action(a)
                if s.round() != rnd:
                    rnd, last = s.round(), {}
                continue
            p = s.current_player()
            name = self.mod.action_label(s, p, a)
            if a == 0:
                folded.add(p)
            last[p] = name
            s.apply_action(a)
            if not s.is_terminal() and not s.is_chance_node() and s.round() != rnd:
                rnd, last = s.round(), {}
        return folded, last

    # the frame -------------------------------------------------------------------
    def draw(self, surf, mouse):
        app, F, m = self.app, self.fonts, self.mod
        surf.blit(self.bg, (0, 0))
        self.buttons = []
        if app.hand_number == 0:
            self.text(surf, F["title"], "Adaptive seat updating...", WHITE, (20, 16))
            return
        st = app.state
        terminal = st.is_terminal()
        cur = None if terminal else st.current_player()
        cx, cy, rx, ry = self.table
        folded, last = self.table_facts()
        money = app.money()
        t = pygame.time.get_ticks()

        # watermark and round
        mark = F["mark"].render("LEDUC HOLD'EM", True, mix(FELT_CENTER, WHITE, 0.10))
        surf.blit(mark, mark.get_rect(center=(cx, cy - ry + 62)))
        rnd = "Showdown" if terminal else f"Round {st.round()}"
        self.text(surf, F["small"], rnd, mix(FELT_CENTER, WHITE, 0.45), (cx, cy + 58), center=True)

        # board + pot
        bw, bh = 70, 98
        board = app.dealt[app.n] if len(app.dealt) > app.n else None
        br = pygame.Rect(0, 0, bw, bh); br.center = (cx, cy - 6)
        if board is None:
            self.pill(surf, br, (0, 0, 0), 50, radius=8, edge=mix(FELT_LINE, FELT_CENTER, 0.2))
            self.text(surf, F["tiny"], "board", mix(FELT_CENTER, WHITE, 0.4), br.center, center=True)
        else:
            surf.blit(self.art.card(board, bw, bh, True, m.rank_label, m.card_rank_suit), br)
        pot = app.pot()
        if pot is not None and (pot > 0 or not terminal):
            label = f"Total Pot: {m.chips(pot)}"
            pw = F["pot"].size(label)[0] + 28
            self.pill(surf, (cx - pw // 2, br.y - 42, pw, 28), (0, 0, 0), 120)
            self.text(surf, F["pot"], label, WHITE, (cx, br.y - 28), center=True)

        # dealer button (the seat that acts last)
        dx, dy = self.pos(2)
        bx, by = int(lerp(dx, cx, 0.38)), int(lerp(dy, cy, 0.38)) + 34
        pygame.draw.circle(surf, (250, 250, 245), (bx, by), 12)
        pygame.draw.circle(surf, (120, 120, 120), (bx, by), 12, 1)
        self.text(surf, F["smallb"], "D", (30, 30, 30), (bx, by), center=True)

        for p in range(app.n):
            self.draw_seat(surf, p, cur, terminal, folded, last, money, t)

        self.draw_actions(surf, mouse, cur, terminal)
        self.draw_status(surf, cur, terminal)
        if self.sidebar:
            self.draw_sidebar(surf)
        app.buttons = self.buttons

    def draw_seat(self, surf, p, cur, terminal, folded, last, money, t):
        app, F, m = self.app, self.fonts, self.mod
        x, y = self.pos(p)
        cx, cy, _, _ = self.table
        a = app.agents[p]
        human = p in app.human_seats
        r = 36
        out = p in folded

        # hole card above the avatar
        cw, ch = (66, 92) if human else (58, 82)
        card = app.dealt[p] if p < len(app.dealt) else None
        if card is not None and not (out and not app.reveal_all and not human):
            img = self.art.card(card, cw, ch, app.face_up(p), m.rank_label, m.card_rank_suit)
            if out:
                img = img.copy(); img.set_alpha(110)
            surf.blit(img, img.get_rect(midbottom=(x + 6, y - r + 22)))

        # active ring, avatar
        if p == cur:
            glow = 4 + 2 * math.sin(t / 180)
            pygame.draw.circle(surf, GOLD, (x, y), int(r + glow))
        pygame.draw.circle(surf, (10, 10, 12), (x, y), r + 2)
        av = self.art.avatar(p, "human" if human else "bot", r)
        if out:
            av = av.copy(); av.set_alpha(90)
        surf.blit(av, av.get_rect(center=(x, y)))

        # name plate
        plate = pygame.Rect(0, 0, 156, 46); plate.midtop = (x, y + r - 8)
        pygame.draw.rect(surf, PLATE, plate, border_radius=10)
        pygame.draw.rect(surf, GOLD if p == cur else PLATE_EDGE, plate, 2 if p == cur else 1, border_radius=10)
        name = ("You" if len(app.human_seats) == 1 else f"Player {p}") if human else f"Bot {p}"
        self.text(surf, F["name"], name, WHITE, (plate.centerx, plate.y + 12), center=True)
        self.text(surf, F["stack"], m.chips(app.bankroll[p]), STACK, (plate.centerx, plate.y + 31), center=True)

        # tag: last action / fold / result
        tag, col = None, SOFT
        if terminal:
            ret = app.state.returns()[p]
            if ret > 0:
                tag, col = f"WIN {m.chips(ret, sign=True)}", GOLD
            else:
                tag, col = m.chips(ret, sign=True), BAD if ret < 0 else SOFT
        elif out:
            tag = "Fold"
        elif p in last:
            tag = last[p]
        if tag:
            if terminal and app.state.returns()[p] > 0:
                rib = pygame.Rect(0, 0, F["win"].size(tag)[0] + 26, 28); rib.center = (x, y - r - 2)
                pygame.draw.rect(surf, (120, 80, 10), rib.move(0, 2), border_radius=6)
                pygame.draw.rect(surf, GOLD, rib, border_radius=6)
                self.text(surf, F["win"], tag, (40, 25, 0), rib.center, center=True)
            else:
                tr = pygame.Rect(0, 0, F["smallb"].size(tag)[0] + 18, 20); tr.midtop = (x, plate.bottom + 4)
                self.pill(surf, tr, (0, 0, 0), 150)
                self.text(surf, F["smallb"], tag, col, tr.center, center=True)

        # type badge (when types are shown)
        if app.show_types and not human:
            lab = a.label.split("  [")[0]
            t0 = lab[0] if lab[:1] in TYPE_COLORS else "O"
            col = TYPE_COLORS.get(t0, SOFT) if a.kind == "fixed" else GOLD
            br = pygame.Rect(0, 0, min(F["tiny"].size(lab)[0] + 14, 150), 18)
            br.midbottom = (plate.centerx, plate.y - 1) if False else (plate.centerx, plate.y + 1)
            br.midtop = (plate.centerx, plate.bottom + (26 if tag and not terminal else 26 if terminal else 4))
            self.pill(surf, br, col, 200)
            self.text(surf, F["tiny"], lab, (15, 15, 20), br.center, center=True, max_w=140)

        # chips in front of the seat
        if money and not terminal:
            put = app.start_money[p] - money[p]
            if put > 0:
                bx, by = int(lerp(x, cx, 0.42)), int(lerp(y, cy, 0.42))
                if (x, y) == self.seat_pos[0]:
                    by = y - r - 70
                    bx = x + 70
                self.chip_stack(surf, bx - 16, by, put)
                lr = pygame.Rect(bx - 4, by - 10, F["smallb"].size(m.chips(put))[0] + 14, 20)
                self.pill(surf, lr, (0, 0, 0), 140)
                self.text(surf, F["smallb"], m.chips(put), WHITE, lr.center, center=True)

    def draw_actions(self, surf, mouse, cur, terminal):
        app, F, m = self.app, self.fonts, self.mod
        st = app.state
        w, h = self.size
        bw, bh, gap = 150, 58, 12
        y = h - bh - 22
        v = None
        if not terminal and cur in app.human_seats and not app.pending_new_hand:
            if app.show_coach:
                v = app.coach_values(cur, st.information_state_string(cur))
            acts = st.legal_actions()
            x0 = self.tw - 24 - len(acts) * (bw + gap) + gap
            for i, action in enumerate(acts):
                label = m.action_label(st, cur, action)
                sub = None
                if v:
                    Q, eqp, mixv = v
                    sub = f"eq {100 * eqp[action]:.0f}%  {signed(Q[action] - mixv)}"
                self.button(surf, pygame.Rect(x0 + i * (bw + gap), y, bw, bh), label, sub,
                            label.lower(), mouse, action)
        elif terminal:
            self.button(surf, pygame.Rect(self.tw - 24 - 190, y, 190, bh), "Next hand", "N / Space",
                        "new", mouse, "new")

        # coach box, bottom left
        if app.show_coach:
            lines = []
            if app.person in app.coach.table_ev:
                te = app.coach.table_ev[app.person]
                lines.append((f"This table: equilibrium {te['equilibrium']:+.2f} · best response "
                              f"{te['best_response']:+.2f} chips/hand vs your equilibrium value", SOFT))
            if v:
                Q, eqp, mixv = v
                best = max(Q, key=Q.get)
                played = [a for a in Q if eqp[a] > 0.01]
                if Q[best] - min(Q[a] for a in played) < 0.005 and eqp[best] > 0.01:
                    lines.append(("Mixed actions are worth the same here; the mix keeps you unpredictable.", WHITE))
                else:
                    lines.append((f"Best vs these bots: {m.action_label(st, cur, best)} "
                                  f"({signed(Q[best] - mixv)} over the equilibrium mix, you continuing at equilibrium)", WHITE))
            elif not terminal and cur in app.human_seats:
                lines.append(("computing...", SOFT))
            if app.last_feedback:
                lines.append((app.last_feedback, GOLD))
            if lines:
                nb = len(st.legal_actions()) if (not terminal and cur in app.human_seats) else 1
                right = self.tw - 24 - (nb * (bw + gap) if nb > 1 else (190 + gap)) - 16
                bwid = max(right - 16, 300)
                rows = [(ln, c) for s_, c in lines for ln in wrap(F["small"], s_, bwid - 24)]
                box = pygame.Rect(16, h - 22 - 18 * len(rows) - 30, bwid, 18 * len(rows) + 30)
                self.pill(surf, box, (0, 0, 0), 120, radius=10)
                self.text(surf, F["head"], "COACH", GOLD, (box.x + 12, box.y + 7))
                for i, (s_, c) in enumerate(rows):
                    self.text(surf, F["small"], s_, c, (box.x + 12, box.y + 24 + 18 * i))

    def button(self, surf, rect, label, sub, style, mouse, action):
        top, bot = BUTTONS.get(next((k for k in BUTTONS if k in style), "new"))
        hover = rect.collidepoint(mouse)
        if hover:
            top, bot = mix(top, WHITE, 0.15), mix(bot, WHITE, 0.1)
        b = pygame.Surface(rect.size, pygame.SRCALPHA)
        for yy in range(rect.h):
            pygame.draw.line(b, mix(top, bot, yy / rect.h), (0, yy), (rect.w, yy))
        mask = pygame.Surface(rect.size, pygame.SRCALPHA)
        pygame.draw.rect(mask, (255, 255, 255, 255), mask.get_rect(), border_radius=10)
        b.blit(mask, (0, 0), special_flags=pygame.BLEND_RGBA_MIN)
        surf.blit(b, rect.move(0, 0))
        pygame.draw.rect(surf, mix(top, WHITE, 0.35), rect, 1, border_radius=10)
        F = self.fonts
        if sub:
            self.text(surf, F["body"], label, WHITE, (rect.centerx, rect.y + 20), center=True, shadow=True)
            self.text(surf, F["tiny"], sub, (235, 235, 235), (rect.centerx, rect.y + 41), center=True)
        else:
            self.text(surf, F["body"], label, WHITE, rect.center, center=True, shadow=True)
        self.buttons.append((rect, action, label))

    def draw_status(self, surf, cur, terminal):
        app, F = self.app, self.fonts
        if terminal:
            s = f"Hand {app.hand_number} · hand over"
        elif cur in app.human_seats:
            s = f"Hand {app.hand_number} · {'your' if len(app.human_seats) == 1 else f'Player {cur}'} turn"
        else:
            s = f"Hand {app.hand_number} · Bot {cur} thinking..."
        if app.busy():
            s += " · adaptive seat updating"
        w = F["body"].size(s)[0] + 30
        self.pill(surf, (14, 12, w, 32), (0, 0, 0), 140)
        self.text(surf, F["body"], s, WHITE, (29, 17))
        hint = "H hands · T types · C coach · Tab panel · R reset · L load · Esc quit"
        self.text(surf, F["tiny"], hint, DIM, (16, 50))

    # sidebar -------------------------------------------------------------------
    def section(self, surf, title, y):
        x0 = self.tw + 18
        self.text(surf, self.fonts["head"], title, GOLD, (x0, y))
        pygame.draw.line(surf, SIDEBAR_EDGE, (x0 + self.fonts["head"].size(title)[0] + 8, y + 8),
                         (self.size[0] - 18, y + 8))
        return y + 22

    def type_bar(self, surf, x, y, w, types):
        cx = x
        for t in "ORCF":
            seg = int(round(w * types.get(t, 0.0)))
            if seg > 0:
                pygame.draw.rect(surf, TYPE_COLORS[t], pygame.Rect(cx, y, seg, 10))
                cx += seg
        pygame.draw.rect(surf, SIDEBAR_EDGE, pygame.Rect(x, y, w, 10), 1)

    @staticmethod
    def read_text(r):
        s = f"{r['map']} {100 * r['p_map']:.0f}%"
        if "alpha" in r:
            s += f"  α {r['alpha']:.2f} [{r['alpha_lo']:.2f}, {r['alpha_hi']:.2f}]"
        return s

    def draw_sidebar(self, surf):
        app, F = self.app, self.fonts
        w, h = self.size
        x0 = self.tw
        pygame.draw.rect(surf, SIDEBAR, (x0, 0, w - x0, h))
        pygame.draw.line(surf, SIDEBAR_EDGE, (x0, 0), (x0, h))
        X = x0 + 18
        y = self.section(surf, "IDENTIFIER", 16)
        self.text(surf, F["tiny"], f"grid posterior · showdown cards · forget {app.args.forget:g}", DIM, (X, y - 4))
        y += 14
        if app.read:
            for o, r in app.read["your_read"].items():
                o = int(o)
                self.text(surf, F["smallb"], f"Your read of Bot {o}", WHITE, (X, y))
                self.rtext(surf, F["small"], self.read_text(r), WHITE, (w - 18, y))
                self.type_bar(surf, X, y + 20, w - X - 18, r["types"])
                y += 34
                if app.show_types:
                    self.text(surf, F["tiny"], f"true: {app.agents[o].label}", DIM, (X, y - 2), max_w=w - X - 20)
                    y += 14
                y += 4
            rs = app.read["table_reader_seat"]
            r = app.read["table_read"]
            kind = "adaptive" if app.agents[rs].kind == "adaptive" else "observer"
            self.text(surf, F["smallb"], f"Bot {rs} reads you", WHITE, (X, y))
            self.text(surf, F["tiny"], f"({kind})", DIM, (X + F["smallb"].size(f"Bot {rs} reads you")[0] + 6, y + 2))
            self.rtext(surf, F["small"], self.read_text(r), WHITE, (w - 18, y))
            self.type_bar(surf, X, y + 20, w - X - 18, r["types"])
            y += 38
            lx = X
            for t, name in (("O", "equilibrium"), ("R", "raiser"), ("C", "caller"), ("F", "folder")):
                pygame.draw.rect(surf, TYPE_COLORS[t], pygame.Rect(lx, y + 3, 9, 9))
                self.text(surf, F["tiny"], name, SOFT, (lx + 13, y))
                lx += 88
            y += 24

        ad = [a for a in app.agents if a.kind == "adaptive"]
        if ad:
            y = self.section(surf, "ADAPTIVE", y + 4)
            for a in ad:
                s = a.status()
                if app.show_types:
                    self.text(surf, F["small"], f"Bot {a.seat} · {s['policy']} · confidence {s['conf']:.2f}",
                              WHITE, (X, y))
                    self.text(surf, F["small"], f"cell {s['cell'] or '-'} → plays {s['key']}", GOLD, (X, y + 18),
                              max_w=w - X - 20)
                    y += 40
                else:
                    self.text(surf, F["small"], f"Bot {a.seat} adapts (T shows details)", SOFT, (X, y))
                    y += 20
                for note in s["notes"][-2:]:
                    self.text(surf, F["tiny"], note, ORANGE, (X, y), max_w=w - X - 20)
                    y += 16

        y = self.section(surf, "SESSION", y + 6)
        if app.person is not None and app.hands_done:
            p = app.person
            self.text(surf, F["small"], f"Hands {app.hands_done}   chips/hand "
                      f"{(app.bankroll[p] - app.starting_bankroll) / app.hands_done:+.2f}", WHITE, (X, y))
            y += 18
            if app.show_coach:
                self.text(surf, F["small"], f"Luck-adjusted edge vs equilibrium {app.edge[p] / app.hands_done:+.2f}/hand",
                          WHITE, (X, y))
                y += 18
        cfr = app.R.cfr_info
        self.text(surf, F["tiny"], f"Baseline {cfr['file']} · {cfr['iters']} iters · nash_conv {cfr['nash_conv']:.4f}",
                  DIM, (X, y + 2), max_w=w - X - 20)
        self.text(surf, F["tiny"], f"Log {app.history_path.replace(chr(92), '/').split('/')[-1]} · session {app.session}",
                  DIM, (X, y + 18), max_w=w - X - 20)
        y += 40

        y = self.section(surf, "HAND LOG", y)
        n = max(0, (h - y - 10) // 17)
        for i, line in enumerate(app.log[-n:] if n else []):
            col = GOLD if line.startswith("---") else SOFT
            self.text(surf, F["small"], line, col, (X, y + i * 17), max_w=w - X - 20)
