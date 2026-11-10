# Leduc table (pygame) wired to the research code

Play 3-player Leduc against the paper's opponents and adaptive policies, with an exact coach, the
grid identifier on screen, and research-grade hand logs. Everything is computed by the code in
`../rnr_package` (tree engine, `session_sim`, `adapt_policies`, `q2_grid_identify`), not re-implemented.

```
pip install pygame                      # once, in the project venv (open_spiel is already there)
cd display
python leduc_pygame.py                                  # you (seat 0) vs two CFR+ bots
python leduc_pygame.py --seat1 F:0.4 --seat2 R:0.2      # vs the paper's tilted opponents
python leduc_pygame.py --seat0 adaptive --seat1 human --seat2 R:0.2 --every 10
python leduc_pygame.py --seat1 "F:0.35>R:0.3@50"        # opponent switches style after hand 50
python leduc_pygame.py --no-coach --hide-types --seed 7 # data collection: nothing given away
python analyze_history.py leduc_history.jsonl           # per-session summary of the logs
```

First run builds `rnr_package/leduc3p_tree.npz` (seconds; it is gitignored).

## Seats

| spec | plays |
|---|---|
| `human` | clicked by a person |
| `O` | the CFR+ baseline (`cfr_path` rule: 5,000-iteration table) |
| `F:0.4`, `R:0.2`, `C:0.6` | baseline tilted toward fold/raise/call by alpha (`Strategies.tilt`) |
| `F:0.35>R:0.3@200` | switches after hand 200 (`adapt_policies.style_at`) |
| `adaptive` | seat 0: **selection** (paper §6.3); seats 1–2: **step 0.5**; pessimistic bank, forgetting 0.98, update every `--every` hands (paper: 25); plays p = 0 until the first update |
| `adaptive:bbr` etc. | force `sel`, `stepT`, or `bbr` |
| `random`, `file:PATH` | uniform, or a `.json`/`.pkl` table (old `--strategy` flags still work) |

**The strategy bank is not on this computer.** `adaptive` needs `rnr_package/results_het/rnr_*_strategy.npy`
(gitignored). Copy them in and the app finds them; until then the adaptive seat falls back to the
blended best response (`bbr`), says so on screen and in the log, and is **not safe**. If only part of the
bank is present, selection is restricted to the playable strategies and the panel shows the coverage.

## Panels

- **Coach** (`C`): each button shows the equilibrium probability and the exact value of the action
  minus the equilibrium mix, against the bots' actual strategies this hand (hidden cards weighted by how
  the bots played; you continue at equilibrium). Also the table's value for equilibrium play and for a
  best response. It is an oracle: it knows the bots' strategies.
- **Luck-adjusted edge**: the sum of those per-decision advantages, per hand. By the performance-difference
  lemma it is an unbiased estimate of (your EV − equilibrium EV) against these bots, with much less
  variance than chips.
- **Identifier**: the grid posterior (showdown cards, 1% tremble, forgetting `--forget`) from your seat
  about the bots, and how the table reads you (the adaptive seat's own identifier, else an observer).
- Cards of players who folded stay hidden at the end of a hand (the identifier's showdown regime);
  `H` reveals everything.

## Log format (`--history`, one JSON line per hand, schema `leduc_pygame/2`)

`history` is OpenSpiel's full action list, so `(history, cards, showdown)` feed straight into
`GridIdentifier.update` (checked: replaying a log reproduces the on-screen read exactly). Each move has
the info state, equilibrium and bot probabilities, the bot's strategy key, and for people the coach's
values, whether the coach was visible, and think time. Each hand also records seat specs, the CFR
table's md5, adaptive state, the table's exact values and the identifier reads.

## Checks run

- Tilted tables equal `q1_alpha_sweep.perturb` (max diff 2e-16).
- Coach values equal brute-force enumeration over hidden cards at 78 information sets (max diff 4e-15).
- The table value for CFR (+0.223) and best response (+1.127) vs F0.4 + R0.2 match `cross_eval/evals_s0.json`.
- `hand_facts` matches `q2_identify.play_hand` on 300 hands.
- Adaptive `sel`/`step0.5` run end to end with a placeholder bank; `bbr` fallback runs with no bank.
