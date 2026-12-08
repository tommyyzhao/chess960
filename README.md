# Chess960 LLM Benchmark

**Live leaderboard:** [tommyyzhao.github.io/chess960](https://tommyyzhao.github.io/chess960/)

A reproducible **Chess960 (Fischer Random)** LLM benchmark built in [BAML v1](https://github.com/boundaryml/baml) (`0.26.0`) with a deterministic `python-chess` + Stockfish/Fairy-Stockfish bridge (`Threads=1, Hash=64`, fixed `10,000`-node anchors). Shuffled starting back ranks neutralize memorized opening theory and force models to play from move one under strict Chess960 king-captures-rook castling UCI (`e1h1`, not `e1g1`).

## Key Findings

### 1. Protocol v3 Leaderboard (243 games, fixed-node 10k anchors)
All ratings are fitted via **joint Davidson-Bradley-Terry MLE** (modeling draws and White color advantage) over Chess960 games only (`211` Chess960 games; `32` Standard Chess `#518` control games excluded), pinned to `Stockfish-Elo1320-10000n = 1320` as an internal relative scale, with **full-Hessian + anchor-calibration-SE 95% CIs** from 560 fixed-node calibration games across 20 non-`#518` Chess960 starts.

| Rank | Model | Games (960 / #518) | W–D–L | Comp. | Relative Chess960 Elo | 95% CI | Excl. Forfeits | Est. $/Game | Turns/Ply |
|---:|---|---:|---|---:|---:|---|---:|---:|---:|
| 1 | **Claude Opus 5.5 (low)** | 14 (10 / 4) | 8–1–5 | 100% | **1,165** | `[887, 1443]` | 1,167 | $1.86 | 1.00 |
| 2 | **GLM 5.3 Flash (high)** | 5 (5 / 0) | 4–0–1 | 100% | **1,006** | `[483, 1530]` | 1,014 | $0.17 | 1.12 |
| 3 | **Claude Sonnet 5.5 (low)** | 34 (30 / 4) | 18–4–12 | 100% | **962** | `[758, 1166]` | 966 | $0.48 | 1.01 |
| 4 | **Claude Sonnet 5.5 (high)** | 10 (10 / 0) | 3–1–6 | 100% | **915** | `[619, 1212]` | 913 | $1.14 | 1.02 |
| 5 | **Claude Haiku 5.5 (high)** | 34 (30 / 4) | 17–5–12 | 100% | **822** | `[622, 1023]` | 831 | $0.53 | 1.00 |
| 6 | **GLM 5.3 (low)** | 6 (6 / 0) | 3–1–2 | 100% | **627** | `[210, 1044]` | 629 | $0.25 | 1.03 |
| 7 | **Claude Haiku 5.5 (low)** | 34 (30 / 4) | 14–2–18 | 100% | **588** | `[384, 792]` | 599 | $0.22 | 1.00 |
| 8 | **GPT-6 Luna (high)** | 44 (40 / 4) | 12–18–14 | 100% | **544** | `[353, 735]` | 576 | $0.19 | 1.00 |
| 9 | **GLM 5.3 (high)** | 6 (6 / 0) | 3–0–3 | 50% | **510** | `[97, 923]` | — (3–0) | $0.60 | 1.34 |
| 10 | **MiniMax M3.1 Flash (low)** | 4 (4 / 0) | 1–0–3 | 100% | **481** | `[-128, 1091]` | 475 | $0.01 | 1.02 |
| 11 | **GPT-6 Luna (low)** | 36 (32 / 4) | 8–17–11 | 100% | **428** | `[210, 646]` | 444 | $0.06 | 1.00 |
| 12 | **GPT-6 Luna (medium)** | 26 (22 / 4) | 3–16–7 | 100% | **423** | `[186, 661]` | 435 | $0.12 | 1.00 |
| 13 | **GPT-OSS 120B (high)** | 12 (12 / 0) | 4–1–7 | 50% | **360** | `[62, 658]` | **798** | $0.26 | 1.17 |
| 14 | **GPT-OSS 120B (medium)** | 22 (18 / 4) | 4–6–12 | 100% | **359** | `[90, 627]` | 347 | $0.11 | 1.01 |
| 15 | **GPT-OSS 120B (low)** | 12 (12 / 0) | 1–4–7 | 75% | **181** | `[-151, 513]` | 284 | $0.03 | 1.04 |
| 16 | **GLM 5.3 Flash (low)** | 6 (6 / 0) | 1–1–4 | 83% | **152** | `[-308, 612]` | 307 | $0.05 | 1.06 |

*Unrated:* `DeepSeek v4.1 Flash (low)` (`0–2`, `0%` completion — 32k overthinking forfeits in 2 & 11 plies), `DeepSeek v4.1 Flash (high)` (`0–2`, `0%` completion — 32k overthinking forfeits in 5 & 6 plies), and `MiniMax M3.1 Flash (high)` (`1–0`, `n=1`).

- **Frontier ceiling (`Claude Opus 5.5 (low)`):** First model on the board to clear calibrated `FSF-Elo1200-10000n` (`1,030`) — checkmating `FSF-Elo1500-10000n` as Black in 48 plies, drawing as White, sweeping `FSF-Elo1200-10000n` `2–0` on `#194`, and finishing with `100%` completion (`0.14` mistakes/game).
- **Cost–Elo Pareto breakthrough (`GLM 5.3 Flash (high)`):** Leaps **`+854` Elo** over `GLM 5.3 Flash (low)` (`152 → 1,006 [483, 1530]`, `100%` completion) — checkmating `FSF-Elo900-10000n` in 119 plies at just **`$0.17/game`** (nearly 3× cheaper than `Claude Sonnet 5.5 (low)`).
- **Overthinking collapse across three model families (`GPT-OSS 120B (high)`, `GLM 5.3 (high)`, and `DeepSeek v4.1 Flash`):** All three exhaust the `32,768`-token output budget inside internal reasoning before emitting a move JSON — `GPT-OSS 120B (high)` drops from `798` excl.-forfeits Elo to `360` (`50%` comp.), `GLM 5.3 (high)` goes `3–0` by checkmate (including a 29-ply mate vs. `FSF-800`) yet forfeits all 3 harder games (`50%` comp., `510` Elo vs. `627` on `low`), and `DeepSeek v4.1 Flash` forfeits `4/4` across both `low` and `high` (`109k–248k` reasoning tokens/game).
- **Non-linear effort scaling on `GPT-6 Luna`:** Across a full 3-tier `low` / `medium` / `high` sweep (`106` games total, `100%` completion), `low` (`428`, `$0.06/g`) and `medium` (`423`, `$0.12/g`, `61.5%` draw rate) tie statistically while `high` (`544 [353, 735]`, `$0.19/g`) unlocks the full `+116` Elo lift and beats `medium` `4.0–2.0` H2H.

### 2. `#518` Standard Chess vs. Chess960 Opening-Book Gap (32 paired control games, Stockfish depth-14)
Eight core models played paired games from Standard Chess (`#518`) and shuffled Chess960 starts against identical fixed-node Fairy-Stockfish anchors under Protocol v3. Splitting Stockfish 19 depth-14 move error into **Opening (plies 1–16)** vs. **Middlegame/Endgame (plies 17+)** isolates opening-book memorization directly:

| Model | #518 Open Med. CPL | 960 Open Med. CPL | 960 / #518 | #518 Open WPL | 960 Open WPL | Midgame CPL (#518 → 960) |
|---|---:|---:|---:|---:|---:|---:|
| **Claude Opus 5.5 (low)** | 1.5 cp | **11.0 cp** | 7.3× | 0.042 | 0.040 | 33 → 11 cp |
| **Claude Sonnet 5.5 (low)** | 11.5 cp | **61.5 cp** | 5.3× | 0.047 | 0.091 | 24 → 45 cp |
| **Claude Haiku 5.5 (high)** | 7.5 cp | **72.0 cp** | 9.6× | 0.086 | 0.092 | 25 → 50 cp |
| **Claude Haiku 5.5 (low)** | 50.0 cp | **110.0 cp** | 2.2× | 0.083 | 0.131 | 168 → 101 cp |
| **GPT-6 Luna (high)** | 15.5 cp | **91.0 cp** | 5.9× | 0.178 | 0.116 | 72 → 40 cp |
| **GPT-6 Luna (medium)** | 9.5 cp | **118.5 cp** | 12.5× | 0.072 | 0.131 | 31 → 76 cp |
| **GPT-6 Luna (low)** | 22.0 cp | **117.5 cp** | 5.3× | 0.047 | 0.144 | 37 → 73 cp |
| **GPT-OSS 120B (medium)** | 56.5 cp | **67.5 cp** | 1.2× | 0.123 | 0.104 | 43 → 83 cp |
| **Aggregate (8 paired models)** | **21.8 cp** | **81.5 cp** | **3.7×** | **0.085** | **0.106** | **54.1 → 61.4 cp** |

- **8 out of 8 models (100%, exact two-sided sign test `p = 0.0078`)** play standard-chess openings `1.2×–12.5×` closer to engine theory than Chess960 (`21.8 cp` vs. `81.5 cp` aggregate opening median CPL), whereas middlegame/endgame error (`plies 17+`) converges closely (`54.1 cp` vs. `61.4 cp`).

### 3. Within-Model 3×4 Factorial Harness Study (72 paired games, Stockfish depth-14 WPL)
Four models (`Claude Sonnet 5.5 (low)`, `Claude Haiku 5.5 (low)`, `GPT-6 Luna (low)`, `GPT-OSS 120B`) played identical Chess960 starts (`#0, #240, #600`), colors, and fixed-node opponent (`FSF-Elo800-10000n`) across three harnesses:

| Protocol | Description | Games | Score | Comp. | 1st-Try Legal | Turns/Ply | Mean WPL | Med. CPL | Parse Err |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `v2_3tool` | Unbordered board · 3-tool loop | 24 | 75.0% | 100% | 98.63% | 2.21 | 0.0806 | 75.2 cp | 2 |
| `v3_direct` | Bordered 2D board + legal moves · 1-turn JSON | 24 | 70.8% | 100% | **99.46%** | **1.01** | 0.0954 | **50.2 cp** | **0** |
| `v3_direct_cot` | `v3_direct` + 1–2 sentence `plan` field | 24 | 75.0% | 100% | 98.96% | **1.01** | 0.0897 | 71.8 cp | 9 |

- **`v3_direct` vs `v2_3tool`** (`n = 24` matched games): cuts turns/ply by **2.2×** (`-1.21`, 95% CI `[-1.39, -1.05]`, exact sign test `p < 10⁻⁶`, 24/24 paired games strictly faster), eliminates parse errors (`0` vs `2`), and drops median CPL (`75.2 → 50.2 cp`), with statistically indistinguishable game score (`-4.2 pp`, `p = 1.0`) and mean WPL (`+0.0148`, `p = 0.54`).
- **`v3_direct_cot` vs `v3_direct`** (`n = 24` matched games): no statistically significant strength lift on already-reasoning models (`+4.2 pp`, `p = 0.69`; WPL `-0.0057`, `p = 0.84`), while adding 9 recoverable JSON-plan parse failures on `Sonnet 5.5`.

## Layout

- `baml_src/` — benchmark implementation in BAML v1:
  - `ns_game` — persistent JSON-lines bridge client (`ChessBridge`), `Player` interface, v2 & v3 game loops, full `on_event` token/error telemetry
  - `ns_agents` — `DialogAction` (v2) & `DirectMove`/`DirectMoveWithPlan` (v3) schemas, unified OpenAI-compatible `gateway_client`
  - `ns_eval` — 41-position stratified suite, Davidson-BT + color-advantage + full-Hessian + anchor-SE Elo solver, fixed-node calibration (`run_calibration`), Swiss (`run_swiss_v3`), and within-model factorial (`run_factorial`)
  - `ns_leaderboard` — dataset verification (`verify_dataset`) and static export (`export_leaderboard`)
- `bridge/` — persistent `python-chess` + Stockfish / Fairy-Stockfish stdio bridge (`Threads=1, Hash=64`, [protocol](bridge/protocol.md))
- `scripts/analyze_study.py` — Stockfish 19 depth-14 WPL/CPL audit, `#518` vs. Chess960 opening-gap analysis (`--opening-gap`), and paired bootstrap / exact sign tests
- `results/` — immutable game logs and derived exports (449 verified games, 34,194 legal Chess960 plies):
  - `results/games_v3/` — 243 Protocol v3 games (`211` Chess960 + `32` `#518` control; `results/games_v3.jsonl`) + `results/opening_gap.json`
  - `results/factorial/` — 72 paired within-model factorial games + `summary.json` + depth-14 `wpl_audit.json`
  - `results/calibration/` — 560 fixed-node `10,000n` anchor calibration games (`anchors_10000n.json`) + legacy `100ms` calibration (`anchors.json`)
  - `results/games/` — 134 legacy Protocol v2 archive games (`results/games.jsonl`)
- `leaderboard/` — static editorial dashboard (`index.html`, `data.json`, `data.js`)

## Setup & Reproduce

```bash
brew install baml stockfish fairy-stockfish
python3 -m venv bridge/.venv && bridge/.venv/bin/pip install chess==1.11.2
baml check && baml test   # 26 offline unit + bridge + Davidson-BT tests

# Calibrate fixed-node 10,000-node Chess960 anchor ladder (zero API cost)
baml run eval.run_calibration -- --positions_csv "0,48,97,145,194,242,291,339,388,436,485,560,608,656,704,752,800,848,896,959" --concurrency 8 --nodes 10000

# Run Protocol v3 Swiss tournament with fixed-node anchors
export CHESS960_GATEWAY_URL="https://openrouter.ai/api/v1"
export CHESS960_GATEWAY_KEY="..."
baml run eval.run_swiss_v3 -- --models_csv "anthropic/claude-sonnet-4.5,anthropic/claude-haiku-4.5" --rounds 4 --min_anchor_games 6 --anchor_nodes 10000

# Run paired within-model factorial study & depth-14 WPL audit
baml run eval.run_factorial -- --models_csv "anthropic/claude-sonnet-4.5,anthropic/claude-haiku-4.5" --positions_csv "0,240,600" --anchor_elos_csv "800" --anchor_nodes 10000
bridge/.venv/bin/python scripts/analyze_study.py --wpl-depth 14 --workers 6

# Verify 100% Chess960 legality across all v2, v3, and factorial logs & rebuild leaderboard
baml run leaderboard.verify_dataset
baml run leaderboard.export_leaderboard
```
