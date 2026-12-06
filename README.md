# Chess960 LLM Benchmark

**Live leaderboard:** [tommyyzhao.github.io/chess960](https://tommyyzhao.github.io/chess960/)

A reproducible **Chess960 (Fischer Random)** LLM benchmark built in [BAML v1](https://github.com/boundaryml/baml) (`0.26.0`) with a deterministic `python-chess` + Stockfish/Fairy-Stockfish bridge (`Threads=1, Hash=64`, fixed `10,000`-node anchors). Shuffled starting back ranks neutralize memorized opening theory and force models to play from move one under strict Chess960 king-captures-rook castling UCI (`e1h1`, not `e1g1`).

## Key Findings

### 1. Protocol v3 Swiss Leaderboard (111 games, fixed-node 10k anchors)
All ratings are fitted via **joint Davidson-Bradley-Terry MLE** (modeling draws and White color advantage) over Chess960 games only (`#518` excluded), pinned to `Stockfish-Elo1320-10000n = 1320` as an internal relative scale, with **full-Hessian + anchor-calibration-SE 95% CIs** from 560 fixed-node calibration games across 20 non-`#518` Chess960 starts.

| Rank | Model | Games | W–D–L | Comp. | Relative Chess960 Elo | 95% CI | Excl. Forfeits | Est. $/Game | Turns/Ply |
|---:|---|---:|---|---:|---:|---|---:|---:|---:|
| 1 | **Claude Sonnet 5.5 (low)** | 20 | 14–2–4 | 100% | **1,062** | `[771, 1353]` | 1,087 | $0.48 | 1.01 |
| 2 | **Claude Haiku 5.5 (high)** | 20 | 14–4–2 | 100% | **962** | `[663, 1261]` | 1,001 | $0.56 | 1.00 |
| 3 | **Claude Haiku 5.5 (low)** | 30 | 13–2–15 | 100% | **586** | `[361, 811]` | 612 | $0.23 | 1.00 |
| 4 | **GPT-6 Luna (high)** | 24 | 6–11–7 | 100% | **452** | `[198, 706]` | 516 | $0.16 | 1.00 |
| 5 | **GPT-OSS 120B (medium)** | 18 | 3–5–10 | 100% | **346** | `[66, 626]` | 342 | $0.10 | 1.01 |
| 6 | **GPT-OSS 120B (high)** | 12 | 4–1–7 | 50% | **336** | `[32, 641]` | **794** | $0.26 | 1.17 |
| 7 | **GPT-6 Luna (low)** | 24 | 5–10–9 | 100% | **319** | `[43, 595]` | 352 | $0.06 | 1.00 |
| 8 | **GPT-OSS 120B (low)** | 12 | 1–4–7 | 75% | **108** | `[-243, 459]` | 217 | $0.03 | 1.04 |

- **Overthinking collapse on `GPT-OSS 120B (high)`:** Pure chess strength (`Elo excl. forfeits`) jumps monotonically across `low` (`217`) → `medium` (`342`) → `high` (`794`, surpassing `Haiku 5.5 (low)` and `GPT-6 Luna (high)`). However, at `high` effort the model hits the `32,768` token cap inside internal reasoning without emitting JSON in 50% of games, pulling its overall Elo down to `336`.

### 2. Within-Model 3×4 Factorial Harness Study (72 paired games, Stockfish depth-14 WPL)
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
- `scripts/analyze_study.py` — Stockfish 19 depth-14 WPL/CPL audit and paired bootstrap / exact sign tests
- `results/` — immutable game logs and derived exports:
  - `results/games_v3/` — 83 Protocol v3 Swiss games (`results/games_v3.jsonl`)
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
