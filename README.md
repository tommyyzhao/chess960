# Chess960 LLM Leaderboard

A ground-up rewrite of [llm_chess](https://github.com/maxim-saplin/llm_chess)
in [BAML v1](https://github.com/boundaryml/baml) (pinned to `0.26.0`), native to
**Chess960** (Fischer Random) instead of standard chess. LLMs play through the
original's faithful 3-action dialog — `get_current_board` / `get_legal_moves` /
`make_move` (discriminated JSON actions, 10 dialog turns and 3 mistakes per ply)
— from a stratified 40-position Chess960 suite plus position **#518 (standard
chess)** as a memorization-gap control, as both colors, against Random
(durability) and Stockfish in `UCI_Chess960` mode (Elo anchor).

Design and research: see [PLAN.md](PLAN.md).

## Layout

- `baml_src/` — the whole benchmark in BAML (namespaces = folders):
  - `ns_game` — persistent JSON-lines bridge client (`ChessBridge`), `Player` interface (`RandomPlayer`, `EnginePlayer`, `LlmPlayer`), game loop, frozen v2 `GameLog` schema
  - `ns_agents` — discriminated `DialogAction` protocol, `DialogTurn`, unified OpenAI-compatible `gateway_client`, deterministic `random_uci`
  - `ns_eval` — stratified 41-position suite, MLE Elo + Fisher 95% CI, resumable & semaphore-bounded `run_llm_suite`
  - `ns_leaderboard` — static export (`leaderboard/index.html`, `data.json`, `data.js`)
- `bridge/` — the only non-BAML code: persistent python-chess/Stockfish stdio bridge ([protocol](bridge/protocol.md))
- `results/` — repo-native scientific dataset ([dataset card](results/README.md)):
  - `results/games/*.json` — canonical immutable v2 game logs (one file per game)
  - `results/games.jsonl`, `results/manifest.json`, `results/positions.json` — derived queryable exports
  - `results/archive_v1/` — historical pre-v2 logs kept for provenance only
- `leaderboard/` — minimalist static + live-served dashboard (`index.html`, `data.json`, `data.js`)

## Setup

```bash
brew install baml stockfish fairy-stockfish
python3 -m venv bridge/.venv && bridge/.venv/bin/pip install chess==1.11.2
baml check && baml test   # bridge + castling + repetition + dialog + Bradley-Terry tests (no LLM key needed)
```

LLM games use any OpenAI-compatible chat-completions endpoint via
`openai.GenericClient` (non-streaming, retries, 180s timeout,
`max_tokens = 16384`). Export `CHESS960_GATEWAY_KEY` before running LLM games
and set `CHESS960_GATEWAY_URL` to your API endpoint (defaults to
`https://openrouter.ai/api/v1`). Model arguments include the reasoning/thinking
level in the model name so each effort setting receives its own independent
Chess960 Elo rating.

## Run

```bash
# Demo: Random vs Stockfish-960 Level 0 from position #518 (or any 0..959)
baml run main
baml run main -- --position_id 0

# Calibrate the Chess960 open-source anchor ladder (Random + Fairy-Stockfish 600..1500 + Stockfish 1320/1600)
baml run eval.run_calibration -- --positions_csv "0,97,194,291,388,518,679,873" --concurrency 8

# Recommended: Swiss LLM-vs-LLM-first league with sparse bot anchoring (~80-100% LLM-vs-LLM tokens):
baml run eval.run_swiss -- --models_csv "mistral/mistral-large-4(low),mistral/zai-glm-5-3-flash(low),mistral/zai-glm-5-3-flash(high),mistral/deepseek-v4-1-flash-1017" --rounds 3 --positions_csv "518,0,97,194" --min_anchor_games 2 --concurrency 4

# Full round-robin arena (defaults to sparse FSF-900 anchor + H2H):
baml run eval.run_arena -- --models_csv "kr/amazon-ergo,mistral/mistral-medium-3.5" --positions_csv "518,0,97,194" --concurrency 4

# Audit 100% Chess960 legality across all saved games and rebuild leaderboard/ + results/*.jsonl
baml run leaderboard.verify_dataset
baml run leaderboard.export_leaderboard

# Start the pure-BAML minimalist localhost dashboard (auto-refreshes from results/games/)
baml run leaderboard.serve
# -> open http://127.0.0.1:8765/#leaderboard
```

You can also open `leaderboard/index.html` directly from disk (`file://`) or
serve `leaderboard/` statically on GitHub Pages. Elo shown is **Chess960 Elo** anchored to provisional
Stockfish-960 levels and is **not** comparable to standard-chess Elo; calibration
runs are the next step (PLAN.md Phase 3).

Budgets: 100 moves/game (200 plies), 10 dialog turns/ply, 3 mistakes/ply.
Canonical FEN is Shredder-FEN; castling moves use Chess960 UCI encoding
(king captures its own rook, e.g. `e1h1`).
