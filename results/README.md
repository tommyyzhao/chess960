# Chess960 LLM Benchmark Dataset

This directory is the canonical, git-tracked scientific dataset for the **Chess960 LLM Leaderboard**. Every completed v2 match is committed as an immutable JSON record so the repository itself is a reproducible, diffable, auditable database.

## Layout

| Path | Role |
|---|---|
| `games/game_<pos>_<white>_vs_<black>.json` | Canonical source of truth: one immutable v2 `GameLog` JSON file per match (including full moves, per-ply 3-action dialog trace, token usage, latency, castling diagnostics, and Fischerandom PGN). |
| `games.jsonl` | Derived deterministic newline-delimited JSON of all canonical games (sorted by `position_id`, `white_name`, `black_name`). Ready for DuckDB, pandas, `jq`, or Hugging Face `datasets`. |
| `plies.jsonl` | Derived flat ply-level NDJSON table (1 row per ply with player, UCI/SAN, castling flag & diagnostics, dialog turn/mistake counts, tokens, latency) for direct regression/EDA. |
| `manifest.json` | Derived dataset manifest: schema version, generation timestamp, game count, covered positions, model roster, and per-file metadata. |
| `positions.json` | The fixed 41-position stratified Chess960 evaluation suite (40 balanced Scharnagl positions + `#518` standard-chess control) with back ranks and Shredder-FENs. |
| `calibration/anchors.json` | Empirically calibrated 9-rung Chess960 anchor ladder (`Random`, `FSF-600..1500`, `Stockfish-1320/1600`) fitted via Anchored Bradley-Terry over 176 committed games in `calibration/games/` (CCRL reference pin: `Stockfish-Elo1320-100ms = 1320`). |
| `archive_v1/` | Historical pre-v2 prototype logs retained for provenance only; excluded from canonical exports and Elo calculations. |

## Schema (`schema_version = 2`)

Each game record in `games/*.json` (and each line of `games.jsonl`) contains:

- **Identity & provenance:** `schema_version`, `timestamp_utc`, `position_id` (`0..959`, `#518` = standard chess control), `start_fen`, `final_fen` (canonical Shredder-FEN), `python_chess_version`, `stockfish_name`.
- **Players & outcome:** `white_name`, `black_name`, `white_kind`, `black_kind` (`"random" | "engine" | "llm"`), `winner` (`"white" | "black" | "draw"`), `reason`, `forfeited_by` (`"white" | "black" | null`), `plies_played`, `duration_ms`, `pgn` (`[Variant "Fischerandom"]`).
- **Aggregated counters:** `*_dialog_turns`, `*_mistakes`, `*_castling_attempts`, `*_castling_successes`, `*_input_tokens`, `*_output_tokens`, `*_reasoning_tokens`.
- **Per-ply log (`plies[]`):** `ply`, `side`, `uci` (Chess960 UCI), `san`, `fen_after`, `is_castling`, `dialog_turns`, `mistakes`, `get_board_count`, `get_legal_count`, `castling_mistakes[]`, token/latency metrics, and `dialog[]` (every `get_current_board` / `get_legal_moves` / `make_move` / `parse_error` turn).

## Quick Queries

```bash
# Query with DuckDB directly over the git-tracked JSONL export:
duckdb -c "SELECT white_name, black_name, position_id, winner, reason, plies_played FROM read_json_auto('results/games.jsonl')"

# Rebuild derived dataset artifacts and static leaderboard from results/games/:
baml run leaderboard.export_leaderboard
```
