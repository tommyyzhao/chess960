# Historical game data

Source logs are immutable. Derived JSONL exports support the public replay interface.

| Directory | Games | Intended use |
|---|---:|---|
| `games_v3/` | 931 | 899 shuffled and 32 orthodox games, schema 3 |
| `games/` | 134 | Legacy three-action interface |
| `factorial/` | 72 | Three protocols over matched model, color, start and opponent cells |
| `calibration/games_10000n/` | 1,320 | Internal anchor calibration across 20 starts, including time-limited opponents |
| `calibration/games/` | 176 | Earlier time-based calibration, outside the research audit |
| `archive_v1/` | — | Prototype material, excluded |

The v3 file count, initial positions, game hashes and protocol exceptions are checked by [the offline audit](../research/audit.py). The leaderboard covers 37 actual starting arrangements including #518. The 41 declared suite positions describe intended coverage. The complete opening study is separate.

The original `opening_gap.json` and `factorial/summary.json` are archived exploratory snapshots. Their tests do not establish independence of configurations or starts. Use the matched opening analysis (`research/output/summary.json`, kept off-repo) and [protocol](../research/PROTOCOL.md) for current interpretations. A diagnostic re-run of `scripts/analyze_study.py` writes new, separately named outputs to avoid changing those snapshots.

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
