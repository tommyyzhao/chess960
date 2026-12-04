# Chess bridge protocol v2

The bridge (`bridge/chess_bridge.py`, python-chess + Stockfish) is the only
non-BAML code. BAML runs it as a persistent JSON-lines stdio subprocess via
`baml.sys.subprocess` (`chess_bridge.py serve`) so python-chess and Stockfish
stay warm for the duration of a game, and full move history (`moves[]`) is
replayed for accurate threefold/fivefold repetition detection and engine play.

Single-shot CLI invocation (`chess_bridge.py <cmd> ...`) remains available for
debugging and exits non-zero on error.

## Persistent mode (`serve`)

Request (one JSON object per line on stdin):

```json
{"cmd": "apply", "fen": "<start_shredder_fen>", "moves": ["e2e4", "e7e5"], "uci": "g1f3"}
```

Response (one JSON object per line on stdout):

```json
{"ok": true, "data": { ... }}
{"ok": false, "error": "ValueError: ..."}
```

| `cmd` | Parameters | `data` fields |
|---|---|---|
| `start` | `position_id` (0..959) | `position_id, back_rank` (White rank 1 uppercase), status fields, `legal_moves[]` |
| `legal` | `fen`, optional `moves[]` | `fen, moves[{uci, san, is_castling}]` |
| `apply` | `fen`, `uci`, optional `moves[]` | `ok:true, san, uci, is_castling, castling_diagnostic:null, ...status` or `ok:false, error, castling_diagnostic, legal_moves[]` |
| `status` | `fen`, optional `moves[]` | `fen, turn, legal_count, is_check/checkmate/stalemate/insufficient_material/threefold_repetition/fivefold_repetition/fifty_moves/seventyfive_moves/game_over, termination, result, material_*` |
| `board` | `fen`, optional `moves[]` | `fen, unicode` |
| `engine` | `fen`, optional `engine` (`"stockfish"` \| `"fairy-stockfish"`), `level`, `movetime_ms`, optional `uci_elo`, optional `nodes`, optional `moves[]` | `ok, uci, san, is_castling` |
| `perft` | `fen`, `depth`, optional `moves[]` | `nodes` |
| `pgn` | `fen`, `moves[]`, `white`, `black`, `result`, `event` | `pgn` (Fischerandom PGN with `[Variant "Fischerandom"] [SetUp "1"] [FEN "..."]`) |
| `version` | — | `protocol_version, python_chess_version, stockfish_name, fairy_stockfish_name` |

## Conventions

- Canonical FEN is **Shredder-FEN** (castling rights name rook files, e.g. `HAha`); input also accepts X-FEN.
- Moves are **Chess960 UCI** (castling = king captures its own rook, e.g. `e1h1`).
- `castling_diagnostic` classifies illegal castling attempts as `"standard_uci_castling"`, `"san_castling"`, `"illegal_castling"`, or `null`.
- Setup: `python3 -m venv bridge/.venv && bridge/.venv/bin/pip install chess==1.11.2`, plus Stockfish on `PATH` (`brew install stockfish`, override with `STOCKFISH_PATH`).
