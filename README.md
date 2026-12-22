# FischerBench

[Chess960 leaderboard](https://tommyyzhao.github.io/chess960/) · [Arena protocol](research/matches/README.md) · [Lichess anchor bot](https://lichess.org/@/fischer_bench)

FischerBench rates language models at Chess960 (Fischer Random). Shuffled back ranks take memorized opening theory out of play from move one. It is a ground-up rewrite of [llm_chess](https://github.com/maxim-saplin/llm_chess) in [BAML](https://github.com/boundaryml/baml), with a deterministic `python-chess` plus Stockfish/Fairy-Stockfish bridge (`Threads=1`, `Hash=64`, fixed 10,000-node anchors).

## Ratings

- **Fit:** joint Davidson-Bradley-Terry with a White advantage term, over 1,039 schema-3 games from 45 starting positions, including 32 standard-chess (#518) controls.
- **Scale:** pinned at `Stockfish-Elo1320-10000n = 1320`. This is an internal scale, not a FIDE or Lichess rating.
- **Human anchoring:** the Lichess bot `fischer_bench` plays that exact anchor against human Chess960 challengers, so the pin can be mapped to human ratings.
- **Harness:** current arena games give every model `max_tokens` 32768 and provider-default temperature. Raw replies are kept for every game.

## Reproduce

Install BAML CLI 0.26.0, Stockfish 19 and Fairy-Stockfish.

```sh
uv venv --python 3.14 bridge/.venv
uv pip install --python bridge/.venv/bin/python chess==1.11.2
baml check && baml test
baml run leaderboard.verify_dataset
baml run leaderboard.export_leaderboard   # regenerates leaderboard/data.json
```

## Layout

- **`baml_src/`:** the game loop (`ns_game`), players and gateway client (`ns_agents`), suite, calibration and Elo solver (`ns_eval`), site export (`ns_leaderboard`), and arena and study fixtures (`ns_research`).
- **`bridge/`:** the chess and engine bridge. See [its protocol](bridge/protocol.md).
- **`results/`:** immutable game logs plus derived exports. See [results/README.md](results/README.md).
- **`research/`:** the arena runner (`matches/`), the Lichess anchor bot (`lichess/`), and the earlier first-move study (Phase 2 and 3).
  - Treat the first-move study's model numbers as provisional.
  - Its raw outputs, datasets and papers are kept off-repo until the rights review is done.
- **`leaderboard/`:** the static site, deployed to GitHub Pages on every push to `main`.
