# Chess960 LLM Leaderboard — Ground-Up Rewrite in BAML

Status: FINALIZED PLAN (pending go-ahead to build) · 2026-12-03
Target: ground-up Chess960 LLM benchmark in BAML v1.

## Decisions locked in interview (2026-12-03)

| Decision | Choice |
|---|---|
| BAML scope | **BAML-native core + thin chess bridge** — BAML v1 program owns everything except chess rules/engine, which sit behind one small tested bridge |
| Move protocol | **Faithful 3-action dialog** — `get_current_board` / `get_legal_moves` / `make_move`, multi-turn per ply, comparable to Maxim's leaderboard |
| Eval design | **Paired position suite + engine Elo ladder** — same seeded Chess960 positions for every model, both colors, vs Random and graded Stockfish-960 |

---

## 1. What the original does (research summary)

Source: [maxim-saplin/llm_chess](https://github.com/maxim-saplin/llm_chess) + [NeurIPS FoRLM 2025 paper (arXiv:2512.01992)](https://arxiv.org/abs/2512.01992) + [live leaderboard](https://maxim-saplin.github.io/llm_chess/).

**Architecture (Python + AG2/AutoGen):**
- `llm_chess.py` — global mutable `chess.Board()` (python-chess), game config as module globals (`max_game_moves=200`, `max_llm_turns=10`, `max_failed_attempts=3`), three string actions executed by an `AutoReplyAgent`.
- `custom_agents.py` — `GameAgent(ConversableAgent)` with hand-rolled API retry/backoff; `AutoReplyAgent.generate_reply` parses the LLM's free text with regex (`make_move ([a-zA-Z0-9]{4,5})`) and substring matching; think-tag stripping via `DEFAULT_REMOVE_TEXT_REGEX`.
- `utils.py` — provider config plumbing (`.env` `_W`/`_B` suffixes, Azure/OpenAI/Anthropic/Google/local via AG2), reasoning-effort normalization per provider.
- Opponents: Random player (chaos baseline), Stockfish, Komodo Dragon (levels 1–25 as Elo anchor). LLM plays Black by default.
- Rules: checkmate/stalemate/material/repetition/75-move/max-moves → win/draw; >3 dialog mistakes or max turns → LLM loss (`termination_reasons.py`).
- Metrics: Elo (1D MLE over aggregated opponent blocks, ±95% CI), win/draw/loss, **Game Duration %** (instruction-following durability), tokens/move, cost/game, material, wrong moves/actions. Leaderboard: static site in `docs/` fed by `data.js`/JSON aggregates.
- Scale proof: 50+ models ranked; 2024 models failed on illegal moves, 2025 reasoning models saturated Random, forcing the Dragon Elo ladder.

**Keep (first principles):** agentic multi-turn evaluation, Random as durability baseline, engine-anchored Elo, duration-as-instruction-following metric, full game logs as dataset, static leaderboard.

**Discard:** global mutable state, regex-parsed free-text protocol, AG2 dependency, config-by-editing-Python-constants (`run_multiple_games.py`), standard-chess-only `chess.Board()`, Komodo Dragon (commercial binary; Stockfish covers anchoring openly).

## 2. Why Chess960 is the scientifically interesting fork

- Standard chess is contaminated: openings and famous positions are in pretraining data, so "reasoning" is partly recall. Chess960's 960 starts (Scharnagl numbering 0–959; **#518 = standard chess**, kept as a control) force reasoning from the board state alone.
- It stresses exactly what the original measures — spatial reasoning + protocol adherence — with castling as the sharp edge: generalized castling (king/rook land on g/f or c/d files regardless of start), X-FEN castling rights (rook file letters, e.g. `HAha`) vs Shredder-FEN, and UCI-960 move encoding (castling = king captures own rook, e.g. `e1h1`; requires `UCI_Chess960` on the engine).
- Positioning: Maxim owns standard chess; this project is the variant-native sibling — same protocol family, incomparable-but-parallel Elo (960 Elo must never be marketed as comparable to standard Elo).

## 3. Why BAML v1, and what "entirely in BAML" means here

The linked repo [boundaryml/baml](https://github.com/boundaryml/baml) (branch `canary`) is **BAML v1: a full programming language for agents** — TypeScript-like syntax, sound runtime types (no `any`, no unchecked casts), typed errors, green threads (`spawn`/`await`), filesystem namespaces, native LLM functions, built-in tests/evals, `baml run|describe|test`. The `docs.boundaryml.com` site still documents the **v0 prompt DSL** (`baml_src` → generated `baml_client`); this project targets v1 and treats the installed toolchain (`brew install baml`, `baml agent install`) as the source of truth, per the [quickstart](https://boundaryml.com/quickstart).

**Boundary:** BAML owns match orchestration, the dialog loop, LLM calls, validation, retries, scoring, Elo, persistence, and leaderboard export. Chess legality is delegated to a thin bridge because (a) correct 960 move generation/castling is a solved, heavily-tested problem, (b) BAML v1 is pre-1.0 with a small stdlib and no UCI engine — hand-rolling rules there would put the benchmark's correctness at risk, and (c) Stockfish is needed as the Elo anchor anyway.

## 4. Target architecture

```
chess960/
  baml.toml / toolchain pin
  src/
    main.baml            # CLI entry: baml run main -- --suite ... --model ...
    game/
      types.baml         # PositionId(0..959), GameState, Move(UCI), Action, TerminationReason
      fen.baml           # X-FEN/Shredder-FEN parse+serialize, 960 start-position table/gen
      dialog.baml        # 3-action loop: turn budget, mistake budget, board rendering modes
    agents/
      llm_player.baml    # AI function: dialog turn -> typed Action
      random_player.baml # uniform legal-move baseline
      engine_player.baml # via bridge
    eval/
      suite.baml         # paired position suite definition + seeding
      elo.baml           # MLE Elo + CI (port of original method)
      metrics.baml       # duration, wrong moves/actions, tokens, cost, material, CPL
    leaderboard/
      export.baml        # aggregate JSON/data.js + static site generation
  bridge/
    chess_bridge.*       # ONLY non-BAML code: long-lived Stockfish (UCI_Chess960)
                         # + reference move-gen (python-chess chess960=True or equiv.)
    protocol.md          # stdio/JSON contract, versioned
  tests/                 # baml test: golden FENs, castling cases, perft checks vs bridge
  results/               # per-game logs (JSON), aggregates — the publishable dataset
```

**Core types (sketch):**
- `PositionId = int (0..959)` with `start_fen(id) -> Fen`; suite = fixed list + `#518`.
- `Action = GetCurrentBoard | GetLegalMoves | MakeMove { uci: string }` — an LLM dialog turn returns this typed union from a BAML AI function; no regex parsing anywhere. Illegal `MakeMove` → typed error fed back as the next dialog message, counts toward the 3-mistake budget (original semantics preserved).
- `GameState` is an immutable value threaded through the loop (no globals); board rendering modes (`FEN_ONLY | UNICODE_ONLY | UNICODE_WITH_PGN`) preserved as an ablation axis.
- `TerminationReason` mirrors the original enum, extended with `CASTLING_*` diagnostics only in logs, not outcomes.

**Chess960 specifics the bridge must get right:**
- Start generation: bishops on opposite colors, king between rooks, Black mirrors White; validated against the known table (e.g. #0 `BBQNNRKR`, #959 `RKRNNQBB`).
- Castling: final squares standard (Kg1/Rf1, Kc1/Rd1 for White; mirrored for Black); path-clearance rules excluding the castling pair; rights tracked by rook file.
- Encodings: X-FEN internally; Shredder-FEN at the engine boundary if needed; PGN export with `[Variant "Fischerandom"] [SetUp "1"] [FEN "..."]`.
- Engine: Stockfish with `setoption name UCI_Chess960 value true`, skill-level ladder calibrated *in 960* (engine strength differs from standard).

**Variant extensibility (designed, not built):** opponents and start-position providers sit behind interfaces (`StartProvider`, `Opponent`); a future variant (e.g. Crazyhouse) adds a provider + bridge rules flag without touching the dialog/eval core. Only Chess960 ships in v1.

## 5. Evaluation protocol

- **Suite:** 40 paired starting positions — stratified sample across the 960 (fixed seed, published list) + #518 control. Every model plays every position **as both colors**.
- **Opponents:** (1) Random — durability track (completion %, wrong-action rate); (2) Stockfish-960 ladder (e.g. levels calibrated to ~400 Elo steps) — Elo anchor track via the original's 1D MLE with CIs.
- **Game rules:** max 200 moves, 10 dialog turns/ply, 3 mistakes → loss; draws by stalemate/material/repetition/75-move/max-moves. Identical budgets to the original for comparability of the *protocol* metrics.
- **Metrics per model:** Elo ±CI, W/D/L, Game Duration %, illegal-move & wrong-action rates, tokens/move, cost/game, average centipawn loss (Stockfish eval, 960 mode), castling success rate (960-specific diagnostic).
- **Cost control:** paired suite × 2 colors × 2 opponent tiers is the main cost driver; runner supports `--limit`, per-model budgets, and resumable runs (completed games are never re-billed). Reasoning-effort/thinking settings are per-model config, recorded in run metadata.
- **Reproducibility:** every game log stores position ID, full dialog, model+provider+params, bridge/engine versions, BAML toolchain version, timestamps, token/cost accounting. Aggregates are derived, never hand-edited.

## 6. Build plan (phases, each independently shippable)

0. **Spikes (de-risk first):** install/pin BAML toolchain; verify stdlib can drive the bridge (subprocess/stdio or HTTP — whichever v1 supports cleanly); Stockfish 960 smoke test; typed `Action` AI function against one cheap model. *Exit:* one legal 960 move played end-to-end.
1. **Chess bridge + game core:** bridge protocol, X-FEN, 960 starts, castling test battery (golden FENs + perft vs reference). *Exit:* `baml test` green on rules-facing tests.
2. **Dialog runner vs Random:** faithful 3-action loop, logging, single-game CLI. *Exit:* one full game vs Random with a real model; log schema frozen.
3. **Engine ladder + Elo:** Stockfish-960 calibration runs, MLE Elo, batch runner with resume/budgets. *Exit:* 3 models × suite subset ranked with CIs.
4. **Leaderboard:** static export (GitHub Pages-ready, same spirit as `docs/`), position-suite page, per-game replay data. *Exit:* published board from real runs.
5. **Scale + write-up:** full model sweep, ablations (board representation; #518 vs 960 delta as the "memorization gap" headline), dataset release. 

## 7. Risks & mitigations

| Risk | Mitigation |
|---|---|
| BAML v1 pre-1.0 churn | Pin toolchain version in repo; `baml describe`-driven development; keep BAML surface small and typed |
| Bridge is the only non-BAML code — scope creep | Single versioned stdio/JSON protocol; bridge does legality + engine only, zero benchmark logic |
| 960 castling/FEN dialects (X-FEN vs Shredder vs UCI-960) | Golden-test all three encodings; #518 must behave exactly like standard chess |
| API cost blow-up | Paired-suite sizing, resumable runner, per-model budgets, Random track first (cheap signal) |
| Elo misread as standard-chess Elo | Leaderboard labels 960 Elo explicitly; #518 control column shows the delta honestly |

## 8. Open items (non-blocking, decide during Phase 0–1)

- Model roster & provider keys for first sweep (suggest: 6–8 models spanning reasoning/non-reasoning).
- Public hosting: GitHub Pages from this repo (like Maxim's) assumed.
- License: match original (check `LICENSE` in llm_chess) or MIT — confirm before first public push.

## 9. Sources

- [llm_chess repo](https://github.com/maxim-saplin/llm_chess) · [leaderboard](https://maxim-saplin.github.io/llm_chess/) · [paper](https://arxiv.org/abs/2512.01992)
- [BAML repo (canary)](https://github.com/boundaryml/baml) · [quickstart](https://boundaryml.com/quickstart) · [explore](https://boundaryml.com/explore) · [v0 docs (legacy)](https://docs.boundaryml.com/home)
- Chess960: [Wikipedia](https://en.wikipedia.org/wiki/Chess960) · [python-chess variants](https://python-chess.readthedocs.io/en/stable/variant.html) (`chess960=True`, `set_chess960_pos`)
