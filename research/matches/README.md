# FischerBench full games · 13 December 2026 UTC

> **Superseded (13 Dec 2026).** This v1 cohort is not a valid measure of strength. (1) Only Opus was held to the 512-token cap. 127 of its 859 replies were cut off, which caused all eight of its forfeits. Codex routes ignored the cap. (2) Opus is labelled `(none)`, but it actually ran at low effort. Opus ran at temperature 0 and the GPT models at the provider default. The v2 runner (`arena.py`, `research/work/arena-v2`) uses low effort for every model, the provider-default temperature, and a 32,768-token ceiling. It also writes every raw request and reply to the private evidence archive.

[Match report](RESULTS.md) · [Replay all games](games.pgn) · [Game table](games.csv) · [Move quality](QUALITY.md) · [Forfeits and move caps](ENDINGS.md)

This exploratory run used the public leaderboard’s joint rating code on a separate cohort. It contains 64 engine games and 12 model pairings, 22 games per configuration. The final cohort covers nine shuffled starts with one pair per matchup on each scheduled board. The direct games all used #535. The pilot has no standard-chess controls and does not estimate a Chess960 penalty.

GPT-6.3 Astra finished first after each of the nine single-start exclusions. Removing the direct games leaves its rounded estimate at 1,845. The engine-only estimates of GPT-6.2 Astra and Sol differ by roughly one point. There is little basis here for ranking those two against one another.

The Opus configuration scored one draw and 21 losses. Eight were forfeits. At depth 20 Stockfish favored Opus at five of those eight positions, including three with a reported forced mate. Removing start #483, the source of its only draw, leaves no finite rating. Its numerical result is a poor guide to playing strength. The three GPT configurations requested low effort. Opus requested reasoning off. Of 859 Opus calls, 127 ended at the 512-token limit. The historical Opus games allowed 32,768 output tokens and used different boards and opponents. No historical outcomes entered this fit.

## Spending

The 3,536 metered replies used 65.603632 USD equivalent. Six HTTP 503 events were retried before any corresponding move was returned. Reported plan headroom stayed above 25%. Following the pilot, the launch script required at least 11.25 USD equivalent available before starting a further eight-game adaptive block. That buffer allowed for longer games and retries. The next block would have started with only 9.146368 remaining. The guard uses local reference rates, including a proxy for Sol. The journal is local to the collecting host. No account details or model explanations appear in the exports.

## Offline verification

From the project root with the research dependencies and the pinned BAML toolchain installed, run the following without a gateway.

```sh
research/.venv/bin/python research/matches/verify_matches.py
research/.venv/bin/python research/matches/test_arena.py
```

The first command replays every exported game and PGN, checks colors and token totals, refits the leaderboard estimator, and compares it to an independent numerical fit. The tests use a simulated gateway. To regenerate the additional engine diagnostics on the collecting host, run quality.py and endings.py with the research interpreter. The main report builder reads private logs under research/work/matches. The public leaderboard and prior research packages are unchanged. The same [rights review](../RIGHTS.md) applies to these local materials.
