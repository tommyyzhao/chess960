# FischerBench full-game pilot

76 complete Chess960 games across 9 starts (47, 100, 422, 477, 483, 535, 592, 861, 894). Each match swaps colors on the same board. Results are wins, draws and losses from the named player’s perspective. Ratings use this pilot alone and the leaderboard’s fixed engine calibration.

| Service | Games | All | vs engines | vs models | Forfeits by service | Provisional Elo (95% interval) |
|---|---:|---:|---:|---:|---:|---:|
| GPT-6.3 Astra | 22 | 14–6–2 | 9–5–2 | 5–1–0 | 0 | 1,845 (1,600–2,089) |
| GPT-6.2 Astra | 22 | 10–2–10 | 7–1–8 | 3–1–2 | 0 | 1,289 (1,075–1,503) |
| GPT-6.2 Sol | 22 | 8–8–6 | 6–6–4 | 2–2–2 | 0 | 1,263 (1,061–1,464) |
| Opus 5.5 | 22 | 0–1–21 | 0–1–15 | 0–0–6 | 8 | 14 (-677–704) |

## Matchups

| Opponent | GPT-6.3 Astra | GPT-6.2 Astra | GPT-6.2 Sol | Opus 5.5 |
|---|---:|---:|---:|---:|
| GPT-6.3 Astra | — | 0–0–2 | 0–1–1 | 0–0–2 |
| GPT-6.2 Astra | 2–0–0 | — | 0–1–1 | 0–0–2 |
| GPT-6.2 Sol | 1–1–0 | 1–1–0 | — | 0–0–2 |
| Opus 5.5 | 2–0–0 | 2–0–0 | 2–0–0 | — |
| Stockfish-Elo1320-10000n | 3–2–1 | 4–0–2 | 1–3–4 | 0–1–1 |
| Stockfish-Elo1600-10000n | 6–3–1 | 0–1–3 | — | — |
| FSF-Elo1200-10000n | — | 1–0–3 | 5–3–0 | 0–0–2 |
| FSF-Elo900-10000n | — | 2–0–0 | — | 0–0–12 |

The six direct pairings share a single starting position. Adaptive engine schedules can differ between players. Raw scores alone do not adjust for opponent strength. Stockfish 1320 pins this internal scale. The Stockfish 1600 configuration uses its calibrated value, as do both Fairy-Stockfish settings.

## Sensitivity

| Service | All games | Excluding forfeits | Excluding forfeits and caps | Engine games only |
|---|---:|---:|---:|---:|
| GPT-6.3 Astra | 1,845 (1,600–2,089) | 1,846 (1,601–2,090) | 1,901 (1,640–2,163) | 1,845 (1,591–2,100) |
| GPT-6.2 Astra | 1,289 (1,075–1,503) | 1,291 (1,077–1,505) | 1,291 (1,079–1,502) | 1,269 (1,038–1,500) |
| GPT-6.2 Sol | 1,263 (1,061–1,464) | 1,265 (1,063–1,466) | 1,242 (1,043–1,442) | 1,270 (1,055–1,485) |
| Opus 5.5 | 14 (-677–704) | 243 (-435–922) | 276 (-391–943) | 75 (-608–758) |

A cap is a draw after 200 plies. Omitting these games or forfeits can select for easier or shorter play. The [ending analysis](ENDINGS.md) checks the last board of each affected game without changing any outcomes.

### Refit after removing one start

Each row removes every game on that board while retaining the opponents actually scheduled on other boards. Omitting #535 removes the entire head-to-head round. These are sensitivity checks, and the extrema are not confidence bounds.

| Omitted start | GPT-6.3 Astra | GPT-6.2 Astra | GPT-6.2 Sol | Opus 5.5 |
|---|---:|---:|---:|---:|
| #47 | 1,804 | 1,277 | 1,280 | 115 |
| #100 | 1,920 | 1,321 | 1,297 | 43 |
| #422 | 1,777 | 1,250 | 1,244 | 44 |
| #477 | 1,876 | 1,359 | 1,229 | 37 |
| #483 | 1,861 | 1,210 | 1,277 | Unrated |
| #535 | 1,845 | 1,269 | 1,270 | 75 |
| #592 | 1,827 | 1,315 | 1,259 | 41 |
| #861 | 1,922 | 1,201 | 1,210 | 12 |
| #894 | 1,792 | 1,392 | 1,300 | 50 |

Model-based intervals allow for engine calibration uncertainty. They omit variation across starts, repeated opponents, adaptive scheduling and changes in upstream services. A player may have no finite estimate after removing games. All estimates are exploratory and specific to these settings. They do not measure human playing strength.

## Usage

| Service | Requested effort | Calls | Token-limit finishes | USD equivalent |
|---|---|---:|---:|---:|
| GPT-6.3 Astra | low | 975 | 0 | 16.640 |
| GPT-6.2 Astra | low | 691 | 0 | 11.911 |
| GPT-6.2 Sol | low | 1011 | 0 | 23.159 |
| Opus 5.5 | none | 859 | 127 | 13.893 |

The 3,536 responses used $65.6036 of the $74.75 reference allowance. The calculation uses $8/$40 per million input/output tokens for both Astra endpoints and as a proxy for Sol, and $4/$20 for Opus. Usage is an estimate, independent of invoicing. Token limits can affect the ability to return a move within three attempts. The ledger distinguishes provider finish reasons from adjudicated forfeits.

The [schedule](PROTOCOL.md) was fixed locally for an exploratory pilot. See [games](games.csv), [PGNs](games.pgn), [ratings](results.json), [move quality](QUALITY.md) and [sanitized game logs](games.json). All results are local. The historical leaderboard and sealed opening experiment remain separate.
