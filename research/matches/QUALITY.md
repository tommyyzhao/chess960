# Move quality by game window

Stockfish depth 12 expected-score loss in percentage points per played move, averaged within each game and then across games with a move in that window. Parentheses give contributing games. Lower is better.

| Service | Moves 1–4 | 5–8 | 9–20 | 21+ |
|---|---:|---:|---:|---:|
| GPT-6.3 Astra | 8.70 (22) | 8.19 (22) | 3.62 (22) | 1.10 (21) |
| GPT-6.2 Astra | 10.30 (22) | 9.63 (22) | 4.74 (22) | 1.61 (14) |
| GPT-6.2 Sol | 14.22 (22) | 5.37 (22) | 8.62 (22) | 1.69 (18) |
| Opus 5.5 | 10.97 (22) | 9.93 (22) | 13.63 (21) | 3.85 (15) |

These are post hoc time windows, independent of material or theoretical game phase. Later windows select longer games. A lost position has little remaining expected score to lose. Opponents vary by design. A forfeit with no move has no engine score and still counts as a match loss.

Each isolated before and after position receives a fresh single-line search. Take the drop in expected score from the mover’s perspective, clipping negative drops to zero. Repetition history is absent from the FEN. This diagnostic is separate from the opening census, which used a joint search of all legal moves. Game results come from full-history replay.

See [move evaluations](moves.csv) for both sides and [match outcomes](RESULTS.md) for ratings.
