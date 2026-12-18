# Four-service Chess960 replication

At low effort, GPT-6.3 Astra and GPT-6.2 Astra reduced loss relative to e4 by 1.68 and 1.70 points. With reasoning requested off, Sonnet 5.5 and Opus 5.5 did not improve on e4.

The baseline always plays e4. Loss is reported in Stockfish expected-score percentage points. Positive differences indicate more loss. Invalid first actions receive 100 points of loss. Each endpoint has one observation on all 959 shuffled starts. Position 518 is separate.

| Service | Effort requested | Invalid | Mean loss | vs e4 | vs e4, valid only | vs e4, depth 12 | vs ridge |
|---|---|---:|---:|---:|---:|---:|---:|
| Sonnet 5.5 | none | 0 | 3.92 | +0.02 | +0.02 | +0.06 | +1.27 |
| Opus 5.5 | none | 3 | 4.49 | +0.59 | +0.28 | +0.53 | +1.83 |
| GPT-6.3 Astra | low | 0 | 2.22 | -1.68 | -1.68 | -1.52 | -0.43 |
| GPT-6.2 Astra | low | 0 | 2.20 | -1.70 | -1.70 | -1.47 | -0.45 |

On the orthodox start (#518), all four services played e4. These observations are excluded from the shuffled means.

Both Astra services also improved on the fitted two-move policy. Their order reverses at depth 12. For Opus the gap to e4 shrinks from 0.59 to 0.28 points on the 956 valid positions.

## Replication checks

| Service | Confirmation vs e4 | Public vs e4 | Public 95% range | Valid triples | Disagreement |
|---|---:|---:|---:|---:|---:|
| Sonnet 5.5 | +0.16 | +0.09 | [-0.34, +0.71] | 128 | 6.77% |
| Opus 5.5 | +0.34 | +0.60 | [-0.22, +1.59] | 126 | 23.28% |
| GPT-6.3 Astra | -1.39 | -1.72 | [-2.45, -1.05] | 128 | 25.00% |
| GPT-6.2 Astra | -1.29 | -2.04 | [-2.83, -1.33] | 128 | 24.48% |

The confirmation subset consists of 128 starts from the first pass. The separate public subset averages three responses per start and resamples 128 intact triples 5,000 times. The intervals describe these observed generations. They do not estimate future endpoint drift. The fitted comparator learns from engine scores and uses the back rank to choose e4 or d4.

## Exploratory check of pawn choices

Would the same pawn moves work equally well on other boards? After unsealing, we computed the exact expected loss from randomly reassigning each service’s pawn moves among the starts where it played a pawn. This preserves every move count and holds other responses fixed. All first pawn advances are legal on every start. The denominator stays at 959. A positive gain means the observed assignments did better.

| Service | Pawn decisions | e4 count | Reassigned loss | Gain at depth 10 | Gain at depth 12 |
|---|---:|---:|---:|---:|---:|
| Sonnet 5.5 | 958 | 888 | 4.30 | +0.38 | +0.35 |
| Opus 5.5 | 886 | 544 | 4.78 | +0.29 | +0.38 |
| GPT-6.3 Astra | 959 | 324 | 4.70 | +2.48 | +2.34 |
| GPT-6.2 Astra | 959 | 215 | 5.09 | +2.88 | +2.67 |

At depth 10, random reassignment puts both Astra services above the 3.90 points of loss from always playing e4. Both used exclusively pawn moves, so their overall move frequencies alone cannot explain the advantage. This comparison describes behavior and cannot identify internal reasoning. See the [exploratory estimates](exploratory.json).

## Metering and provenance

| Service | Input | Output | Above 512 | Reference USD |
|---|---:|---:|---:|---:|
| Sonnet 5.5 | 2,967,908 | 17,024 | 0 | 6.106 |
| Opus 5.5 | 2,967,908 | 17,427 | 0 | 12.220 |
| GPT-6.3 Astra | 1,513,181 | 57,109 | 0 | 14.390 |
| GPT-6.2 Astra | 1,459,933 | 21,296 | 0 | 12.531 |

Total reference usage was $45.247 out of the authorized $120 for 4,864 metered responses. These figures use the locked, undiscounted local rates. They are not invoices.

The two Astra routes rejected reasoning off before returning any decisions. The [compatibility amendment](AMENDMENT-1.md) documents why these rows use low effort. Avoid attributing differences between providers to model strength alone. Services are dated aliases. This phase contains no new games, castling tests or interface probes.

The [machine-readable results](results.json) include the original control, requested settings and scoring hashes. The [decision table](decisions.csv) contains parsed actions and hashes. All materials are local review candidates subject to the existing rights review.
