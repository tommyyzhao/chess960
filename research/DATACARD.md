# Chess960 decision study

Anonymous review candidate, version 1.0.0-rc.1. Collected on 12 December 2026 UTC. This directory is a self-contained local hosting package. The rights review is pending. Do not upload or redistribute it.

## Questions and units

When does choosing a first action from a description improve on always playing e4? Do interface effects exceed ordinary response variation? Can a model choose between two central moves in either order? The accompanying game data address a separate question about performance over time.

- **actions.csv** has 18,882 rows covering every legal White first action at every start. Join on position and UCI. Each position receives equal weight regardless of its number of actions. Score a legal choice as the largest value on that board minus its own value. Multiply by 100 to express points. A missing or invalid decision receives 100 points of loss. Report valid-only loss separately. White engine WDL is a search proxy.
- **choices.csv** has 5,684 rows. The primary population is the 959 shuffled starts. Select item suffix `-full` from pilot and census together for one decision per start and model. Keep position 518 separate. Other rows include repeats, presentation interventions and a balanced two-candidate task. The `ed` and `de` suffixes give presentation order. These rows oversample large engine differences. They are not estimates of natural prevalence.
- **rules.csv** has 608 synthetic castling records. Compare each decision with its truth label. Pair by model and UCI for the legal and lost-right cases. Rejection is the majority class. Report both class recalls.
- **games.csv** has 288 rows. Each model plays 32 shuffled positions against two engine settings in both colors. Twelve starts continue to a terminal event or the 200-ply limit. Twenty stop after 16 plies unless already terminal. Four short orthodox controls per opponent and color supplement each model. Group by position for resampling and preserve model, opponent, color and cap. A censored game has no winner. Trials are indexed independently of launch order.

The companion analysis supplement includes exact prompts via BAML reconstruction, request hashes, trial scores, code and frozen splits. The CSV package excludes historical games, conversations, raw free text, reasoning, account data and credentials. No human participants were recruited. All synthetic starts come from Scharnagl numbering using python-chess 1.11.2 with seed `fischerbench-v1` for study partitions. Stockfish 19 supplies the opening labels. Recorded provider names identify requested endpoints and do not establish immutable model snapshots.

## Limitations and maintenance

Results depend on interface, date, engine depth, tactical horizon, retries and default sampling. All starts have already been queried on these endpoints. This is unsuitable for estimating unseen training overlap, human Elo, general reasoning ability or safety. Releasing labels could make future benchmark-specific training easier. Retain the benchmark version, distinguish new snapshots, and report calibration and uncertainty. Record corrections under a new version and preserve the original hashes.

The Croissant file references local siblings. For review, extract the directory with its filenames unchanged. A public host and release terms have not been selected. Use the accompanying release checklist before distribution.
