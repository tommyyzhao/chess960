# Phase 3 core replication

The runner reads the locally frozen [protocol](../REPLICATION.md) and verifies the original phase 2 SHA-256 seal. It does not change the historical article or its analysis. A new endpoint is a dated service observation. The gateway cannot independently verify model weights or upstream compute.

## Offline rehearsal

From the repository root, use the research interpreter. Run `research/.venv/bin/python research/design.py` once if the local rendered prompts are absent. This step uses BAML 0.26.0 and no inference. Run the following commands to print a proposed manifest and test synthetic observations.

```sh
research/.venv/bin/python research/phase3/run.py
research/.venv/bin/python research/phase3/test_run.py
```

Synthetic tests write into a temporary directory using a mocked gateway and check the 960-start census and 256 repeat requests per route. The tests include an interrupted collection, model substitution, budget exhaustion, missing metering and modification after sealing. Their responses never enter the paper.

## Collection and analysis

Live collection is disabled by default. Only use the explicit `--collect` switch for an authorized roster and reference budget. The `pair` profile uses Sonnet 5.5 and GPT-6.3 Astra. The `four` profile adds Opus 5.5 and GPT-6.2 Astra. Select exactly one. No other models, context-window variants, games or optional probes are included. Quota availability is checked per provider against the local monitor.

The first invocation writes a roster and checksum in research/work/phase3 under the profile name. Subsequent invocations verify the same plan, code, window and journal. Only resolved transient HTTP errors are retried. An ambiguous network interruption leaves a pending journal entry and requires reconciliation before more requests. Do not delete observed failures or reroll invalid moves. No raw completion text or credentials enter the output. The collection interface exposes coverage and metering only. Local JSON is access-controlled by the host, not encrypted.

The ledger estimates usage from input and completion tokens reported by 9Router, using the local reference rates recorded in the manifest. It ignores discounts, reserves room for concurrent calls and stops on unknown metering. The ledger cannot enforce any subscription invoice or guarantee the provider honors per-request token limits. Monitor readings may lag upstream usage.

After all selected routes finish, run `research/.venv/bin/python research/phase3/report.py --pack pair` with the same profile. Scoring checks the whole sealed set before accessing decisions. The primary result is the difference in expected-score loss from always playing e4 over 959 shuffled starts. Multiply the stored fraction by 100 for percentage points. Positive means worse. Secondary results retain the orthodox reference, confirmation subset, depth and legality checks, and variability on 128 repeated starts.

## Four-service audit

The approved roster is the four-service core with a shared USD 120 reference budget. Both Astra endpoints rejected reasoning off. See [amendment 1](AMENDMENT-1.md) for the resulting effort strata. The original manifest, its runner and pre-amendment journal are kept alongside the amended roster. Cost arithmetic uses integer microdollars. A reported token overrun is retained. The roster records requested limits only. Service aliases, wrappers and hidden revisions limit comparisons.

The local Phase 3 review archive includes the Phase 2 analysis package and the exact rendered core requests. From a clean extraction with Python 3.14 and the dependencies in research/requirements.txt installed, run the following offline.

```sh
shasum -a 256 -c PHASE3SUMS
python research/phase3/check_replication.py
```

The audit verifies the roster, prompt and request digests, response set, complete attempt journal and reference usage. It independently recomputes each primary and sensitivity contrast, all repeated-board statistics and the resampling intervals. It writes deterministic summary and audit files under research/work/phase3/four. It makes no gateway calls. The phase 2 README covers studies performed before replication. The parent SHA256SUMS covers the phase 2 subset and PHASE3SUMS covers the combined package. None of the JSON request or response records contain credentials or model explanations.

The combined manuscript builder is for the full research checkout. The paper source and table generator in the review archive allow a reviewer to regenerate the combined drafts by running `python research/phase3/publish_local.py --paper-only` from the extraction root. Typesetting requires Tectonic plus the pinned NeurIPS 2026 style bundle. The two paper layouts describe the same study. This private package is subject to the author and redistribution review in research/RIGHTS.md.

## Exploratory pawn reassignment

The primary results remain in results.json. The separate exploratory.json file records a post hoc comparison computed from first-pass shuffled decisions. For each service, pawn_mix.py weights the value of each legal pawn advance on every pawn board by its empirical frequency among pawn choices. This gives the exact expectation over all uniform reassignments of those moves. Subtract observed loss from expected loss and average over all 959 starts, retaining other actions on their original boards. The builder checks the calculation against a second implementation using expected scores. The offline test suite includes a two-board example with both assignments enumerated.
