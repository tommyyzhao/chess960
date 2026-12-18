# Review and release procedure

## Local review

`dataset.zip` contains four CSV files, the data card, proposed rights treatment and Croissant 1.0 metadata. `review.zip` additionally contains the analytic inputs, code, trial sources, paper sources and a SHA-256 manifest. Neither archive contains upstream authentication, unparsed conversations, publisher author metadata or the whole repository. BAML generation and the offline refits work from the supplement. A gateway is unnecessary to check observed results.

Extract to a fresh directory. Use the commands in README.md. To check the CSV package independently, use a separate Python 3.12 environment with mlcroissant 1.1.1 and run the following from the extracted dataset directory.

```sh
mlcroissant validate --jsonld croissant.json
python -c 'import mlcroissant as c; ds=c.Dataset("croissant.json"); print({r.name: sum(1 for _ in ds.records(r.name)) for r in ds.metadata.record_sets})'
```

A publication date is intentionally absent on this private candidate. The validator can warn about it. No public URL, DOI or reuse permission is implied. Inspect the responsible AI and provenance properties directly alongside the validator. Tools vary in extension support.

## Before transfer

1. The authors confirm distribution and access rights for each material in RIGHTS.md, choose licenses, and review acknowledgments and AI assistance disclosures. Replace the review-only text only for cleared assets.
2. Use an anonymous access mechanism accepted by the selected venue and test it without a logged-in account. No repository history or public leaderboard links should be attached to a double-blind submission. Public study fingerprints, upstream citations and model names may permit inference of authorship.
3. Upload the unchanged files to a dedicated versioned dataset deposit after approval. For an approved public release, replace the anonymous creator, add a real canonical URL and publication date, set the approved license, update each content URL and the citation, then regenerate checksums and validate the hosted files. Preserve raw records privately only as allowed by gateway and service terms.
4. Compare the current call against the [2026 NeurIPS data hosting guidance](https://neurips.cc/Conferences/2026/EvaluationsDatasetsHosting) used to prepare this candidate. Recheck any new policy, required metadata, review anonymity and overlapping submission rules. The two manuscripts are alternative layouts of one study.
