"""Offline reviewer entry point. Never invoke a gateway or retrieve external games."""

import hashlib, json, subprocess, sys
from design import ROOT, WORK
import analyze, ratings, transfer, longitudinal, adaptation, replication, release


def verify():
    manifest = ROOT / "research/SHA256SUMS"
    if manifest.exists():
        for line in manifest.read_text().splitlines():
            sha, path = line.split("  ", 1)
            if hashlib.sha256((ROOT / path).read_bytes()).hexdigest() != sha:
                raise ValueError("Hash mismatch: " + path)
    expected = analyze.read("summary")
    dest = WORK / "recomputed.json"
    analyze.main(dest)
    if expected != json.loads(dest.read_text()):
        raise ValueError("Summary changed")
    transfer.main(WORK / "transfer-check.json")
    if json.loads((WORK / "transfer-check.json").read_text()) != analyze.read(
        "transfer"
    ):
        raise ValueError("Transfer drift")
    for name, runner in [
        ("adaptation", adaptation.main),
        ("longitudinal", longitudinal.analyze),
    ]:
        target = WORK / (name + "-check.json")
        runner(target)
        if json.loads(target.read_text()) != analyze.read(name):
            raise ValueError("Reconstruction drift: " + name)
    if replication.compile_plan() != analyze.read("replication"):
        raise ValueError("Frozen replication inputs changed")
    target = WORK / "dataset-check"
    release.build(target)
    for path in target.iterdir():
        if path.read_bytes() != (release.DATA / path.name).read_bytes():
            raise ValueError("Dataset mismatch: " + path.name)
    if (longitudinal.DIR / "settings.json").is_file():
        for row in analyze.read("trials")["games"]:
            p, i = row["provider"], row["index"]
            if longitudinal.extract(p, i, analyze.read("trial-plan")[i]) != row:
                raise ValueError(f"Trial log mismatch: {p} {i}")
    data = analyze.read("rating-input")
    fit = ratings.fit_model(data["games"], models=data["models"])
    previous = analyze.read("ratings")
    for name, row in fit["models"].items():
        before = previous["models"][name]
        if (
            abs(row["estimate"] - before["estimate"]) > 0.15
            or abs(row["top3_share"] - before["top3_share"]) > 0.01
        ):
            raise ValueError("Refit drift: " + name)
    if (ROOT / "results/games_v3").exists():
        import audit

        if (
            ratings.roster() != data["models"]
            or [list(r) for r in ratings.load()] != data["games"]
        ):
            raise ValueError("Rating data do not match game archive")

        if json.loads(json.dumps(audit.audit())) != analyze.read("audit"):
            raise ValueError("Source archive changed")
    subprocess.run(
        [sys.executable, "-m", "unittest", "discover", "-s", "research", "-q"],
        cwd=ROOT,
        check=True,
    )
    print(
        "Verified decisions, depth checks, trials, matched analyses, CSVs, frozen protocol and rating refits"
    )


if __name__ == "__main__":
    verify()
