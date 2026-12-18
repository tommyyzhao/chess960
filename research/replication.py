"""Offline plan compiler. No model calls or credential access."""

from design import ROOT, OUT, split, digest, save, SEED
from reference import sha
from analyze import read, metric, avg
from panel import CONDITIONS, contrasts

FILES = [
    "research/REPLICATION.md",
    "research/PROTOCOL.md",
    "research/design.py",
    "research/adaptation.py",
    "research/longitudinal.py",
    "research/replication.py",
    "research/analyze.py",
    "research/panel.py",
    "research/trials.py",
    "research/pilot.py",
    "research/openings.py",
    "research/reference.py",
    "research/diagnostics.py",
    "baml_src/ns_research/probes.baml",
    "baml_src/ns_research/schedule.baml",
    "baml_src/ns_game/game.baml",
    "baml_src/ns_game/bridge.baml",
    "baml_src/ns_agents/players.baml",
    "bridge/chess_bridge.py",
]
INPUTS = [
    "reference-10",
    "depth12",
    "split",
    "trial-plan",
    "castling",
    "adaptation",
    "rules-plan",
    "panel-plan",
    "pilot-plan",
    "census-plan",
    "repeats-plan",
]


def score(answers, refs):
    if set(answers) != set(range(960)) or len(refs) != 960:
        raise ValueError("Incomplete core census")

    def delta(i):
        return metric(refs[i], answers[i])["loss"] - metric(refs[i], "e2e4")["loss"]

    return dict(
        primary=avg(delta(i) for i in range(960) if i != 518),
        confirmation=avg(delta(i) for i in split()["confirmation"]),
        orthodox=delta(518),
        invalid=sum(answers[i] not in refs[i]["moves"] for i in range(960) if i != 518),
    )


def compile_plan():
    hashes = {
        k: read(k + "-plan") for k in ("pilot", "census", "repeats", "rules", "panel")
    }
    rows = []

    def add(stage, batch, uid):
        rows.append(dict(stage=stage, batch=batch, id=uid, prompt=hashes[batch][uid]))

    dev = set(split()["development"])
    for i in range(960):
        add(0, "pilot" if i in dev else "census", f"{i:03d}-full")
    for i in split()["public"]:
        original = hashes["census"][f"{i:03d}-full"]
        for rep in (1, 2):
            add(1, "repeats", f"{i:03d}-r{rep}")
            if rows[-1]["prompt"] != original:
                raise ValueError("Repeat drift")
        for arm in CONDITIONS:
            if arm not in ("repeat", "full"):
                add(1, "panel", f"{i:03d}-{arm}")
    for i in contrasts():
        for order in ["ed", "de"]:
            add(1, "panel", f"{i:03d}-{order}")
    for uid in hashes["rules"]:
        add(1, "rules", uid)
    if len({(r["batch"], r["id"]) for r in rows}) != 2672 or len(rows) != 2672:
        raise ValueError("Allocation drift")
    files = FILES + [f"research/output/{k}.json" for k in INPUTS]
    return dict(
        version=1,
        unit="configuration",
        core_batches=["pilot", "census", "repeats"],
        core=1216,
        extended=2672,
        sources={k: sha(ROOT / k) for k in files},
        requests=sorted(
            rows,
            key=lambda r: (
                r["stage"],
                digest(SEED + ":replicate:" + r["batch"] + r["id"]),
            ),
        ),
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--seal", action="store_true")
    args = parser.parse_args()
    compiled = compile_plan()
    target = OUT / "replication.json"
    if args.seal and not target.exists():
        save(target, compiled)
    if not target.exists() or compiled != read("replication"):
        raise ValueError("Absent or changed replication seal")
    print(sha(target))
