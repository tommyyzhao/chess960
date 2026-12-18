"""Produce local, anonymous, row-oriented data and Croissant metadata. Never uploads."""

import csv, shutil, zipfile
from design import ROOT, save, SEED, split
from reference import sha
from analyze import read, decisions
from pilot import ROUTES
from trials import route

BASE = ROOT / "research"
DATA = BASE / "dataset"
FIELDS = {
    "position": (
        "Integer",
        "Scharnagl ID from 0 through 959. ID 518 is the orthodox reference.",
    ),
    "partition": (
        "Text",
        "Protocol split for future models. The cheap study has observed all starts.",
    ),
    "fen": ("Text", "Initial position in Shredder-FEN."),
    "uci": (
        "Text",
        "Legal move in Chess960 UCI with castling encoded to the rook square.",
    ),
    "cp10": ("Integer", "White centipawns from Stockfish 19 at MultiPV depth 10."),
    "cp12": ("Integer", "White centipawns from Stockfish 19 at MultiPV depth 12."),
    "value10": (
        "Float",
        "White expected score from engine WDL at depth 10 on a zero to one scale.",
    ),
    "value12": (
        "Float",
        "White expected score from engine WDL at depth 12 on a zero to one scale.",
    ),
    "model": (
        "Text",
        "Observed gateway endpoint. Weights and upstream templates may change.",
    ),
    "study": ("Text", "Prompt batch. The study and item together identify the prompt."),
    "item": ("Text", "Within-batch request identifier."),
    "answer": (
        "Text",
        "Parsed UCI or INVALID for a malformed, illegal or out-of-set answer.",
    ),
    "prompt": ("Text", "SHA-256 of system message, newline and user message."),
    "trial": ("Integer", "Schedule index shared across routes."),
    "side": ("Text", "Color played by the model."),
    "opponent": (
        "Integer",
        "Fairy-Stockfish UCI_Elo setting at 10000 nodes. No human calibration.",
    ),
    "cap": ("Integer", "Scheduled ply limit. 16 is an opening and 200 is a full game."),
    "moves": ("Text", "Space-separated UCI actions in play order."),
    "reason": ("Text", "Termination code or censored at the opening cutoff."),
    "winner": ("Text", "White, black, draw, or unobserved for censored openings."),
    "case": ("Text", "Synthetic intervention class."),
    "truth": ("Text", "Ground-truth castling legality from python-chess."),
    "decision": ("Text", "Parsed boolean or INVALID for malformed output."),
}


def tables():
    partitions = {i: k for k, ids in split().items() for i in ids}
    a, b = read("reference-10")["rows"], read("depth12")["rows"]
    yield (
        "actions",
        "Legal first moves and two engine evaluations.",
        [
            dict(
                position=i,
                partition=partitions[i],
                fen=a[i]["fen"],
                uci=u,
                cp10=v[0],
                value10=v[1],
                cp12=b[i]["moves"][u][0],
                value12=b[i]["moves"][u][1],
            )
            for i in range(960)
            for u, v in a[i]["moves"].items()
        ],
    )
    choices = []
    rules = []
    cases = read("castling")
    for p in ROUTES:
        for study in ["pilot", "census", "repeats", "panel"]:
            for x in decisions(study, p):
                i = int(x["id"][:3])
                allowed = (
                    ["e2e4", "d2d4"] if x["id"][4:] in ("ed", "de") else a[i]["moves"]
                )
                choices.append(
                    dict(
                        model=route(p),
                        study=study,
                        item=x["id"],
                        position=i,
                        answer=x["uci"] if x["uci"] in allowed else "INVALID",
                        prompt=x["prompt"],
                    )
                )
        for x in decisions("rules", p):
            c = cases[int(x["id"].split("-")[1])]
            rules.append(
                dict(
                    model=route(p),
                    item=x["id"],
                    fen=c["fen"],
                    uci=c["uci"],
                    case=c["case"],
                    truth=str(c["legal"]).lower(),
                    decision="INVALID"
                    if x["legal"] is None
                    else str(x["legal"]).lower(),
                    prompt=x["prompt"],
                )
            )
    yield "choices", "First decisions including repeated and altered prompts.", choices
    yield "rules", "Synthetic castling decisions and ground truth.", rules
    yield (
        "games",
        "Balanced games and capped openings with targeted controls.",
        [
            dict(
                model=route(r["provider"]),
                trial=r["index"],
                position=r["position"],
                side=r["side"],
                opponent=r["engine_elo"],
                cap=r["stop_ply"],
                moves=" ".join(r["moves"]),
                reason=r["reason"],
                winner=r["winner"] or "unobserved",
            )
            for r in read("trials")["games"]
        ],
    )


def metadata():
    context = {
        "@vocab": "https://schema.org/",
        "@language": "en",
        "sc": "https://schema.org/",
        "dct": "http://purl.org/dc/terms/",
        "cr": "http://mlcommons.org/croissant/",
        "rai": "http://mlcommons.org/croissant/RAI/",
        "prov": "http://www.w3.org/ns/prov#",
        "conformsTo": "dct:conformsTo",
        "dataType": {"@id": "cr:dataType", "@type": "@vocab"},
        "data": {"@id": "cr:data", "@type": "@json"},
        "examples": {"@id": "cr:examples", "@type": "@json"},
    }
    for k in "citeAs column equivalentProperty extract field fileProperty fileObject fileSet format includes isLiveDataset jsonPath key md5 parentField path recordSet references regex repeated replace samplingRate separator source subField transform".split():
        context[k] = "cr:" + k
    return {
        "@context": context,
        "@type": "sc:Dataset",
        "name": "Chess960 decision study",
        "version": "1.0.0-rc.1",
        "description": "All legal Chess960 openings, two low-cost endpoints, matched prompt interventions, synthetic castling pairs, and controlled play.",
        "conformsTo": "http://mlcommons.org/croissant/1.0",
        "creator": {"@type": "sc:Organization", "name": "Anonymous research team"},
        "citeAs": "Anonymous research team (2026). Chess960 decision study. Private review candidate 1.0.0-rc.1.",
        "dateCreated": "2026-12-12",
        "license": "Internal review only. No public redistribution license granted.",
        "rai:dataLimitations": [
            "Two proprietary endpoints and short games limit external validity. No estimates of human ratings, model internals or training exposure."
        ],
        "rai:dataBiases": [
            "Engine labels share search biases. First moves are White only. Forced choices are deliberately balanced. Games after early losses are missing by design."
        ],
        "rai:personalSensitiveInformation": [
            "No human participant data, credentials, transcripts or free-form model text."
        ],
        "rai:dataUseCases": [
            "Paired evaluation of fixed and adaptive first actions. Search-depth and order sensitivity are measured. No validation for human skill or safety assessment."
        ],
        "rai:dataSocialImpact": [
            "Reproducible tests can reduce repeated inference. Misleading rankings are a risk. Publish uncertainty, exact configurations and limitations with results."
        ],
        "rai:hasSyntheticData": True,
        "rai:dataCollection": [
            "BAML prompts and games on local 9Router, 12 December 2026 UTC. No human sampling."
        ],
        "rai:dataAnnotationProtocol": [
            "Stockfish 19 MultiPV scores and python-chess legal move checks. Invalid responses are retained."
        ],
        "prov:wasDerivedFrom": [
            {"@id": "urn:chess960:scharnagl:0-959"},
            {"@id": "urn:chess960:seed:" + SEED},
        ],
        "prov:wasGeneratedBy": {
            "@type": "prov:Activity",
            "@id": "urn:chess960:phase2",
            "description": "Generate all starts and synthetic castling states with python-chess 1.11.2. Use seeded split fischerbench-v1 and prompt hashes from the supplement. Score every first action at depths 10 and 12. Validate move legality by replay. Preserve censoring. No third-party game records are included in these CSVs.",
        },
        "distribution": [],
        "recordSet": [],
    }


def build(folder=DATA, only_actions=False):
    folder.mkdir(parents=True, exist_ok=True)
    meta = metadata()
    for name, desc, rows in tables():
        path = folder / (name + ".csv")
        with path.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        meta["distribution"].append(
            {
                "@type": "cr:FileObject",
                "@id": path.name,
                "name": path.name,
                "contentUrl": path.name,
                "encodingFormat": "text/csv",
                "sha256": sha(path),
                "description": desc,
            }
        )
        fields = [
            {
                "@type": "cr:Field",
                "@id": name + "/" + k,
                "name": k,
                "description": FIELDS[k][1],
                "dataType": "sc:" + FIELDS[k][0],
                "source": {"fileObject": {"@id": path.name}, "extract": {"column": k}},
            }
            for k in rows[0]
        ]
        meta["recordSet"].append(
            {
                "@type": "cr:RecordSet",
                "@id": name,
                "name": name,
                "description": desc,
                "field": fields,
            }
        )
        if only_actions:
            break
    save(folder / "croissant.json", meta)
    shutil.copy(BASE / "DATACARD.md", folder / "README.md")
    shutil.copy(BASE / "RIGHTS.md", folder / "RIGHTS.md")


def archive():
    with zipfile.ZipFile(BASE / "dataset.zip", "w") as z:
        for name in (
            "README.md",
            "RIGHTS.md",
            "croissant.json",
            "actions.csv",
            "choices.csv",
            "rules.csv",
            "games.csv",
        ):
            z.writestr(
                zipfile.ZipInfo(name),
                (DATA / name).read_bytes(),
                compress_type=zipfile.ZIP_DEFLATED,
            )


if __name__ == "__main__":
    build()
    archive()
