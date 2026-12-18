"""Generate split and prompts without inspecting outcomes. Run from repository root."""

import hashlib
import json
from pathlib import Path
import random
import subprocess
import chess

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "research/output"
WORK = ROOT / "research/work"
SEED = "fischerbench-v1"
HIST = {0, 194, 291, 388, 600, 242, 840, 485, 240}
ARMS = ["full", "reverse", "shuffle", "no_id", "fen", "board", "pieces"]


def digest(s):
    return hashlib.sha256(s.encode()).hexdigest()


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(
        json.dumps(data, sort_keys=True, ensure_ascii=False, indent=2) + "\n"
    )
    tmp.replace(path)


def split():
    # Block by initial king file and whether a castle is immediately legal.
    # Exclude previously played v3 and factorial starts from fresh test strata.
    groups = {}
    for i in sorted(
        set(range(960)) - HIST - {518}, key=lambda i: digest(f"{SEED}:{i}")
    ):
        b = chess.Board.from_chess960_pos(i)
        groups.setdefault(
            (b.king(chess.WHITE), any(b.generate_castling_moves())), []
        ).append(i)
    pool = sorted(
        (
            (j / len(v), digest(f"split:{i}"), i)
            for v in groups.values()
            for j, i in enumerate(v)
        )
    )
    ids = [x[-1] for x in pool]
    # Interleave matched sampling fractions across the two evaluation partitions.
    return {
        "development": sorted(HIST | set(ids[: 32 - len(HIST)])),
        "control": [518],
        "public": ids[32 - len(HIST) : 288 - len(HIST) : 2],
        "confirmation": ids[33 - len(HIST) : 288 - len(HIST) : 2],
        "census": ids[288 - len(HIST) :],
    }


def probe(i, arm, board=None, uid=None):
    b = board if board is not None else chess.Board.from_chess960_pos(i)
    moves = sorted(m.uci() for m in b.legal_moves)
    if arm == "shuffle":
        random.Random(f"{SEED}:{i}").shuffle(moves)
    if arm == "reverse":
        moves.reverse()
    pieces = " ".join(
        f"{chess.square_name(s)}:{p.symbol()}" for s, p in sorted(b.piece_map().items())
    )
    return dict(
        id=uid or f"{i:03d}-{arm}",
        condition=arm,
        position=i,
        side="white" if b.turn else "black",
        fen=b.shredder_fen(),
        board=b.unicode(borders=True, empty_square="·"),
        ascii=str(b),
        pieces="Uppercase White, lowercase Black. "
        + pieces
        + f" | Castling: {b.castling_shredder_fen()}",
        legal=moves,
    )


def render(items, name):
    raw = WORK / (name + ".json")
    dest = WORK / (name + "-requests.json")
    save(raw, items)
    subprocess.run(
        [
            "baml",
            "run",
            "research.prepare",
            "--",
            "--input_path",
            str(raw),
            "--output_path",
            str(dest),
        ],
        check=True,
        cwd=ROOT,
    )
    return json.loads(dest.read_text())


def pilot():
    dev = split()["development"]
    items = [probe(i, a) for i in dev for a in ARMS] + [
        probe(i, "repeat") for i in sorted(dev, key=lambda i: digest(str(i)))[:26]
    ]
    return sorted(items, key=lambda p: digest(SEED + p["id"]))


def census():
    return [
        probe(i, "full")
        for i in sorted(
            set(range(960)) - set(split()["development"]),
            key=lambda i: digest(f"census:{i}"),
        )
    ]


def repeats():
    return [
        probe(i, "full", uid=f"{i:03d}-r{rep}")
        for rep in (1, 2)
        for i in sorted(split()["public"], key=lambda i: digest(f"repeat:{rep}:{i}"))
    ]


def freeze(name, items):
    path = OUT / (name + "-plan.json")
    requests = render(items, name)
    plan = {r["id"]: digest(r["system"] + "\n" + r["user"]) for r in requests}
    if path.exists() and json.loads(path.read_text()) != plan:
        raise ValueError(f"Changed {name} prompt plan")
    save(path, plan)


if __name__ == "__main__":
    freeze("pilot", pilot())
    freeze("census", census())
    freeze("repeats", repeats())
    save(OUT / "split.json", split())
