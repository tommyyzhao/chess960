"""Copy replay-verified arena-v3 games into results/games_v3 for the leaderboard export."""

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "research"))
from audit import check_game  # noqa: E402

SRC = ROOT / "research/work/arena-v3"
DST = ROOT / "results/games_v3"


def sanitize(name):  # mirrors suite.baml sanitize_name
    s = name.replace("/", "__").replace(":", "--").replace("..", "_").replace(" ", "_")
    return "_".join(re.split(r"[^A-Za-z0-9._-]+", s))


def publish():
    added = 0
    for path in sorted(SRC.glob("*.json"), key=lambda p: p.stem):
        if not path.stem.isdigit():
            continue
        g = json.loads(path.read_text())
        check_game(g)
        out = DST / f"game_{g['position_id']}_{sanitize(g['white_name'])}_vs_{sanitize(g['black_name'])}.json"
        if out.exists():
            if out.read_bytes() != path.read_bytes():
                raise ValueError(f"Name collision: {out.name} <- {path.name}")
            continue
        out.write_bytes(path.read_bytes())
        added += 1
    return added


if __name__ == "__main__":
    assert sanitize("cc/claude-opus-5-5(low)") == "cc__claude-opus-5-5_low_"
    print("Added", publish())
