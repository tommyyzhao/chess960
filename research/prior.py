"""One publicly logged game per opponent level and model directory, chosen before parsing."""

import concurrent.futures, hashlib, io, json, time, urllib.request, urllib.parse
import chess, chess.pgn
from design import digest, save, WORK, OUT, SEED

REPO = "maxim-saplin/llm_chess"
REV = "4a0ef11d3165d25bd534541153d828e850462fbd"


def fetch(url):
    for attempt in range(4):
        try:
            with urllib.request.urlopen(url, timeout=25) as response:
                return response.read()
        except OSError:
            if attempt == 3:
                raise
            time.sleep(2**attempt)


def sample():
    tree = WORK / "tree.json"
    if not tree.exists():
        tree.parent.mkdir(parents=True, exist_ok=True)
        tree.write_bytes(
            fetch(f"https://api.github.com/repos/{REPO}/git/trees/{REV}?recursive=1")
        )
    listing = json.loads(tree.read_text())
    if listing["truncated"] or listing["sha"] != REV:
        raise ValueError("Invalid upstream tree")
    groups = {}
    for x in listing["tree"]:
        path = x["path"]
        if (
            path.startswith("_logs/engine_vs_llm/")
            and path.endswith(".json")
            and "/_" not in path
        ):
            groups.setdefault(tuple(path.split("/")[2:4]), []).append(x)
    return [
        min(rows, key=lambda x: digest(SEED + x["path"]))
        for _, rows in sorted(groups.items())
    ]


def read_game(x):
    path = x["path"]
    cache = WORK / "prior" / x["sha"]
    if not cache.exists():
        raw = fetch(
            f"https://raw.githubusercontent.com/{REPO}/{REV}/"
            + urllib.parse.quote(path)
        )
        cache.write_bytes(raw)
    raw = cache.read_bytes()
    if hashlib.sha1(f"blob {len(raw)}\0".encode() + raw).hexdigest() != x["sha"]:
        raise ValueError("Upstream blob mismatch")
    meta = dict(path=path, sha=x["sha"])
    g = json.loads(raw)
    sides = [
        s
        for s in ("white", "black")
        if g["player_" + s].get("model") not in ("N/A", None, "")
    ]
    if len(sides) != 1:
        return dict(**meta, excluded="unknown side")
    if not g.get("pgn"):
        return dict(**meta, excluded="missing game")
    game = chess.pgn.read_game(io.StringIO(g["pgn"]))
    if game is None or game.errors or game.board().fen() != chess.STARTING_FEN:
        return dict(**meta, excluded="invalid PGN or start")
    actions = [m.uci() for m in game.mainline_moves()]
    if len(actions) != g["number_of_moves"] or not actions:
        return dict(**meta, excluded="length mismatch or empty")
    return dict(
        **meta,
        side=sides[0],
        model=g["player_" + sides[0]]["model"],
        plies=len(actions),
        opening=actions[:16],
        sequence=digest(" ".join(actions)),
    )


if __name__ == "__main__":
    (WORK / "prior").mkdir(parents=True, exist_ok=True)
    with concurrent.futures.ThreadPoolExecutor(4) as pool:
        games = list(pool.map(read_game, sample()))
    print("selected", len(games), "usable", sum("opening" in g for g in games))
    save(
        OUT / "historical.json",
        dict(repo=REPO, commit=REV, license="Apache-2.0", games=games),
    )
