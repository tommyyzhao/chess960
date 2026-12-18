"""Re-evaluate the same decision windows on historical controls and comparable v3 games."""

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import json, shutil, statistics as st
import chess, chess.engine
from design import OUT, WORK, ROOT, save, digest
from reference import configure, LOCAL, ENGINES, sha

DEPTH = 12


def cohort():
    upstream = json.loads((OUT / "historical.json").read_text())["games"]
    for r in upstream:
        if "excluded" not in r:
            # Translate conventional castling from the source into Chess960 UCI.
            b = chess.Board()
            actions = []
            for u in r["opening"]:
                m = b.parse_uci(u)
                actions.append(b.uci(m, chess960=True))
                b.push(m)
            yield dict(
                group="external",
                file=r["path"],
                model=r["model"],
                side=r["side"],
                position=518,
                moves=actions,
            )
    by_key = defaultdict(list)
    for path in sorted((ROOT / "results/games_v3").glob("game_*.json")):
        g = json.loads(path.read_text())
        if {g["white_kind"], g["black_kind"]} != {"llm", "engine"}:
            continue
        s = "white" if g["white_kind"] == "llm" else "black"
        if g.get(s + "_protocol") != "v3_direct":
            continue
        engine = g["black_name" if s == "white" else "white_name"]
        by_key[g[s + "_name"], s, engine].append(
            dict(
                file=path.name,
                model=g[s + "_name"],
                side=s,
                opponent=engine,
                position=g["position_id"],
                moves=[m["uci"] for m in g["plies"][:16]],
            )
        )
    for rows in by_key.values():
        if {r["position"] == 518 for r in rows} == {True, False}:
            for r in rows:
                yield dict(
                    group="standard" if r["position"] == 518 else "shuffled", **r
                )


def evaluate(fen):
    b = chess.Board(fen, chess960=True)
    if b.is_game_over():
        w = b.outcome().winner
        return [0, 0.5] if w is None else ([10000, 1] if w else [-10000, 0])
    result = LOCAL.engine.analyse(b, chess.engine.Limit(depth=DEPTH), game=object())
    return [
        result["score"].white().score(mate_score=10000),
        result["wdl"].white().expectation(),
    ]


def states(r):
    b = chess.Board.from_chess960_pos(r["position"])
    for i, u in enumerate(r["moves"]):
        before = b.shredder_fen()
        b.push_uci(u)
        if (i % 2 == 0) == (r["side"] == "white"):
            yield i, before, b.shredder_fen()


def score():
    binary = shutil.which("stockfish")
    meta = dict(
        binary=sha(binary),
        depth=DEPTH,
        method=sha(__file__),
        reference_method=sha(ROOT / "research" / "reference.py"),
        chess=chess.__version__,
        hash_mb=32,
        threads=1,
    )
    root = WORK / "scores" / digest(json.dumps(meta, sort_keys=True))
    rows = list(cohort())
    positions = sorted({f for r in rows for _, a, b in states(r) for f in (a, b)})

    def compute(fen):
        dest = root / (digest(fen) + ".json")
        if not dest.exists():
            save(dest, evaluate(fen))
        return json.loads(dest.read_text())

    try:
        with ThreadPoolExecutor(3, initializer=configure, initargs=[binary]) as ex:
            scores = dict(zip(positions, ex.map(compute, positions)))
    finally:
        for e in ENGINES:
            e.quit()
    for r in rows:
        sign = 1 if r["side"] == "white" else -1
        r["decisions"] = [
            dict(
                ply=i,
                cp=max(0, sign * (scores[a][0] - scores[b][0])),
                loss=round(max(0, sign * (scores[a][1] - scores[b][1])), 5),
            )
            for i, a, b in states(r)
        ]
    save(OUT / "openings.json", dict(**meta, unique_fens=len(scores), games=rows))


def table(rows, lo, hi, metric):
    # Equal weight to games within each cell, then cells within configuration.
    # All matched pairs must have observed decision(s) in both arms.
    cells = defaultdict(lambda: defaultdict(list))
    for r in rows:
        if r["group"] == "external":
            continue
        values = [x[metric] for x in r["decisions"] if lo <= x["ply"] < hi]
        if values:
            cells[r["model"], r["side"], r["opponent"]][r["group"]].append(
                st.mean(values)
            )
    results = defaultdict(list)
    for (model, _, _), d in cells.items():
        if len(d) == 2:
            results[model].append([st.mean(d["standard"]), st.mean(d["shuffled"])])
    return {
        m: [round(st.mean(col), 6) for col in zip(*v)]
        for m, v in sorted(results.items())
    }


if __name__ == "__main__":
    score()
