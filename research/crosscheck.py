"""Compare e4 and d4 with deeper forced searches and a classical evaluator."""

from concurrent.futures import ThreadPoolExecutor
import json, shutil
import chess, chess.engine
from design import OUT, WORK, save, digest
from reference import sha, configure, LOCAL, ENGINES
from analyze import read
from adaptation import D, E, IDS


def check(engine, depth):
    path = shutil.which(engine)
    classical = engine == "fairy-stockfish"
    metadata = dict(
        engine=sha(path),
        classical=classical,
        depth=depth,
        chess=chess.__version__,
        method=sha(__file__),
    )
    cache = WORK / "comparisons" / digest(json.dumps(metadata, sort_keys=True))
    original = read("forced")
    previous = {}
    if (
        not classical
        and original["engine"] == metadata["engine"]
        and original["depth"] == depth
    ):
        previous = {(r["position"], r["move"]): r for r in original["rows"]}

    def start():
        configure(path)
        if classical:
            LOCAL.engine.configure({"Use NNUE": False})

    def evaluate(pair):
        if pair in previous:
            return previous[pair]
        i, u = pair
        dest = cache / f"{i}-{u}.json"
        if not dest.exists():
            b = chess.Board.from_chess960_pos(i)
            result = LOCAL.engine.analyse(
                b,
                chess.engine.Limit(depth=depth),
                root_moves=[b.parse_uci(u)],
                game=object(),
            )
            if (
                result["depth"] != depth
                or result["pv"][0].uci() != u
                or result.get("lowerbound")
                or result.get("upperbound")
            ):
                raise ValueError("Incomplete search")
            save(
                dest,
                dict(
                    position=i,
                    move=u,
                    cp=result["score"].white().score(mate_score=10000),
                    value=result["wdl"].white().expectation(),
                    nodes=result["nodes"],
                ),
            )
        return json.loads(dest.read_text())

    try:
        with ThreadPoolExecutor(4, initializer=start) as pool:
            rows = list(pool.map(evaluate, [(i, u) for i in IDS for u in [E, D]]))
        save(
            OUT / f"paired-{depth}.json",
            dict(**metadata, name=ENGINES[0].id["name"], rows=rows),
        )
    finally:
        for e in ENGINES:
            e.quit()
        ENGINES.clear()


if __name__ == "__main__":
    check("stockfish", 16)
    check("fairy-stockfish", 12)
