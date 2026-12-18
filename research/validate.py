"""Deeper, independent forced-root searches for actual deviations from e4."""

import concurrent.futures
import shutil
import json
import chess
import chess.engine
from design import OUT, WORK, save, digest
from analyze import decisions, read
from reference import sha, configure, LOCAL, ENGINES


def main():
    binary = shutil.which("stockfish")
    identity = dict(
        engine=sha(binary), method=sha(__file__), depth=16, chess=chess.__version__
    )
    data = {
        k: {
            int(r["id"].split("-")[0]): r["uci"]
            for study in ("pilot", "census")
            for r in decisions(study, k)
            if r["id"].endswith("-full")
        }
        for k in ("cc", "cx")
    }
    refs = read("reference-10")["rows"]
    tasks = set()
    for actions in data.values():
        for i, u in actions.items():
            if i != 518 and u != "e2e4" and u in refs[i]["moves"]:
                tasks.update([(i, "e2e4"), (i, u)])

    def score(pair):
        i, u = pair
        dest = (
            WORK
            / "forced"
            / digest(json.dumps(identity, sort_keys=True))
            / f"{i}-{u}.json"
        )
        if not dest.exists():
            b = chess.Board.from_chess960_pos(i)
            result = LOCAL.engine.analyse(
                b,
                chess.engine.Limit(depth=16),
                root_moves=[b.parse_uci(u)],
                game=object(),
            )
            if result["depth"] != 16:
                raise ValueError("Search stopped early")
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
        with concurrent.futures.ThreadPoolExecutor(
            5, initializer=configure, initargs=[binary]
        ) as pool:
            rows = list(pool.map(score, sorted(tasks)))
    finally:
        for e in ENGINES:
            e.quit()
    save(OUT / "forced.json", dict(**identity, rows=rows))


if __name__ == "__main__":
    main()
