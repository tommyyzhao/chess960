"""Score all legal first moves at equal MultiPV depth. Recheck development at higher depth."""

import argparse, concurrent.futures, hashlib, json, shutil, threading
from pathlib import Path
import chess, chess.engine
from design import OUT, WORK, save, split, digest

LOCAL = threading.local()
ENGINES = []


def configure(binary):
    e = chess.engine.SimpleEngine.popen_uci(binary, timeout=60)
    ENGINES.append(e)
    e.configure({"Threads": 1, "Hash": 32, "UCI_ShowWDL": True})
    LOCAL.engine = e


def heuristic(b):
    # Prefer developing a minor piece and contesting the four central squares.
    center = chess.SquareSet(chess.BB_CENTER)

    def val(m):
        after = b.copy()
        after.push(m)
        return (
            2 * int(b.piece_type_at(m.from_square) in [chess.KNIGHT, chess.BISHOP])
            + 2 * int(m.to_square in center)
            + len(after.attacks(m.to_square) & center),
            m.uci(),
        )

    return max(b.legal_moves, key=val).uci()


def reference(i, depth):
    b = chess.Board.from_chess960_pos(i)
    e = LOCAL.engine
    lines = e.analyse(
        b, chess.engine.Limit(depth=depth), multipv=b.legal_moves.count(), game=object()
    )
    moves = {}
    for line in lines:
        if line["depth"] != depth or line.get("lowerbound") or line.get("upperbound"):
            raise ValueError(f"Incomplete MultiPV at {i}")
        moves[line["pv"][0].uci()] = [
            line["score"].white().score(mate_score=10000),
            round(line["wdl"].white().expectation(), 5),
        ]
    if set(moves) != {m.uci() for m in b.legal_moves}:
        raise ValueError(f"Missing actions at {i}")
    shallow = e.play(b, chess.engine.Limit(nodes=1000), game=object()).move.uci()
    rank = b.board_fen().split("/")[-1]
    scores = sorted([x[0] for x in moves.values()], reverse=True)
    return dict(
        position=i,
        back_rank=rank,
        fen=b.shredder_fen(),
        distance=sum(x != y for x, y in zip(rank, "RNBQKBNR")),
        king=rank.index("K"),
        queen=rank.index("Q"),
        castles=sorted(m.uci() for m in b.generate_castling_moves()),
        mobility=len(moves),
        best_cp=max(scores),
        margin_cp=scores[0] - scores[1],
        moves=moves,
        heuristic=heuristic(b),
        sf1000=shallow,
        nodes=lines[0]["nodes"],
    )


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main(workers):
    binary = shutil.which("stockfish")
    if not binary:
        raise RuntimeError("Install Stockfish 19")
    identity = dict(
        binary_sha256=sha(binary),
        chess=chess.__version__,
        threads=1,
        hash_mb=32,
        method=sha(__file__),
        format="uci: [white cp, white Stockfish WDL expectation]",
    )

    def compute(task):
        i, d = task
        path = (
            WORK
            / "reference"
            / digest(json.dumps(identity, sort_keys=True))
            / f"{i}-{d}.json"
        )
        if not path.exists():
            save(path, reference(i, d))
        return json.loads(path.read_text())

    try:
        with concurrent.futures.ThreadPoolExecutor(
            workers, initializer=configure, initargs=[binary]
        ) as ex:
            for depth, ids in [(10, range(960)), (12, split()["development"] + [518])]:
                rows = list(ex.map(compute, [(i, depth) for i in ids]))
                save(
                    OUT / f"reference-{depth}.json",
                    dict(
                        **identity, engine=ENGINES[0].id["name"], depth=depth, rows=rows
                    ),
                )
                print(depth, len(rows), flush=True)
    finally:
        for e in ENGINES:
            e.quit()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=4)
    main(p.parse_args().workers)
