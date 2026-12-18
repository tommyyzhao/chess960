"""Post hoc check of administratively ended games. Never change the recorded outcome."""

import json, shutil
import chess, chess.engine
from analyze_matches import a, HERE, LABEL, require

DEPTHS = (16, 20)


def evaluate(games):
    binary = shutil.which("stockfish")
    version = a.sha(binary)
    require(
        a.read(a.BASE / "configuration.json")["binaries"]["stockfish"] == version,
        "engine drift",
    )
    out = []
    with chess.engine.SimpleEngine.popen_uci(binary, timeout=120) as engine:
        engine.configure({"Threads": 1, "Hash": 64, "UCI_ShowWDL": True})
        for i, g in enumerate(games):
            if not (g["forfeited_by"] or g["reason"] == "max_moves"):
                continue
            b = chess.Board.from_chess960_pos(g["position_id"])
            for p in g["plies"]:
                b.push_uci(p["uci"])
            require(not b.is_game_over(claim_draw=True), "unexpected natural end")
            ends = []
            for depth in DEPTHS:
                key = a.digest(
                    json.dumps(
                        [version, depth, g["start_fen"], [p["uci"] for p in g["plies"]]]
                    )
                )
                path = a.BASE / "ending-cache" / f"{key}.json"
                if not path.exists():
                    info = engine.analyse(
                        b, chess.engine.Limit(depth=depth), game=object()
                    )
                    a.save(
                        path,
                        dict(
                            depth=info["depth"],
                            score_white=str(info["score"].white()),
                            white_expectation=info["wdl"].white().expectation(),
                            pv=[m.uci() for m in info["pv"][:6]],
                        ),
                    )
                ends.append(a.read(path))
            out.append(
                dict(
                    game=i + 1,
                    position=g["position_id"],
                    white=g["white_name"],
                    black=g["black_name"],
                    reason=g["reason"],
                    winner=g["winner"],
                    forfeit=g["forfeited_by"],
                    scores=ends,
                )
            )
    return dict(engine=version, threads=1, hash_mb=64, games=out)


def write(games):
    data = evaluate(games)
    a.save(HERE / "endings.json", data)
    lines = [
        "# Games ended by the interface or move limit",
        "",
        "Each score is from White’s perspective. Positive values favor White, negative values favor Black. Scores use centipawns, with # indicating a forced mate reported by Stockfish. The final position was evaluated with all moves supplied from the initial Chess960 board. Each single-line search starts fresh. The BAML results stand as played.",
        "",
        "| Game | White | Black | Recorded outcome | Depth 16 | Depth 20 |",
        "|---:|---|---|---|---:|---:|",
    ]
    for x in data["games"]:
        outcome = (
            x["forfeit"].capitalize() + " forfeited"
            if x["forfeit"]
            else "Draw at 200 plies"
        )
        lines.append(
            f"| {x['game']} | {LABEL.get(x['white'], x['white'])} | {LABEL.get(x['black'], x['black'])} | {outcome} | "
            + " | ".join(s["score_white"] for s in x["scores"])
            + " |"
        )
    lines += [
        "",
        "This diagnostic was added after seeing the first five administrative endings. Static evaluations cannot determine what the players would have done next. [Machine-readable output](endings.json) includes the engine hash, expected scores and principal variations.",
    ]
    (HERE / "ENDINGS.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    write(a.read(HERE / "games.json"))
