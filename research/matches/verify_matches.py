"""Reproduce the released pilot scores without the private gateway or raw replies."""

import csv, json, subprocess
import chess.pgn
from analyze_matches import a, check_game, check_fit, require, HERE, tally, SIDES, LABEL


def main():
    games = a.read(HERE / "games.json")
    report = a.read(HERE / "results.json")
    for path, expected in report["config"]["hashes"].items():
        require(a.sha(a.ROOT / path) == expected, "Source drift: " + path)
    with (HERE / "games.csv").open() as f:
        summary = list(csv.DictReader(f))
    require(len(summary) == len(games) == report["games"], "Coverage")
    require(
        sum(int(row["micro_usd"]) for row in summary) == report["micro_usd"] <= a.CAP,
        "Budget",
    )
    costs = {k: 0 for k in LABEL}
    with (HERE / "games.pgn").open() as f:
        for i, (g, row) in enumerate(zip(games, summary, strict=True)):
            check_game(g)
            require(
                int(row["game"]) == i + 1
                and g["position_id"] == int(row["start"]) != 518,
                "Start",
            )
            require(
                (row["white"], row["black"], row["winner"], row["termination"])
                == (g["white_name"], g["black_name"], g["winner"], g["reason"]),
                "CSV outcome",
            )
            require(all(p["dialog"] == [] for p in g["plies"]), "Raw dialog")
            if i % 2:
                first = games[i - 1]
                require(
                    (g["white_name"], g["black_name"], g["position_id"])
                    == (first["black_name"], first["white_name"], first["position_id"]),
                    "Colors",
                )
            pgn = chess.pgn.read_game(f)
            require(
                pgn
                and not pgn.errors
                and pgn.board().shredder_fen() == g["start_fen"]
                and pgn.headers["Result"]
                == dict(white="1-0", black="0-1", draw="1/2-1/2")[g["winner"]]
                and [m.uci() for m in pgn.mainline_moves()]
                == [m["uci"] for m in g["plies"]],
                "PGN",
            )
            cost = 0
            for side in SIDES:
                n = g[side + "_name"]
                if n in costs:
                    r = n.split("(")[0]
                    x, y = report["config"]["rates"][r]
                    amount = (
                        x * g[side + "_input_tokens"] + y * g[side + "_output_tokens"]
                    )
                    costs[n] += amount
                    cost += amount
            require(cost == int(row["micro_usd"]), "Game price")
        require(chess.pgn.read_game(f) is None, "Trailing PGN")
    expr = 'baml.json.stringify(root.eval.fit_all_llm_elos(baml.json.decode<root.game.GameLog[]>(baml.fs.read("research/matches/games.json"))))'
    result = json.loads(
        subprocess.check_output(["baml", "run", "-e", expr], cwd=a.ROOT, text=True)
    )
    if isinstance(result, str):
        result = json.loads(result)
    check_fit(games, result)
    for n, v in report["models"].items():
        data = [g for g in games if n in (g["white_name"], g["black_name"])]
        require(
            v["all"] == tally(data, n) and len(data) == v["games"], "Score mismatch"
        )
        require(costs[n] == v["micro_usd"], "Endpoint charge")
        require(v["elo"] == result.get(n), "Elo mismatch")
    print(
        f"Verified {len(games)} games, {sum(g['plies_played'] for g in games)} plies, {len(costs)} service totals and the joint rating fit."
    )


if __name__ == "__main__":
    main()
