"""Offline move quality. These exploratory scores never enter the Elo calculation."""

from concurrent.futures import ThreadPoolExecutor
from collections import defaultdict
import csv, json, shutil, statistics
import chess
from analyze_matches import a, HERE, LABEL, require
from openings import evaluate, DEPTH
from reference import ENGINES, configure


def window(i):
    return "1–4" if i < 8 else "5–8" if i < 16 else "9–20" if i < 40 else "21+"


def annotations(games):
    binary = shutil.which("stockfish")
    identity = dict(
        depth=DEPTH,
        engine=a.sha(binary),
        method=a.sha(a.ROOT / "research/openings.py"),
        python_chess=chess.__version__,
        threads=1,
        hash_mb=32,
    )
    require(
        identity["engine"]
        == a.read(a.BASE / "configuration.json")["binaries"]["stockfish"],
        "engine changed",
    )
    cache = a.BASE / "evaluations" / a.digest(json.dumps(identity, sort_keys=True))

    def one(fen):
        p = cache / (a.digest(fen) + ".json")
        if not p.exists():
            a.save(p, evaluate(fen))
        return a.read(p)

    positions = {g["start_fen"] for g in games}
    positions.update(p["fen_after"] for g in games for p in g["plies"])
    missing = sorted(positions)
    try:
        with ThreadPoolExecutor(3, initializer=configure, initargs=[binary]) as pool:
            ev = dict(zip(missing, pool.map(one, missing), strict=True))
    finally:
        for engine in ENGINES:
            engine.quit()
        ENGINES.clear()
    rows = []
    for j, g in enumerate(games, 1):
        prev = g["start_fen"]
        for i, p in enumerate(g["plies"]):
            who = g[p["side"] + "_name"]
            sign = 1 if p["side"] == "white" else -1
            after = p["fen_after"]
            delta = sign * (ev[prev][1] - ev[after][1])
            rows.append(
                dict(
                    game=j,
                    position=g["position_id"],
                    ply=i + 1,
                    side=p["side"],
                    player=who,
                    move=p["san"],
                    uci=p["uci"],
                    window=window(i),
                    white_before=ev[prev][1],
                    white_after=ev[after][1],
                    loss_points=round(100 * max(0, delta), 4),
                )
            )
            prev = after
    return identity, rows


def output(games):
    identity, rows = annotations(games)
    with (HERE / "moves.csv").open("w", newline="") as h:
        w = csv.DictWriter(h, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    lines = [
        "# Move quality by game window",
        "",
        "Stockfish depth 12 expected-score loss in percentage points per played move, averaged within each game and then across games with a move in that window. Parentheses give contributing games. Lower is better.",
        "",
        "| Service | Moves 1–4 | 5–8 | 9–20 | 21+ |",
        "|---|---:|---:|---:|---:|",
    ]
    totals = {}
    for n, label in LABEL.items():
        parts = []
        totals[n] = {}
        for k in ["1–4", "5–8", "9–20", "21+"]:
            by_game = defaultdict(list)
            for row in rows:
                if row["player"] == n and row["window"] == k:
                    by_game[row["game"]].append(row["loss_points"])
            if not by_game:
                parts.append("—")
                continue
            loss = statistics.fmean(statistics.fmean(v) for v in by_game.values())
            totals[n][k] = dict(games=len(by_game), loss_points=loss)
            parts.append(f"{loss:.2f} ({len(by_game)})")
        lines.append("| " + label + " | " + " | ".join(parts) + " |")
    lines += [
        "",
        "These are post hoc time windows, independent of material or theoretical game phase. Later windows select longer games. A lost position has little remaining expected score to lose. Opponents vary by design. A forfeit with no move has no engine score and still counts as a match loss.",
        "",
        "Each isolated before and after position receives a fresh single-line search. Take the drop in expected score from the mover’s perspective, clipping negative drops to zero. Repetition history is absent from the FEN. This diagnostic is separate from the opening census, which used a joint search of all legal moves. Game results come from full-history replay.",
        "",
        "See [move evaluations](moves.csv) for both sides and [match outcomes](RESULTS.md) for ratings.",
    ]
    (HERE / "QUALITY.md").write_text("\n".join(lines) + "\n")
    a.save(HERE / "quality.json", dict(settings=identity, windows=totals))


if __name__ == "__main__":
    output(a.read(HERE / "games.json"))
