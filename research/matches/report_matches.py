"""Build private PGNs and a compact report from verified, completed pairs."""

import csv, io
from collections import Counter
import chess.pgn
from analyze_matches import load, fit, summarize, require, HERE, LABEL, a


def wdl(x):
    return "–".join(map(str, x))


def rating(x):
    if not x or x.get("elo") is None:
        return "Unrated"
    return f"{x['elo']:,.0f} ({x['ci_low']:,.0f}–{x['ci_high']:,.0f})"


def export(games, calls, receipt, results):
    players = {n: results["models"][n] for n in LABEL}
    total = receipt["micro_usd"] / 1e6
    starts = sorted({g["position_id"] for g in games})
    clean = []
    with (
        (HERE / "games.csv").open("w", newline="") as h,
        (HERE / "games.pgn").open("w") as p,
    ):
        w = csv.writer(h, lineterminator="\n")
        w.writerow(
            [
                "game",
                "start",
                "white",
                "black",
                "winner",
                "termination",
                "plies",
                "forfeited_by",
                "calls",
                "micro_usd",
            ]
        )
        for i, g in enumerate(games):
            own = [x for (j, r), rows in calls.items() if i == j for x in rows]
            w.writerow(
                [
                    i + 1,
                    g["position_id"],
                    g["white_name"],
                    g["black_name"],
                    g["winner"],
                    g["reason"],
                    g["plies_played"],
                    g["forfeited_by"],
                    len(own),
                    sum(x["cost"] for x in own),
                ]
            )
            pg = chess.pgn.read_game(io.StringIO(g["pgn"]))
            pg.headers["Date"] = g["timestamp_utc"][:10].replace("-", ".")
            pg.headers["Round"] = str(i + 1)
            pg.headers["Scharnagl"] = str(g["position_id"])
            pg.headers["Termination"] = (
                "rules infraction"
                if g["forfeited_by"]
                else "adjudication"
                if g["reason"] == "max_moves"
                else "normal"
            )
            pg.headers["EndReason"] = g["reason"]
            p.write(str(pg) + "\n\n")
            # The Elo fitter uses identification and outcomes only. Omit response
            # text in this portable copy while retaining all moves for replay.
            clean.append({**g, "plies": [{**x, "dialog": []} for x in g["plies"]]})
    with (HERE / "games.pgn").open() as f:
        for g in games:
            pg = chess.pgn.read_game(f)
            require(
                pg
                and not pg.errors
                and pg.headers["Result"]
                == dict(white="1-0", black="0-1", draw="1/2-1/2")[g["winner"]]
                and [m.uci() for m in pg.mainline_moves()]
                == [m["uci"] for m in g["plies"]],
                "export PGN",
            )
        require(chess.pgn.read_game(f) is None, "extra game")
    a.save(HERE / "games.json", clean)
    a.save(
        HERE / "results.json",
        dict(
            **results,
            micro_usd=receipt["micro_usd"],
            termination=Counter(g["reason"] for g in games),
            transport=receipt["transport"],
            config=a.read(a.BASE / "configuration.json"),
        ),
    )
    lines = [
        "# FischerBench full-game pilot",
        "",
        f"{len(games)} complete Chess960 games across {len(starts)} starts ({', '.join(map(str, starts))}). Each match swaps colors on the same board. Results are wins, draws and losses from the named player’s perspective. Ratings use this pilot alone and the leaderboard’s fixed engine calibration.",
        "",
        "| Service | Games | All | vs engines | vs models | Forfeits by service | Provisional Elo (95% interval) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for k, d in players.items():
        lines.append(
            f"| {LABEL[k]} | {d['games']} | {wdl(d['all'])} | {wdl(d['engine'])} | {wdl(d['head_to_head'])} | {d['forfeits']} | {rating(d['elo'])} |"
        )
    lines += [
        "",
        "## Matchups",
        "",
        "| Opponent | " + " | ".join(LABEL.values()) + " |",
        "|---|---:|---:|---:|---:|",
    ]
    for opp in list(LABEL) + list(a.ENGINES.values()):
        if any(opp in d["opponents"] for d in players.values()):
            lines.append(
                "| "
                + LABEL.get(opp, opp)
                + " | "
                + " | ".join(
                    wdl(d["opponents"][opp]) if opp in d["opponents"] else "—"
                    for d in players.values()
                )
                + " |"
            )
    lines += [
        "",
        "The six direct pairings share a single starting position. Adaptive engine schedules can differ between players. Raw scores alone do not adjust for opponent strength. Stockfish 1320 pins this internal scale. The Stockfish 1600 configuration uses its calibrated value, as do both Fairy-Stockfish settings.",
        "",
        "## Sensitivity",
        "",
        "| Service | All games | Excluding forfeits | Excluding forfeits and caps | Engine games only |",
        "|---|---:|---:|---:|---:|",
    ]
    for k, d in players.items():
        lines.append(
            f"| {LABEL[k]} | {rating(d['elo'])} | {rating(results['without_forfeits'].get(k))} | {rating(results['board_only'].get(k))} | {rating(results['engine_only'].get(k))} |"
        )
    lines += [
        "",
        "A cap is a draw after 200 plies. Omitting these games or forfeits can select for easier or shorter play. The [ending analysis](ENDINGS.md) checks the last board of each affected game without changing any outcomes.",
        "",
        "### Refit after removing one start",
        "",
        "Each row removes every game on that board while retaining the opponents actually scheduled on other boards. Omitting #535 removes the entire head-to-head round. These are sensitivity checks, and the extrema are not confidence bounds.",
        "",
        "| Omitted start | " + " | ".join(LABEL.values()) + " |",
        "|---|---:|---:|---:|---:|",
    ]
    for pos, refit in results["omit_start"].items():
        estimates = [
            f"{refit[n]['elo']:,.0f}" if n in refit else "Unrated" for n in LABEL
        ]
        lines.append(f"| #{pos} | " + " | ".join(estimates) + " |")
    lines += [
        "",
        "Model-based intervals allow for engine calibration uncertainty. They omit variation across starts, repeated opponents, adaptive scheduling and changes in upstream services. A player may have no finite estimate after removing games. All estimates are exploratory and specific to these settings. They do not measure human playing strength.",
        "",
        "## Usage",
        "",
        "| Service | Requested effort | Calls | Token-limit finishes | USD equivalent |",
        "|---|---|---:|---:|---:|",
    ]
    for r in a.NAMES:
        d = players[a.name(r)]
        lines.append(
            f"| {LABEL[a.name(r)]} | {a.effort(r)} | {d['calls']} | {d['truncated']} | {d['micro_usd'] / 1e6:.3f} |"
        )
    lines += [
        "",
        f"The {sum(d['calls'] for d in players.values()):,} responses used ${total:.4f} of the $74.75 reference allowance. The calculation uses $8/$40 per million input/output tokens for both Astra endpoints and as a proxy for Sol, and $4/$20 for Opus. Usage is an estimate, independent of invoicing. Token limits can affect the ability to return a move within three attempts. The ledger distinguishes provider finish reasons from adjudicated forfeits.",
        "",
        "The [schedule](PROTOCOL.md) was fixed locally for an exploratory pilot. See [games](games.csv), [PGNs](games.pgn), [ratings](results.json), [move quality](QUALITY.md) and [sanitized game logs](games.json). All results are local. The historical leaderboard and sealed opening experiment remain separate.",
    ]
    (HERE / "RESULTS.md").write_text("\n".join(lines) + "\n")


def main():
    games, calls, receipt = load(a.BASE)
    report = summarize(games, calls)
    report["without_forfeits"] = fit([g for g in games if not g["forfeited_by"]])
    report["board_only"] = fit(
        [g for g in games if not g["forfeited_by"] and g["reason"] != "max_moves"]
    )
    report["omit_start"] = {
        str(pos): fit([g for g in games if g["position_id"] != pos])
        for pos in sorted({g["position_id"] for g in games})
    }
    report["engine_only"] = report["omit_start"]["535"]
    a.save(a.BASE / "completed.json", games)
    a.save(a.BASE / "receipt.json", receipt)
    export(games, calls, receipt, report)
    print((HERE / "RESULTS.md").read_text())


if __name__ == "__main__":
    main()
