"""Reconcile gateway usage, replay games and cross-check the BAML leaderboard fit."""

import io, json, subprocess
from collections import Counter, defaultdict
from pathlib import Path
import chess, chess.pgn
import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp
import arena as a
from audit import check_game

HERE = Path(__file__).resolve().parent
LABEL = dict(
    zip(
        [a.name(r) for r in a.NAMES],
        ["GPT-6.3 Astra", "GPT-6.2 Astra", "GPT-6.2 Sol", "Opus 5.5"],
    )
)
SIDES = ["white", "black"]


def require(test, reason):
    if not test:
        raise ValueError(reason)


def reconcile(root):
    ledger = a.Ledger(root / "meter.jsonl")
    require(ledger.spent <= a.CAP, "Over budget")
    calls = defaultdict(list)
    pending = {}
    errors = Counter()
    for line in (root / "meter.jsonl").read_text().splitlines():
        e = json.loads(line)
        if e["event"] == "post":
            pending[e["id"]] = e
            continue
        p = pending.pop(e["id"])
        require(e["game"] == p["game"], "game mismatch")
        if e["event"] == "transport":
            errors[e["reason"]] += 1
            continue
        r = p["route"]
        require(
            r == e["route"] and e["resolved"] in [r, r.split("/")[1]], "route mismatch"
        )
        calls[e["game"], r].append(e)
    return ledger.spent, calls, errors


def load(root):
    require(a.read(root / "configuration.json") == a.config(), "settings drift")
    spend, calls, errors = reconcile(root)
    rows = []
    hashes = {}
    for path in sorted(root.glob("[0-9]*.fixture"), key=lambda p: int(p.stem)):
        i = int(path.stem)
        require(i == len(rows), "sequence")
        stage = 0 if i < 8 else 1 if i < 20 else 2 + (i - 20) // 8
        j = i if i < 8 else i - 8 if i < 20 else (i - 20) % 8
        f = a.read(path)
        require(f == a.fixtures(stage)[j], "bad pairing")
        source = path.with_suffix(".json")
        require(source.exists(), f"unfinished game {i}")
        g = a.read(source)
        check_game(g)
        require(
            g["position_id"] == f["position"] != 518
            and g["max_tokens"] == 512
            and g["schema_version"] == 3,
            "format",
        )
        board = chess.Board.from_chess960_pos(g["position_id"])
        for p in g["plies"]:
            require(not board.is_game_over(claim_draw=True), "play after termination")
            board.push_uci(p["uci"])
        if g.get("forfeited_by"):
            require(
                g["forfeited_by"] == ("white" if board.turn else "black")
                and g["reason"] == "too_many_wrong_actions",
                "forfeit",
            )
        game = chess.pgn.read_game(io.StringIO(g["pgn"]))
        require(
            game
            and not game.errors
            and [m.uci() for m in game.mainline_moves()]
            == [m["uci"] for m in g["plies"]],
            "PGN replay",
        )
        for s in SIDES:
            r = f[s]
            require(g[s + "_name"] == a.name(r), "player")
            if r not in a.RATES:
                require(g[s + "_kind"] == "engine", "opponent")
                continue
            require(g[s + "_protocol"] == "v3_direct", "protocol")
            usage = calls[i, r]
            require(len(usage) == g[s + "_dialog_turns"], f"turns {i} {r}")
            for field, k in [("input", "prompt"), ("output", "completion")]:
                total = sum(x["usage"][k + "_tokens"] for x in usage)
                require(total == g[s + "_" + field + "_tokens"], f"meters {i} {r} {k}")
        hashes[source.name] = a.sha(source)
        hashes[path.name] = a.sha(path)
        rows.append(g)
    require(len(rows) % 2 == 0 and len(rows) > 0, "incomplete pairs")
    for g, h in zip(rows[::2], rows[1::2]):
        require(
            (g["position_id"], g["white_name"], g["black_name"])
            == (h["position_id"], h["black_name"], h["white_name"]),
            "unpaired games",
        )
    require(
        all(
            i < len(rows)
            and a.name(r) in (rows[i]["white_name"], rows[i]["black_name"])
            for i, r in calls
        ),
        "unmatched usage",
    )
    for f in ["configuration.json", "meter.jsonl", "PROTOCOL.md", "arena.py"]:
        hashes[f] = a.sha(root / f)
    return rows, calls, dict(micro_usd=spend, transport=errors, hashes=hashes)


def fit(games):
    a.save(a.BASE / "completed.json", games)
    raw = subprocess.check_output(
        ["baml", "run", "-e", "root.research.arena_ratings()"], cwd=a.ROOT, text=True
    )
    x = json.loads(raw)
    return json.loads(x) if isinstance(x, str) else x


def check_fit(games, ratings):
    # Independent objective with the same draw convention and nuisance priors.
    anchors = {
        r["name"]: r["elo"]
        for r in a.read(a.ROOT / "results/calibration/anchors_10000n.json")["anchors"]
    }
    players = sorted(ratings)
    if not players:
        return
    use = [
        g
        for g in games
        if all(g[s + "_name"] in anchors or g[s + "_name"] in players for s in SIDES)
    ]
    z = np.log(10) / 800
    y = np.array([{"white": 0, "black": 1, "draw": 2}[g["winner"]] for g in use])
    ties = 2 in y and any(y != 2)

    def objective(x):
        r = anchors | dict(zip(players, x[:-2] * 200 + 1300))
        d = np.array(
            [(r[g["white_name"]] - r[g["black_name"]] + 100 * x[-2]) * z for g in use]
        )
        terms = np.column_stack([d, -d, np.full_like(d, x[-1] if ties else -40)])
        return (
            (logsumexp(terms, axis=1) - terms[np.arange(len(y)), y]).sum()
            + x[-2] ** 2 / 2
            + x[-1] ** 2 / 32
        )

    best = minimize(
        objective,
        np.zeros(len(players) + 2),
        bounds=[(-11.5, 13.5)] * len(players) + [(-3, 3), (-6, 4)],
        method="L-BFGS-B",
        options=dict(ftol=1e-13, gtol=1e-7),
    )
    require(best.success, "independent fit")
    for p, t in zip(players, best.x):
        require(abs(ratings[p]["elo"] - 1300 - 200 * t) < 0.1, f"fit disagreement {p}")
    return best.x[-2] * 100


def tally(games, n):
    def score(g):
        return (
            "D"
            if g["winner"] == "draw"
            else "W"
            if g[g["winner"] + "_name"] == n
            else "L"
        )

    return [sum(score(g) == s for g in games) for s in "WDL"]


def summarize(games, calls):
    ratings = fit(games)
    white = check_fit(games, ratings)
    out = {}
    for r in a.NAMES:
        n = a.name(r)
        ms = [g for g in games if n in (g["white_name"], g["black_name"])]
        duels = [g for g in ms if g["white_kind"] == g["black_kind"] == "llm"]
        engines = [g for g in ms if g not in duels]
        attempts = [t for (i, model), v in calls.items() if model == r for t in v]
        by_opponent = {
            opp: tally([g for g in ms if opp in (g["white_name"], g["black_name"])], n)
            for opp in sorted({g[s + "_name"] for g in ms for s in SIDES} - {n})
        }
        out[n] = dict(
            games=len(ms),
            starts=len({g["position_id"] for g in ms}),
            all=tally(ms, n),
            engine=tally(engines, n),
            head_to_head=tally(duels, n),
            opponents=by_opponent,
            elo=ratings.get(n),
            forfeits=sum(
                bool(g.get("forfeited_by")) and g[g["forfeited_by"] + "_name"] == n
                for g in ms
            ),
            calls=len(attempts),
            truncated=sum(t["finish"] in ("max_tokens", "length") for t in attempts),
            micro_usd=sum(t["cost"] for t in attempts),
        )
    return dict(
        models=out,
        white_advantage=white,
        games=len(games),
        starts=len({g["position_id"] for g in games}),
    )


if __name__ == "__main__":
    games, calls, receipt = load(a.BASE)
    report = summarize(games, calls)
    print(json.dumps(report, indent=2))
    a.save(a.BASE / "receipt.json", receipt)
    a.save(a.BASE / "fit.json", report)
