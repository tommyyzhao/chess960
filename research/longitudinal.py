"""Sanitize, replay and summarize prospectively scheduled BAML games."""

from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import json, shutil
import chess, numpy as np
from analyze import avg, read
from design import OUT, WORK, digest, save
from reference import sha, configure
import reference
from trials import DIR, plan, route, dest, logpath, ROUTES
from openings import evaluate, states, DEPTH

CELLS = [(s, e) for s in ("white", "black") for e in (900, 1200)]


def replay(r):
    board = chess.Board.from_chess960_pos(r["position"])
    for u in r["moves"]:
        if board.is_game_over(claim_draw=True):
            raise ValueError("Move after game end")
        m = chess.Move.from_uci(u)
        if m not in board.legal_moves:
            raise ValueError("Illegal archived action")
        board.push(m)
    if board.shredder_fen() != r["final_fen"] or len(r["moves"]) > r["stop_ply"]:
        raise ValueError("Final board mismatch")
    n = len(r["moves"])
    if r["reason"] == "censored":
        if (
            n != 16
            or r["stop_ply"] != 16
            or board.is_game_over(claim_draw=True)
            or r["winner"] is not None
        ):
            raise ValueError("Incorrect censoring")
    elif r["reason"] == "max_moves":
        if n != 200 or r["winner"] != "draw" or board.is_game_over(claim_draw=True):
            raise ValueError("Incorrect cap")
    elif r["forfeit"]:
        if r["forfeit"] != r["side"] or r["winner"] != (
            "white" if r["side"] == "black" else "black"
        ):
            raise ValueError("Unexpected forfeit")
    else:
        end = board.outcome(claim_draw=True)
        if (
            end is None
            or end.termination.name.lower() != r["reason"]
            or {None: "draw", True: "white", False: "black"}[end.winner] != r["winner"]
        ):
            raise ValueError("Result mismatch")
    if len(r["turns"]) != sum((i % 2 == 0) == (r["side"] == "white") for i in range(n)):
        raise ValueError("Decision count mismatch")


def extract(p, i, t):
    path = dest(p, i, t)
    g = json.loads(path.read_text())
    name = t["side"]
    opp = "black" if name == "white" else "white"
    enemy = f"FSF-Elo{t['engine_elo']}-{t['nodes']}n"
    if (
        g["position_id"] != t["position"]
        or g[name + "_name"] != route(p)
        or g[opp + "_name"] != enemy
    ):
        raise ValueError("Game outside schedule")
    b = chess.Board.from_chess960_pos(t["position"])
    if b.shredder_fen() != g["start_fen"]:
        raise ValueError("Wrong start")
    for j, m in enumerate(g["plies"]):
        move = b.parse_uci(m["uci"])
        if (m["ply"], m["side"], m["san"], m["is_castling"]) != (
            j,
            "white" if b.turn else "black",
            b.san(move),
            b.is_castling(move),
        ):
            raise ValueError("Move metadata")
        b.push(move)
        if b.shredder_fen() != m["fen_after"]:
            raise ValueError("Move state")
    attempts = [json.loads(line) for line in logpath(p, i).read_text().splitlines()]
    turns = [m["dialog_turns"] for m in g["plies"] if m["side"] == name]
    accepted = g.get(name + "_dialog_turns", sum(turns))
    if len(attempts) < accepted or any(
        a["resolved"] not in [route(p), ROUTES[p]] for a in attempts
    ):
        raise ValueError("Request count or endpoint mismatch")
    row = dict(
        **t,
        index=i,
        provider=p,
        source_hash=sha(path),
        moves=[m["uci"] for m in g["plies"]],
        final_fen=g["final_fen"],
        reason=g.get("reason", g.get("status")),
        winner=g.get("winner"),
        forfeit=g.get("forfeited_by"),
        turns=turns,
        accepted_turns=accepted,
        attempts=attempts,
    )
    replay(row)
    return row


def positions(row):
    return states(dict(row, moves=row["moves"][:16]))


def scores(rows):
    binary = shutil.which("stockfish")
    if sha(binary) != read("reference-10")["binary_sha256"]:
        raise ValueError("Engine drift")
    meta = dict(
        engine=sha(binary),
        depth=DEPTH,
        method=sha(WORK.parent / "openings.py"),
        chess=chess.__version__,
    )
    cache = WORK / "trial-scores" / digest(json.dumps(meta, sort_keys=True))

    def one(fen):
        f = cache / (digest(fen) + ".json")
        if not f.exists():
            save(f, evaluate(fen))
        return json.loads(f.read_text())

    fens = sorted({f for row in rows for _, a, b in positions(row) for f in (a, b)})
    try:
        with ThreadPoolExecutor(4, initializer=configure, initargs=[binary]) as pool:
            data = dict(zip(fens, pool.map(one, fens), strict=True))
    finally:
        for e in reference.ENGINES:
            e.quit()
        reference.ENGINES.clear()
    return dict(**meta, scores=data)


def collect(preview=False):
    rows = []
    for p in ROUTES:
        for i, t in enumerate(plan()):
            if preview and not dest(p, i, t).exists():
                continue
            rows.append(extract(p, i, t))
    data = scores(rows)
    if preview:
        save(WORK / "trial-preview.json", dict(scores=data, games=rows))
        print(
            "Validated",
            len(rows),
            "games and scored",
            len(data["scores"]),
            "opening states",
        )
        return
    save(OUT / "trials.json", dict(settings=read_settings(), games=rows))
    save(OUT / "trial-scores.json", data)


def read_settings():
    return {
        **json.loads((DIR / "settings.json").read_text()),
        "requested_max_tokens": 512,
        "reasoning_effort": "none",
        "temperature": {"cc": 0, "cx": None},
        "engine_name": "Fairy-Stockfish 14.0.1 XQ",
        "protocol": "v3_direct",
    }


def window(rows, lo, hi, complete=False, signed=False):
    cells = defaultdict(dict)
    controls = defaultdict(list)
    counts = defaultdict(Counter)
    for r in rows:
        group = "control" if r["position"] == 518 else "shuffled"
        cell = r["side"], r["engine_elo"]
        v = [loss for j, loss in r["signed" if signed else "decisions"] if lo <= j < hi]
        counts[group].update(
            games=1,
            decisions=len(v),
            complete=int(len(v) == (hi - lo) // 2),
            observed=int(bool(v)),
        )
        if not v or (complete and len(v) != (hi - lo) // 2):
            continue
        if group == "control":
            controls[cell].append(np.mean(v))
        else:
            cells[r["position"]][cell] = np.mean(v)
    rng = np.random.default_rng(20261212 + lo)
    keys = [k for k in CELLS if controls[k]]
    starts = [i for i in sorted(cells) if any(k in cells[i] for k in keys)]
    if not starts:
        return dict(counts=dict(counts), starts=0)
    values = np.array([[cells[i].get(k, np.nan) for k in keys] for i in starts])
    weight = np.isfinite(values).astype(float)
    weight /= weight.sum(axis=1)[:, None]
    x = np.nansum(values * weight, axis=1)
    control = np.array([np.mean(controls[k]) for k in keys])
    y = weight @ control
    # Draw one control mean per cell for the whole sample, never 32 independent copies.
    boot = np.stack(
        [rng.choice(controls[k], (5000, len(controls[k]))).mean(axis=1) for k in keys],
        axis=1,
    )
    index = rng.integers(len(x), size=(5000, len(x)))
    draws = x[index].mean(axis=1) - (weight[index].mean(axis=1) * boot).sum(axis=1)
    return dict(
        counts=dict(counts),
        starts=len(starts),
        cells=len(keys),
        control_games=sum(len(controls[k]) for k in keys),
        used_shuffled=int(np.isfinite(values).sum()),
        shuffled=avg(x),
        control=avg(y),
        delta=avg(x - y),
        paired_sd=round(float(np.std(x - y, ddof=1)), 6) if len(starts) > 1 else None,
        range95=np.quantile(draws, [0.025, 0.975]).round(6).tolist(),
        by_cell={
            f"{s}-{e}": dict(
                n=int(np.isfinite(values[:, j]).sum()),
                control_n=len(controls[s, e]),
                control=avg(controls[s, e]),
                shuffled=avg(z for z in values[:, j] if np.isfinite(z)),
            )
            for j, (s, e) in enumerate(keys)
        },
    )


def precision(rows):
    """Planning approximation only. Estimate both variance terms without assuming independent reused controls."""
    groups = defaultdict(dict)
    controls = defaultdict(list)
    for r in rows:
        x = [loss for j, loss in r["decisions"] if j < 8]
        if not x:
            continue
        key = r["side"], r["engine_elo"]
        if r["position"] == 518:
            controls[key].append(np.mean(x))
        else:
            groups[r["position"]][key] = np.mean(x)
    values = [np.mean(list(v.values())) for v in groups.values() if len(v) == 4]
    if len(values) < 2 or any(len(controls[k]) < 2 for k in CELLS):
        return None
    start_var = float(np.var(values, ddof=1))
    control_var = sum(float(np.var(controls[k], ddof=1)) for k in CELLS) / 16

    def se(n, m):
        return round((start_var / n + control_var / m) ** 0.5, 6)

    return dict(
        complete_blocks=len(values),
        start_variance=round(start_var, 9),
        control_variance=round(control_var, 9),
        control_floor_se=round((control_var / 4) ** 0.5, 6),
        scenarios=[
            dict(
                starts=n,
                controls_per_cell=m,
                se=se(n, m),
                normal_mde80=round(2.802 * se(n, m), 6),
            )
            for n, m in [(32, 4), (128, 4), (128, 16), (256, 32)]
        ],
    )


def results(rows):
    full = [r for r in rows if r["stop_ply"] == 200]
    exposure = [a for r in rows for a in r["attempts"]]
    return dict(
        planning=precision(rows),
        trials=len(rows),
        shuffled=sum(r["position"] != 518 for r in rows),
        plies=sum(len(r["moves"]) for r in rows),
        scheduled_full=len(full),
        outcomes=Counter(
            "draw"
            if r["winner"] == "draw"
            else "win"
            if r["winner"] == r["side"]
            else "loss"
            for r in full
        ),
        terminations={
            name: Counter(r["reason"] for r in rows if key(r))
            for name, key in [
                ("full", lambda r: r["stop_ply"] == 200),
                ("opening", lambda r: r["position"] != 518 and r["stop_ply"] == 16),
                ("control", lambda r: r["position"] == 518),
            ]
        },
        usage=dict(
            calls=len(exposure),
            input=sum(a["input"] for a in exposure),
            output=sum(a["output"] for a in exposure),
            over512=sum(a["output"] > 512 for a in exposure),
            extra=len(exposure) - sum(r["accepted_turns"] for r in rows),
            retries=sum(r["accepted_turns"] - len(r["turns"]) for r in rows),
        ),
        signed={
            key: window(rows, lo, hi, signed=True)
            for key, lo, hi in [("early", 0, 8), ("later", 8, 16)]
        },
        windows={
            key: window(rows, lo, hi, complete)
            for key, lo, hi, complete in [
                ("early", 0, 8, False),
                ("later", 8, 16, False),
                ("early_complete", 0, 8, True),
                ("later_complete", 8, 16, True),
            ]
        },
    )


def analyze(destination=OUT / "longitudinal.json"):
    rows = read("trials")["games"]
    tasks = plan()
    if [(r["provider"], r["index"]) for r in rows] != [
        (p, i) for p in ROUTES for i in range(len(tasks))
    ]:
        raise ValueError("Missing or duplicate trial")
    values = read("trial-scores")["scores"]
    return summarize(rows, values, destination)


def summarize(rows, values, destination):
    tasks = plan()
    used = set()
    for r in rows:
        if any(r[k] != v for k, v in tasks[r["index"]].items()):
            raise ValueError("Schedule drift")
        replay(r)
        p = r["provider"]
        if any(a["resolved"] not in (route(p), ROUTES[p]) for a in r["attempts"]):
            raise ValueError("Route drift")
        if not sum(r["turns"]) <= r["accepted_turns"] <= len(r["attempts"]) or any(
            not 1 <= x <= 3 for x in r["turns"]
        ):
            raise ValueError("Invalid attempt count")
        sign = 1 if r["side"] == "white" else -1
        r["decisions"] = []
        r["signed"] = []
        for j, a, b in positions(r):
            used.update([a, b])
            r["signed"].append((j, round(sign * (values[a][1] - values[b][1]), 5)))
            r["decisions"].append(
                (j, round(max(0, sign * (values[a][1] - values[b][1])), 5))
            )
    if used != set(values):
        raise ValueError("State coverage mismatch")
    save(
        destination,
        {
            p: results([r for r in rows if r["provider"] == p])
            for p in sorted({r["provider"] for r in rows})
        },
    )


if __name__ == "__main__":
    collect()
    analyze()
