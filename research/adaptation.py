"""Board-only cross-fit, depth sensitivity, forced-choice and paired presentation checks."""

import numpy as np
from analyze import avg, decisions, metric, paired, read, summary
from design import OUT, digest, save, split
from panel import CONDITIONS, contrasts
from pilot import ROUTES

E, D = "e2e4", "d2d4"
IDS = sorted(set(range(960)) - {518})


def fold(rank):
    return int(digest("fold:" + min(rank, rank[::-1])), 16) % 10


def fit(rows, holdout=None):
    # File-reflected layouts stay in a single fold, including unusual castling positions.
    ranks = [rows[i]["back_rank"] for i in IDS]
    x = np.array(
        [[piece == p for piece in rank for p in "BKNRQ"] for rank in ranks], dtype=float
    )
    y = np.array([rows[i]["moves"][E][0] - rows[i]["moves"][D][0] for i in IDS])
    folds = np.array([fold(r) for r in ranks])
    if holdout:
        excluded = {rows[i]["back_rank"] for i in holdout}
        folds = np.array([int(r in excluded or r[::-1] in excluded) for r in ranks])
    pred = {}
    for f in [1] if holdout else range(10):
        train = folds != f
        mu = x[train].mean(axis=0)
        X = x[train] - mu
        Y = y[train]
        w = np.linalg.solve(X.T @ X + 10 * np.eye(x.shape[1]), X.T @ (Y - Y.mean()))
        for j in np.flatnonzero(~train):
            gap = float(Y.mean() + (x[j] - mu) @ w)
            pred[IDS[j]] = E if gap >= 0 else D
    return pred


def census(p):
    return {
        int(r["id"][:3]): r["uci"]
        for s in ["pilot", "census"]
        for r in decisions(s, p)
        if r["id"].endswith("-full")
    }


def sensitivity():
    a, b = read("reference-10")["rows"], read("depth12")["rows"]
    if (
        any(
            x["position"] != i
            or y["position"] != i
            or x["moves"].keys() != y["moves"].keys()
            for i, (x, y) in enumerate(zip(a, b, strict=True))
        )
        or len(a) != 960
    ):
        raise ValueError("invalid depth reference")
    choices = {p: census(p) for p in ROUTES}
    choices["ridge"] = fit(a)
    choices["sf1000"] = {i: a[i]["sf1000"] for i in IDS}
    result = {}
    for depth, refs in [("10", a), ("12", b)]:
        hard = [i for i in IDS if metric(refs[i], E)["cp"] >= 100]
        constants = {
            f"{file}2{file}{n}": avg(
                metric(refs[i], f"{file}2{file}{n}")["loss"] for i in IDS
            )
            for file in "abcdefgh"
            for n in (3, 4)
        }
        data = {}
        for p, c in choices.items():
            scores = {i: metric(refs[i], c[i]) for i in IDS}
            totals = summary(scores.values())
            for subset, idx in [
                ("bad_e4", hard),
                ("other", [i for i in IDS if i not in hard]),
            ]:
                valid = [i for i in idx if scores[i]["valid"]]
                leave = [i for i in valid if c[i] != E]
                gains = {i: metric(refs[i], E)["loss"] - scores[i]["loss"] for i in idx}
                totals[subset] = dict(
                    n=len(idx),
                    valid=len(valid),
                    avoid=len(leave),
                    improved=sum(gains[i] > 0 for i in leave),
                    worse=sum(gains[i] < 0 for i in leave),
                    gain_all=avg(gains.values()),
                    gain_valid=avg(gains[i] for i in valid),
                )
            totals["valid_delta"] = avg(
                scores[i]["loss"] - metric(refs[i], E)["loss"]
                for i in IDS
                if scores[i]["valid"]
            )
            data[p] = totals
        result[depth] = dict(
            policies=data,
            constant=constants,
            oracle=avg(min(metric(refs[i], u)["loss"] for u in (E, D)) for i in IDS),
            hard=hard,
        )

    def best(r):
        return {u for u in r["moves"] if metric(r, u)["best"]}

    result["best_overlap"] = sum(bool(best(a[i]) & best(b[i])) for i in IDS)
    result["both_hard"] = sorted(set(result["10"]["hard"]) & set(result["12"]["hard"]))
    result["folds"] = [
        dict(position=i, fold=fold(a[i]["back_rank"]), move=choices["ridge"][i])
        for i in IDS
    ]
    forced = {}
    for depth in (16, 12):
        source = read(f"paired-{depth}")
        vals = {(r["position"], r["move"]): r for r in source["rows"]}
        if len(vals) != len(source["rows"]) or set(vals) != {
            (i, u) for i in IDS for u in [E, D]
        }:
            raise ValueError("Incomplete paired searches")
        gains = [
            vals[i, choices["ridge"][i]]["value"] - vals[i, E]["value"] for i in IDS
        ]
        forced[source["name"]] = dict(
            depth=depth,
            gain=avg(gains),
            improved=sum(x > 0 for x in gains),
            worse=sum(x < 0 for x in gains),
            mean_cp=avg(
                vals[i, choices["ridge"][i]]["cp"] - vals[i, E]["cp"] for i in IDS
            ),
        )
    result["forced"] = forced
    panel = contrasts()
    block = fit(a, panel)
    result["panel_holdout_n_train"] = len(IDS) - len(block)
    for key, model in [("out_of_fold", choices["ridge"]), ("panel_holdout", block)]:
        result[key] = discriminate(
            {(i, k): model[i] for i in panel for k in ("ed", "de")}, a, b
        )
    return result


def discriminate(actions, refs, deep):
    panel = contrasts()

    def winner(r):
        return E if r["moves"][E][0] > r["moves"][D][0] else D

    def score(ids):
        correct = []
        for i in ids:
            target = winner(refs[i])
            u, v = actions[i, "ed"], actions[i, "de"]
            correct.append(
                dict(
                    accuracy=((u == target) + (v == target)) / 2,
                    both=int(u == v == target),
                    switch=int(u != v) if u in (E, D) and v in (E, D) else None,
                    invalid=int(u not in (E, D)) + int(v not in (E, D)),
                    first=((u == E) + (v == D)) / 2,
                    e4=((u == E) + (v == E)) / 2,
                )
            )
        return dict(
            n=len(ids),
            invalid=sum(c["invalid"] for c in correct),
            valid_pairs=sum(c["invalid"] == 0 for c in correct),
            accuracy=paired([c["accuracy"] for c in correct]),
            **{
                k: avg(c[k] for c in correct if c[k] is not None)
                for k in ["both", "switch", "first", "e4"]
            },
        )

    stable = [
        i
        for i in panel
        if winner(deep[i]) == winner(refs[i])
        and deep[i]["moves"][E][0] != deep[i]["moves"][D][0]
    ]
    # Keep the preselected 64/64 class counts and both orders together in each draw.
    rng = np.random.default_rng(20261212)
    draws = np.zeros(5000)
    for group in [panel[:64], panel[64:]]:
        v = [
            sum(actions[i, k] == winner(refs[i]) for k in ("ed", "de")) / 2
            for i in group
        ]
        draws += rng.choice(v, (5000, len(group))).mean(axis=1) / 2
    return dict(
        balanced_range=np.quantile(draws, [0.025, 0.975]).round(6).tolist(),
        all=score(panel),
        e4_better=score(panel[:64]),
        d4_better=score(panel[64:]),
        consistent=score(stable),
        stable_balanced=avg(
            score([i for i in stable if winner(refs[i]) == u])["accuracy"]["delta"]
            for u in (E, D)
        ),
    )


def effects(p):
    rows = decisions("panel", p)
    data = {(int(r["id"][:3]), r["id"][4:]): r["uci"] for r in rows}
    refs = read("reference-10")["rows"]
    deep = read("depth12")["rows"]
    ids = split()["public"]
    arms = {}
    for arm in CONDITIONS:
        valid = lambda i, k: data[i, k] in refs[i]["moves"]
        common = [i for i in ids if all(valid(i, k) for k in ["full", "repeat", arm])]

        def lost(i, k):
            return metric(refs[i], data[i, k])["loss"]

        other = [i for i in ids if valid(i, "full") and valid(i, arm)]
        arms[arm] = dict(
            n=len(ids),
            malformed=sum(data[i, arm] is None for i in ids),
            invalid=sum(not valid(i, arm) for i in ids),
            loss=avg(lost(i, arm) for i in ids),
            delta=paired([lost(i, arm) - lost(i, "full") for i in ids]),
            legal_delta=paired([lost(i, arm) - lost(i, "full") for i in other]),
            change=avg(data[i, arm] != data[i, "full"] for i in common),
            repeat=avg(data[i, "repeat"] != data[i, "full"] for i in common),
            excess_switch=paired(
                [
                    int(data[i, arm] != data[i, "full"])
                    - int(data[i, "repeat"] != data[i, "full"])
                    for i in common
                ]
            ),
        )
    return dict(
        arms=arms,
        discrimination=discriminate(data, refs, deep),
        usage=dict(
            calls=len(rows),
            input=sum(r["usage"]["prompt_tokens"] for r in rows),
            output=sum(r["usage"]["completion_tokens"] for r in rows),
            over512=sum(r["usage"]["completion_tokens"] > 512 for r in rows),
        ),
    )


def main(dest=OUT / "adaptation.json"):
    save(dest, dict(search=sensitivity(), panel={p: effects(p) for p in ROUTES}))


if __name__ == "__main__":
    main()
