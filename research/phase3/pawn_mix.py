"""Post hoc control for pawn-move frequencies, separate from frozen scoring."""

from collections import Counter
from math import fsum, isclose

from analyze import read

PAWNS = {f"{file}2{file}{rank}" for file in "abcdefgh" for rank in "34"}


def gain(actions, rows):
    """Mean loss of random reassignment minus observed loss on all 959 starts.

    Hold every non-pawn or invalid action on its own board. A uniform permutation
    gives each pawn board the same marginal distribution. No simulation needed.
    """
    if set(actions) != set(range(960)) - {518}:
        raise ValueError("Expected all shuffled starts")
    selected = {i: a for i, a in actions.items() if a in PAWNS}
    counts = Counter(selected.values())
    if not counts:
        return 0.0

    def score(i, a):
        return rows[i]["moves"][a][1]

    expected = fsum(
        n * fsum(score(i, a) for i in selected) for a, n in counts.items()
    ) / len(selected)
    observed = fsum(score(i, a) for i, a in selected.items())
    return (observed - expected) / len(actions)


def calculate(routes, decisions, stats):
    refs = {k: read(v)["rows"] for k, v in [("10", "reference-10"), ("12", "depth12")]}
    result = {}
    for route in routes:
        actions = decisions[route]
        counts = Counter(a for a in actions.values() if a in PAWNS)
        entry = dict(
            pawn_count=sum(counts.values()), frequencies=dict(counts), depth={}
        )
        for depth, rows in refs.items():
            delta = gain(actions, rows)

            # Check with direct expected loss, retaining invalid and non-pawn rows.
            def expected_loss(i, a):
                moves = rows[i]["moves"]
                if a not in moves:
                    return 1.0
                best = max(x[1] for x in moves.values())
                if a not in PAWNS:
                    return best - moves[a][1]
                return (
                    fsum(n * (best - moves[m][1]) for m, n in counts.items())
                    / entry["pawn_count"]
                )

            total = fsum(expected_loss(i, a) for i, a in actions.items()) / len(actions)
            if not isclose(
                total - delta, stats[route]["depth"][depth]["loss"], abs_tol=5.1e-7
            ):
                raise ValueError("Pawn reassignment accounting mismatch")
            entry["depth"][depth] = dict(expected_loss=total, gain=delta)
        result[route] = entry
    return result
