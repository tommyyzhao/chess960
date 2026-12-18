"""Secondary joint, regularized Davidson model and rank sensitivity to position weights."""

import json
import numpy as np
from scipy.optimize import minimize
from design import OUT, ROOT, save

PIN = "Stockfish-Elo1320-10000n"
SCALE = 400 / np.log(10)


def load():
    games = []
    for folder in ("games_v3", "calibration/games_10000n"):
        for path in sorted((ROOT / "results" / folder).glob("game_*.json")):
            g = json.loads(path.read_text())
            if g["position_id"] == 518:
                continue
            if folder == "games_v3" and any(
                g.get(s + "_protocol") != "v3_direct"
                for s in ("white", "black")
                if g[s + "_kind"] == "llm"
            ):
                continue
            games.append(
                (
                    g["white_name"],
                    g["black_name"],
                    g["winner"],
                    g["position_id"],
                    folder == "games_v3",
                    g["reason"],
                )
            )
    return games


def roster():
    payload = json.loads((ROOT / "leaderboard/data.json").read_text())
    return sorted(m["name"] for m in payload["models"] if m["elo"] is not None)


def fit_model(games, iterations=500, models=None):
    models = roster() if models is None else models
    names = sorted({n for g in games for n in g[:2]} - {PIN})
    index = {n: i for i, n in enumerate(names + [PIN])}
    n = len(names)
    # x includes n free log strengths, White advantage and log draw coefficient.
    a, b = [np.array([index[r[j]] for r in games]) for j in (0, 1)]
    obs = np.array([{"white": 1, "draw": 0, "black": -1}[g[2]] for g in games])
    draws = (obs == 0).astype(float)
    sd = np.array([800 / SCALE] * n + [100 / SCALE, 4.0])

    def fit(weights, x0):
        def value(x):
            s = np.r_[x[:n], 0.0]
            z = (s[a] - s[b] + x[-2]) / 2
            norm = np.logaddexp(np.logaddexp(z, -z), x[-1])
            obj = (
                weights @ (norm - obs * z - draws * x[-1]) + 0.5 * ((x / sd) ** 2).sum()
            )
            grad = weights * (np.exp(z - norm) - np.exp(-z - norm) - obs) / 2
            diff = np.bincount(a, grad, n + 1) - np.bincount(b, grad, n + 1)
            return obj, np.r_[
                diff[:n], grad.sum(), weights @ (np.exp(x[-1] - norm) - draws)
            ] + x / sd**2

        r = minimize(
            value,
            x0,
            jac=True,
            method="L-BFGS-B",
            options={"ftol": 1e-12, "maxiter": 500},
        )
        if not r.success:
            raise ValueError(r.message)
        return r.x

    pos = np.array([g[3] for g in games])
    arena = np.array([g[4] for g in games])
    base = fit(np.ones(len(games)), np.zeros(n + 2))
    active = [m for m in models if m in index]
    idx = [index[m] for m in active]
    ratings = lambda x: 1320 + SCALE * x[idx]
    rng = np.random.default_rng(194518)
    reps = []
    unique, group = np.unique(pos, return_inverse=True)
    for _ in range(iterations):
        # All games at a start, including color swaps and calibration, move together.
        weights = rng.exponential(size=len(unique))[group]
        reps.append(ratings(fit(weights / weights.mean(), base)))
    sims = np.array(reps)
    ranks = np.argsort(np.argsort(-sims, axis=1), axis=1) + 1
    sensitivity = {
        "no_forfeits": np.array([g[5] != "too_many_wrong_actions" for g in games])
    }
    for i in np.unique(pos[arena]):
        sensitivity["omit_" + str(i)] = pos != i
    for engine in sorted({n for g in games if not g[4] for n in g[:2]} - {PIN}):
        sensitivity["omit_" + engine] = np.array([engine not in g[:2] for g in games])
    deletion = {}
    for label, mask in sensitivity.items():
        result = ratings(fit(mask.astype(float), base))
        present = {
            name for g, keep in zip(games, mask) if keep and g[4] for name in g[:2]
        }
        deletion[label] = {
            m: round(float(result[j]), 1) if m in present else None
            for j, m in enumerate(active)
        }
    out = {}
    for j, m in enumerate(active):
        subset = [g for g in games if g[4] and m in g[:2]]
        out[m] = dict(
            games=len(subset),
            positions=len({g[3] for g in subset}),
            estimate=round(float(ratings(base)[j]), 1),
            weight_range=np.percentile(sims[:, j], [2.5, 97.5]).round(1).tolist(),
            rank_range=np.percentile(ranks[:, j], [2.5, 97.5]).round(1).tolist(),
            top3_share=float((ranks[:, j] <= 3).mean()),
            beats_in_refits={
                k: float((sims[:, j] > sims[:, l]).mean())
                for l, k in enumerate(active)
                if k != m
            },
        )
    return dict(
        bootstrap_draws=iterations,
        arena_games=int(arena.sum()),
        calibration_games=int((~arena).sum()),
        positions=len(unique),
        pin=PIN,
        models=out,
        sensitivity=deletion,
        excluded_without_documented_protocol=sorted(set(models) - set(active)),
    )


if __name__ == "__main__":
    games = load()
    save(OUT / "rating-input.json", dict(games=games, models=roster()))
    save(OUT / "ratings.json", fit_model(games))
