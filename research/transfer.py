"""Exploratory transfer and sampling study. No target losses enter the fit or the panel."""

import numpy as np
from scipy.stats import spearmanr
from design import OUT, save, split
from analyze import read, metric, decisions


def inputs():
    refs = {
        r["position"]: r for r in read("reference-10")["rows"] if r["position"] != 518
    }
    features = []
    ids = sorted(refs)
    for i in ids:
        x = refs[i]
        features.append(
            [
                x["distance"],
                x["king"],
                x["queen"],
                len(x["castles"]),
                x["mobility"],
                x["best_cp"],
                x["margin_cp"],
                np.mean([metric(x, u)["loss"] for u in x["moves"]]),
                metric(x, "e2e4")["loss"],
                metric(x, "d2d4")["loss"],
            ]
        )
    losses = {}
    for route in ("cc", "cx"):
        moves = {
            int(r["id"][:3]): r["uci"]
            for study in ("pilot", "census")
            for r in decisions(study, route)
            if r["id"].endswith("-full")
        }
        losses[route] = np.array([metric(refs[i], moves[i])["loss"] for i in ids])
    return np.array(ids), np.array(features), losses


def ridge(train, test, y):
    mu = train.mean(axis=0)
    sd = train.std(axis=0)
    sd[sd == 0] = 1
    X = (train - mu) / sd
    beta = np.linalg.solve(X.T @ X + 10 * np.eye(X.shape[1]), X.T @ (y - y.mean()))
    return np.clip(y.mean() + ((test - mu) / sd) @ beta, 0, 1)


def assess(estimate, target):
    rho = spearmanr(estimate, target).statistic if np.ptp(estimate) > 0 else None
    return dict(
        mae=round(float(np.abs(estimate - target).mean()), 6),
        rmse=round(float(np.mean((estimate - target) ** 2) ** 0.5), 6),
        spearman=round(float(rho), 4) if rho is not None else None,
    )


def main(destination=OUT / "transfer.json"):
    ids, X, losses = inputs()
    test = np.isin(ids, split()["confirmation"])
    train = ~test & ~np.isin(ids, split()["development"])
    results = {}
    for source, target in [("cc", "cx"), ("cx", "cc")]:
        y = losses[source][train]
        predictions = {
            "training_mean": np.full(test.sum(), y.mean()),
            "always_e4_loss": X[test, 8],
            "structure": ridge(X[train, :5], X[test, :5], y),
            "engine_features": ridge(X[train], X[test], y),
        }
        results[source + "_to_" + target] = {
            k: assess(v, losses[target][test]) for k, v in predictions.items()
        }
    # Rank starts by difficulty of the default. Choose one randomly per quantile.
    groups = np.array_split(np.lexsort((ids, X[:, 8])), 32)
    rng = np.random.default_rng(194)
    picks = np.array([rng.choice(g, 5000) for g in groups])
    weights = np.array([len(g) / len(ids) for g in groups])
    delta = losses["cc"] - losses["cx"]
    gap = weights @ delta[picks]
    save(
        destination,
        dict(
            train_n=int(train.sum()),
            test_n=int(test.sum()),
            results=results,
            stratified32=dict(
                first_draw=ids[picks[:, 0]].tolist(),
                weights=weights.tolist(),
                rmse=round(float(np.mean((gap - delta.mean()) ** 2) ** 0.5), 6),
                same_order=round(
                    float((np.sign(gap) == np.sign(delta.mean())).mean()), 6
                ),
            ),
        ),
    )


if __name__ == "__main__":
    main()
