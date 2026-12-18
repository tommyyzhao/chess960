"""Offline analyses. Fail closed on missing or duplicated observations."""

from collections import Counter, defaultdict
import json, statistics as st
import numpy as np
from design import OUT, save, split, ARMS
from openings import table
from pilot import ROUTES


def read(name):
    return json.loads((OUT / (name + ".json")).read_text())


def decisions(study, route):
    packed = OUT / (study + "-" + route + ".jsonl")
    if packed.exists():
        data = [json.loads(line) for line in packed.read_text().splitlines()]
    else:
        data = [
            json.loads(p.read_text())
            for p in sorted((OUT / study / route).glob("*.json"))
        ]
    plan = read(study + "-plan")
    if len(data) != len(plan) or {x["id"]: x["prompt"] for x in data} != plan:
        raise ValueError(
            f"Incomplete or drifted {study}/{route}: {len(data)}/{len(plan)}"
        )
    for x in data:
        if x["route"] != route + "/" + ROUTES[route] or x["resolved"] not in (
            x["route"],
            ROUTES[route],
        ):
            raise ValueError("Unexpected model")
    return data


def pack():
    for study in ["pilot", "census", "rules", "repeats"]:
        for route in ROUTES:
            rows = decisions(study, route)
            target = OUT / (study + "-" + route + ".jsonl")
            if not target.exists():
                tmp = target.with_suffix(".tmp")
                tmp.write_text(
                    "".join(
                        json.dumps(r, sort_keys=True, separators=(",", ":")) + "\n"
                        for r in rows
                    )
                )
                tmp.replace(target)


def avg(values):
    values = list(values)
    return round(st.fmean(values), 6) if values else None


def metric(ref, uci):
    moves = ref["moves"]
    if uci not in moves:
        return dict(
            valid=0, loss=1.0, legal_loss=None, best=0, near=0, blunder=None, cp=None
        )
    cp = ref["best_cp"] - moves[uci][0]
    loss = max(x[1] for x in moves.values()) - moves[uci][1]
    return dict(
        valid=1,
        loss=loss,
        legal_loss=loss,
        best=int(cp == 0),
        near=int(cp <= 20),
        blunder=int(cp >= 100),
        cp=cp,
    )


def summary(rows):
    rows = list(rows)
    return dict(
        n=len(rows), **{k: avg(r[k] for r in rows if r[k] is not None) for k in rows[0]}
    )


def paired(values):
    x = np.asarray(values, dtype=float)
    draws = np.random.default_rng(20261212).choice(x, (5000, len(x))).mean(axis=1)
    return dict(
        n=len(x),
        delta=avg(x),
        resampling_range=np.quantile(draws, [0.025, 0.975]).round(6).tolist(),
    )


def rule_summary(data):
    cases = read("castling")
    scored = defaultdict(list)
    pairs = defaultdict(dict)
    for row in data:
        c = cases[int(row["id"].split("-")[1])]
        correct = int(row["legal"] is c["legal"])
        for key in [
            c["case"],
            c["geometry"],
            c["fen"].split()[1],
            "all",
            str(c["legal"]),
        ]:
            scored[key].append(correct)
        pairs[c["uci"]][c["case"]] = correct
    return dict(
        accuracy={k: avg(v) for k, v in scored.items()},
        invalid=sum(x["legal"] is None for x in data),
        balanced=avg([avg(scored[k]) for k in ("True", "False")]),
        pairs=len(pairs),
        both_correct=avg(p["legal"] * p["lost_right"] for p in pairs.values()),
        always_illegal=round(len(scored["False"]) / len(data), 6),
    )


def default_comparison(refs, ids, get):
    valid = [i for i in ids if get(i) in refs[i]["moves"]]
    departed = [i for i in valid if get(i) != "e2e4"]

    def gain(i):
        return metric(refs[i], "e2e4")["loss"] - metric(refs[i], get(i))["loss"]

    return dict(
        n=len(ids),
        valid=len(valid),
        departures=len(departed),
        e4=len(valid) - len(departed),
        gain_all=avg(gain(i) for i in ids),
        gain_valid=avg(gain(i) for i in valid),
        gain_departures=avg(gain(i) for i in departed),
        improvements=sum(gain(i) > 0 for i in departed),
        worse=sum(gain(i) < 0 for i in departed),
    )


def power(sd, delta=0.025):
    # Planning scenario only. Normal approximation for independent paired starts.
    from scipy.stats import norm

    planned = {}
    for n in (32, 64, 128):
        z = delta * np.sqrt(n) / sd
        planned[n] = round(float(norm.sf(1.959964 - z) + norm.cdf(-1.959964 - z)), 4)
    return planned


def panel(route, refs, deep):
    dev = split()["development"]
    additional = decisions("repeats", route)
    census = decisions("census", route)
    pilot = decisions("pilot", route)
    rules = decisions("rules", route)
    rows = {r["id"]: r["uci"] for r in pilot + census}

    def get(i, arm="full"):
        return rows[f"{i:03d}-{arm}"]

    shuffled = [i for i in range(960) if i != 518]
    primary = [metric(refs[i], get(i)) for i in shuffled]
    stress = read("stress")
    deep_stress = {x["position"]: x for x in stress["rows"]}
    comparisons = {"all": default_comparison(refs, shuffled, get)}
    for group in ["hard", "other"]:
        comparisons[group] = default_comparison(refs, stress[group], get)
        comparisons[group + "_deep"] = default_comparison(
            deep_stress, stress[group], get
        )
    pilot_comparison = {}
    repeats = [i for i in dev if f"{i:03d}-repeat" in rows]
    for arm in ARMS + ["repeat"]:
        ids = repeats if arm == "repeat" else dev
        stats = summary(metric(refs[i], get(i, arm)) for i in ids)
        valid_pairs = [
            i
            for i in repeats
            if all(get(i, k) in refs[i]["moves"] for k in ("full", arm, "repeat"))
        ]
        stats["common_repeat_n"] = len(valid_pairs)
        stats["switch"] = avg(int(get(i, arm) != get(i)) for i in valid_pairs)
        stats["repeat_switch"] = avg(
            int(get(i, "repeat") != get(i)) for i in valid_pairs
        )
        stats["paired_loss"] = paired(
            [
                metric(refs[i], get(i, arm))["loss"] - metric(refs[i], get(i))["loss"]
                for i in ids
            ]
        )
        pilot_comparison[arm] = stats
    forced = {(x["position"], x["move"]): x["value"] for x in read("forced")["rows"]}
    gains = [
        forced[i, get(i)] - forced[i, "e2e4"]
        for i in shuffled
        if get(i) in refs[i]["moves"] and get(i) != "e2e4"
    ]
    again = {r["id"]: r["uci"] for r in additional}
    switches = []
    gaps = []
    for i in split()["public"]:
        responses = [get(i), again[f"{i:03d}-r1"], again[f"{i:03d}-r2"]]
        if all(u in refs[i]["moves"] for u in responses):
            switches.append(sum(responses[j] != responses[j - 1] for j in range(3)) / 3)
        gaps.append(
            st.mean(metric(refs[i], u)["loss"] for u in responses)
            - metric(refs[i], "e2e4")["loss"]
        )
    usage = {}
    for study, obs in [
        ("pilot", pilot),
        ("census", census),
        ("rules", rules),
        ("repeats", additional),
    ]:
        usage[study] = dict(
            calls=len(obs),
            input=sum(x["usage"]["prompt_tokens"] for x in obs),
            output=sum(x["usage"]["completion_tokens"] for x in obs),
            median_ms=st.median(x["latency_ms"] for x in obs),
            start=min(x["utc"] for x in obs),
            end=max(x["utc"] for x in obs),
        )
    return dict(
        shuffled=summary(primary),
        default_comparisons=comparisons,
        forced_depth16=dict(
            n=len(gains),
            gain=avg(gains),
            better=sum(x > 0 for x in gains),
            worse=sum(x < 0 for x in gains),
        ),
        repeated=dict(
            n_valid=len(switches), disagreement=avg(switches), loss_vs_e4=paired(gaps)
        ),
        control_uci=get(518),
        control=metric(refs[518], get(518)),
        frequent=Counter(get(i) or "invalid" for i in shuffled).most_common(8),
        pilot=pilot_comparison,
        rules=rule_summary(rules),
        usage=usage,
        by_distance={
            str(k): summary(
                metric(refs[i], get(i)) for i in shuffled if refs[i]["distance"] == k
            )
            for k in sorted({refs[i]["distance"] for i in shuffled})
        },
        depth12_development=summary(metric(deep[i], get(i)) for i in dev),
        per_position=[r["loss"] for r in primary],
    )


def longitudinal():
    rows = read("openings")["games"]
    result = {"counts": dict(Counter(r["group"] for r in rows))}
    for lo, hi in [(0, 8), (8, 16), (0, 16)]:
        label = f"{lo // 2 + 1}-{hi // 2}"
        window = table(rows, lo, hi, "loss")
        full = table([r for r in rows if len(r["decisions"]) == 8], lo, hi, "loss")

        def aggregate(cells):
            return [avg(col) for col in zip(*cells.values())]

        result[label] = dict(
            by_configuration=window,
            means=aggregate(window),
            complete_only=aggregate(full),
            higher=sum(x < y for x, y in window.values()),
            external_black=avg(
                st.mean(p["loss"] for p in r["decisions"] if lo <= p["ply"] < hi)
                for r in rows
                if r["group"] == "external"
            ),
            observed_decisions=dict(
                Counter(
                    r["group"]
                    for r in rows
                    for p in r["decisions"]
                    if lo <= p["ply"] < hi
                )
            ),
        )
    return result


def main(destination=OUT / "summary.json"):
    refs = {r["position"]: r for r in read("reference-10")["rows"]}
    deep = {r["position"]: r for r in read("reference-12")["rows"]}
    base = [r for k, r in refs.items() if k != 518]
    baselines = {
        k: summary(metric(r, r[k] if k in r else k) for r in base)
        for k in ["heuristic", "sf1000", "e2e4", "d2d4"]
    }
    random = []
    for r in base:
        metrics = summary(metric(r, u) for u in r["moves"])
        del metrics["n"]
        random.append(metrics)
    baselines["uniform"] = summary(random)
    results = {k: panel(k, refs, deep) for k in ROUTES}
    a, b = [np.array(results[k].pop("per_position")) for k in ROUTES]
    delta = a - b
    # Simulation of start sampling without replacement from the realized finite population.
    rng = np.random.default_rng(960)
    design = {}
    for n in [8, 32, 64, 128, 256]:
        samples = np.array(
            [rng.choice(delta, n, replace=False).mean() for _ in range(5000)]
        )
        design[n] = dict(
            range=np.quantile(samples, [0.025, 0.975]).round(6).tolist(),
            same_order=avg(np.sign(samples) == np.sign(delta.mean())),
            sampling_rmse=round(
                float(np.sqrt(np.mean((samples - delta.mean()) ** 2))), 6
            ),
        )
    save(
        destination,
        dict(
            baselines=baselines,
            distance_control={
                str(k): summary(metric(r, "e2e4") for r in base if r["distance"] == k)
                for k in range(2, 9)
            },
            models=results,
            opening=longitudinal(),
            loss_gap_cc_minus_cx=avg(delta),
            sample_sensitivity=design,
            planning_power_025={str(sd): power(sd) for sd in (0.05, 0.10, 0.15, 0.20)},
            first_moves=sum(len(r["moves"]) for r in refs.values()),
            depth_check_best_agreement=avg(
                int(
                    any(
                        deep[i]["best_cp"] == deep[i]["moves"][u][0]
                        and refs[i]["best_cp"] == ref[0]
                        for u, ref in refs[i]["moves"].items()
                    )
                )
                for i in deep
            ),
        ),
    )


if __name__ == "__main__":
    main()
