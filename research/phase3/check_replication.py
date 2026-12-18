"""Audit the sealed core data and reconstruct all estimates independently."""

from collections import Counter, defaultdict
import datetime as dt
import json
import math
import statistics
import numpy as np
from run import BASE, key_for
from report import report
from analyze import read
from design import split, save
from reference import sha


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def check(values, expected, label):
    if isinstance(values, dict):
        require(set(values) == set(expected), label)
        for k, v in values.items():
            check(v, expected[k], label + " " + str(k))
    elif isinstance(values, list):
        require(len(values) == len(expected), label)
        for i, v in enumerate(values):
            check(v, expected[i], label + " " + str(i))
    elif values is None:
        require(expected is None, label)
    else:
        require(math.isclose(values, expected, abs_tol=0.00000051), label)


def recalculate(rows):
    primary, deep = [read(k)["rows"] for k in ("reference-10", "depth12")]
    ridge = {x["position"]: x["move"] for x in read("adaptation")["search"]["folds"]}
    records = defaultdict(dict)
    for x in rows:
        pos, arm = x["id"].split("-")
        i = int(pos)
        require(arm not in records[i], "Repeated observation key")
        records[i][arm] = x["uci"]
    ids = sorted(set(range(960)) - {518})
    require(
        set(records) == set(range(960)) and set(ridge) == set(ids), "Position coverage"
    )

    def loss(r, move):
        if move not in r["moves"]:
            return 1.0
        return max(v[1] for v in r["moves"].values()) - r["moves"][move][1]

    def diff(r, move, policy="e2e4"):
        return loss(r, move) - loss(r, policy)

    mean = statistics.fmean
    estimates = {}
    for depth, ref in [("10", primary), ("12", deep)]:
        valid = [i for i in ids if records[i]["full"] in ref[i]["moves"]]
        estimates[depth] = dict(
            loss=mean(loss(ref[i], records[i]["full"]) for i in ids),
            excess_e4=mean(diff(ref[i], records[i]["full"]) for i in ids),
            excess_ridge=mean(diff(ref[i], records[i]["full"], ridge[i]) for i in ids),
            legal_only_excess_e4=mean(diff(ref[i], records[i]["full"]) for i in valid)
            if valid
            else None,
            valid=len(valid),
        )
    gaps, discord = [], []
    for i in split()["public"]:
        moves = list(records[i].values())
        require(set(records[i]) == {"full", "r1", "r2"}, "Repeat coverage")
        gaps.append(mean(diff(primary[i], m) for m in moves))
        if all(m in primary[i]["moves"] for m in moves):
            discord.append(1 - sum(n * (n - 1) for n in Counter(moves).values()) / 6)
    rng = np.random.default_rng(20261212)
    draws = np.array(gaps)[rng.integers(128, size=(5000, 128))].mean(axis=1)
    result = dict(
        primary=dict(
            primary=estimates["10"]["excess_e4"],
            confirmation=mean(
                diff(primary[i], records[i]["full"]) for i in split()["confirmation"]
            ),
            orthodox=diff(primary[518], records[518]["full"]),
            invalid=len(ids) - estimates["10"]["valid"],
        ),
        depth=estimates,
        repeats=dict(
            n=len(gaps),
            delta=mean(gaps),
            resampling_range=np.percentile(draws, [2.5, 97.5]).tolist(),
        ),
        valid_triples=len(discord),
        disagreement=mean(discord) if discord else None,
        refusals=sum(bool(x["refusal"]) for x in rows),
    )
    return result


def audit(root):
    # The collector's receipt set, plan and every prompt must pass before scoring.
    summary = report(root)
    roster = json.loads((root / "roster.json").read_text())
    journal = (root / "usage.jsonl").read_text()
    events = [json.loads(line) for line in journal.splitlines()]
    start, deadline = [
        dt.datetime.fromisoformat(roster[k]) for k in ("start", "deadline")
    ]
    amended = json.loads((root / "amendment.json").read_text())
    original = root / "before-amendment"
    require(
        amended["original_journal"] == sha(original / "usage.jsonl")
        and journal.startswith((original / "usage.jsonl").read_text()),
        "Interrupted ledger",
    )
    require(
        amended["original_roster"]
        == sha(original / "roster.json")
        == (original / "roster.sha256").read_text().strip(),
        "Original roster",
    )
    orig = json.loads((original / "roster.json").read_text())
    require(
        sha(original / "run.py") == orig["runner_sha256"]
        and sha(original / "report.py") == orig["scoring_sha256"],
        "Original programs",
    )
    require(
        {k for k in orig if orig[k] != roster[k]}
        == {"reasoning_effort", "runner_sha256"}
        and orig["reasoning_effort"] == "none"
        and amended["amendment"] == roster["amendment_sha256"],
        "Amendment scope",
    )
    initial = [
        json.loads(line) for line in (original / "usage.jsonl").read_text().splitlines()
    ]
    require(
        Counter(e["key"].split("/")[0] for e in initial if e["event"] == "ok")
        == {"cc__claude-opus-5-5": 6, "cc__claude-sonnet-5-5": 4}
        and all(e["utc"] <= amended["utc"] for e in initial)
        and all(e["utc"] >= amended["utc"] for e in events[len(initial) :]),
        "Pre-amendment response set",
    )
    attempts, pending, accepted, rejections = Counter(), {}, {}, []
    retry = Counter()
    for e in events:
        k = e["key"]
        require(
            start <= dt.datetime.fromisoformat(e["utc"]) <= deadline,
            "Collection window",
        )
        require(k not in accepted, "Duplicate accepted call")
        if e["event"] == "post":
            if int(k.split("/")[-1]) >= 960:
                require(len(accepted) >= 3840, "Repeat dispatched before census")
            require(
                k not in pending and e["route"] in roster["routes"],
                "Duplicate or unapproved dispatch",
            )
            pending[k] = e["route"]
            attempts[e["route"]] += 1
        else:
            route = pending.pop(k)
            require(k.startswith(route.replace("/", "__") + "/"), "Journal route")
            if e["event"] == "ok":
                if route.startswith("cx/"):
                    require(
                        e["utc"] >= amended["utc"], "Astra response before amendment"
                    )
                accepted[k] = e
            else:
                require(e["event"] == "transport", "Unknown event")
                if e["reason"].startswith("400 "):
                    rejections.append(k)
                retry[e["reason"]] += 1
    require(
        not pending and len(accepted) == 4864 and max(attempts.values()) <= 1500,
        "Journal coverage",
    )
    require(
        sorted(rejections) == amended["rejected"] and len(rejections) == 8,
        "Rejection audit",
    )
    total = 0
    for route, rates in roster["rates"].items():
        rows = []
        for i in range(1216):
            k = key_for(route, i)
            path = root / (k + ".json")
            require(accepted[k]["hash"] == sha(path), "Journal row hash")
            x = json.loads(path.read_text())
            u = x["usage"]
            amount = u["prompt_tokens"] * rates[0] + u["completion_tokens"] * rates[1]
            require(amount == accepted[k]["charge"], "Charge mismatch")
            total += amount
            rows.append(x)
        check(
            recalculate(rows),
            {k: v for k, v in summary[route].items() if k != "usage"},
            route,
        )
    require(
        total
        == sum(v["usage"]["micro_usd"] for v in summary.values())
        <= roster["budget_micro_usd"],
        "Budget reconciliation",
    )
    receipt = dict(
        verified=len(accepted),
        micro_usd=total,
        attempts=attempts,
        transport=retry,
        seal=sha(root / "sealed.json"),
        summary=sha(root / "summary.json"),
    )
    save(root / "audit.json", receipt)
    return receipt


if __name__ == "__main__":
    print(audit(BASE / "four"))
