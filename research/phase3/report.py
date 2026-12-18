"""Only read observed decisions once the whole roster is sealed."""

import argparse
import datetime as dt
import json
from run import BASE, PACKS, core, key_for, charge, manifest, payload
from analyze import metric, avg, paired, read
from design import digest, save, split
from reference import sha
from replication import score


def summarize(rows):
    shallow = read("reference-10")["rows"]
    deep = read("depth12")["rows"]
    rule = {r["position"]: r["move"] for r in read("adaptation")["search"]["folds"]}
    answers = {int(r["id"][:3]): r["uci"] for r in rows if r["stage"] == 0}
    primary = score(answers, shallow)
    estimates = {}
    for name, refs in [("10", shallow), ("12", deep)]:
        scores = {i: metric(refs[i], answers[i]) for i in rule}
        valid = [i for i in rule if scores[i]["valid"]]
        estimates[name] = dict(
            loss=avg(s["loss"] for s in scores.values()),
            excess_e4=avg(
                scores[i]["loss"] - metric(refs[i], "e2e4")["loss"] for i in rule
            ),
            excess_ridge=avg(
                scores[i]["loss"] - metric(refs[i], rule[i])["loss"] for i in rule
            ),
            legal_only_excess_e4=avg(
                scores[i]["loss"] - metric(refs[i], "e2e4")["loss"] for i in valid
            ),
            valid=len(valid),
        )
    extra = {r["id"]: r["uci"] for r in rows if r["stage"] == 1}
    gaps = []
    discord = []
    for i in split()["public"]:
        choices = [answers[i], extra[f"{i:03d}-r1"], extra[f"{i:03d}-r2"]]
        values = [metric(shallow[i], m) for m in choices]
        gaps.append(
            sum(v["loss"] for v in values) / 3 - metric(shallow[i], "e2e4")["loss"]
        )
        if all(v["valid"] for v in values):
            discord.append(
                sum(choices[x] != choices[y] for x, y in [(0, 1), (0, 2), (1, 2)]) / 3
            )
    return dict(
        primary=primary,
        depth=estimates,
        repeats=paired(gaps),
        valid_triples=len(discord),
        disagreement=avg(discord),
        refusals=sum(r["refusal"] for r in rows),
        usage=dict(
            requests=len(rows),
            over512=sum(r["usage"]["completion_tokens"] > 512 for r in rows),
            input=sum(r["usage"]["prompt_tokens"] for r in rows),
            output=sum(r["usage"]["completion_tokens"] for r in rows),
            micro_usd=sum(charge(r["route"], r["usage"]) for r in rows),
        ),
    )


def report(root):
    tasks = core()
    sealed = json.loads((root / "sealed.json").read_text())
    roster = json.loads((root / "roster.json").read_text())
    if (
        sealed["roster"] != sha(root / "roster.json")
        or sealed["journal"] != sha(root / "usage.jsonl")
        or (root / "roster.sha256").read_text().strip() != sealed["roster"]
    ):
        raise ValueError("Collection manifest changed")
    if roster != manifest(
        roster["pack"], tasks, dt.datetime.fromisoformat(roster["start"])
    ):
        raise ValueError("Configuration drift")
    keys = {key_for(route, i) for route in roster["routes"] for i in range(len(tasks))}
    if set(sealed["records"]) != keys or any(
        sha(root / (k + ".json")) != sealed["records"][k] for k in keys
    ):
        raise ValueError("Incomplete or modified response set")
    out = {}
    for route in roster["routes"]:
        rows = []
        for i, (row, prompt) in enumerate(tasks):
            r = json.loads((root / (key_for(route, i) + ".json")).read_text())
            if (
                any(r[k] != v for k, v in row.items())
                or r["route"] != route
                or r["index"] != i
                or r["resolved"] not in (route, route.split("/")[1])
            ):
                raise ValueError("Observation drift")
            if r["request"] != digest(
                json.dumps(payload(route, prompt), sort_keys=True)
            ):
                raise ValueError("Request drift")
            rows.append(r)
        out[route] = summarize(rows)
    save(root / "summary.json", out)
    return out


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--pack", choices=PACKS, default="pair")
    print(json.dumps(report(BASE / cli.parse_args().pack), indent=2))
