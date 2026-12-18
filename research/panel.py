"""Freeze probe inputs without including any engine labels in the requests."""

import concurrent.futures, fcntl, json
from design import OUT, WORK, ARMS, SEED, digest, split, probe, freeze
from pilot import ROUTES, run

CONDITIONS = ARMS + ["no_list", "repeat"]


def contrasts():
    rows = json.loads((OUT / "reference-10.json").read_text())["rows"]
    pool = set(split()["census"] + split()["public"])
    groups = []
    for sign in [1, -1]:
        candidates = [
            r["position"]
            for r in rows
            if r["position"] in pool
            and sign * (r["moves"]["e2e4"][0] - r["moves"]["d2d4"][0]) >= 30
        ]
        if len(candidates) < 64:
            raise ValueError("insufficient candidates")
        groups += sorted(
            candidates, key=lambda i: digest(f"{SEED}:discrimination:{i}")
        )[:64]
    return groups


def items():
    data = [probe(i, arm) for i in split()["public"] for arm in CONDITIONS]
    data.extend(probe(i, arm) for i in contrasts() for arm in ["ed", "de"])
    return sorted(data, key=lambda r: digest(f"{SEED}:panel:" + r["id"]))


def collect(lanes=3):
    WORK.mkdir(exist_ok=True)
    with (WORK / "panel.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if all((OUT / f"panel-{p}.jsonl").exists() for p in ROUTES):
            return
        data = items()
        freeze("panel", data)
        with concurrent.futures.ThreadPoolExecutor(2 * lanes) as pool:
            jobs = [
                pool.submit(run, p, len(data), "panel", i, lanes)
                for p in ROUTES
                for i in range(lanes)
            ]
            for job in jobs:
                job.result()
        pack()


def pack():
    from analyze import decisions

    for p in ROUTES:
        rows = decisions("panel", p)
        dest = OUT / f"panel-{p}.jsonl"
        if not dest.exists():
            tmp = dest.with_suffix(".tmp")
            tmp.write_text(
                "".join(
                    json.dumps(x, sort_keys=True, separators=(",", ":")) + "\n"
                    for x in rows
                )
            )
            tmp.replace(dest)


if __name__ == "__main__":
    collect()
