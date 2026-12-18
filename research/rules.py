"""Use the pinned cheap routes on a blinded binary-label castling task."""

import concurrent.futures, fcntl, json, subprocess
from design import WORK, OUT, ROOT, SEED, digest, save
from pilot import ROUTES, run


def prepare():
    cases = json.loads((OUT / "castling.json").read_text())
    inputs = [
        dict(id=f"case-{i:03d}", fen=x["fen"], uci=x["uci"])
        for i, x in enumerate(cases)
    ]
    inputs.sort(key=lambda x: digest(SEED + x["id"]))
    save(WORK / "rules.json", inputs)
    subprocess.run(
        [
            "baml",
            "run",
            "research.castle_requests",
            "--",
            "--input_path",
            str(WORK / "rules.json"),
            "--output_path",
            str(WORK / "rules-requests.json"),
        ],
        check=True,
        cwd=ROOT,
    )
    req = json.loads((WORK / "rules-requests.json").read_text())
    plan = {r["id"]: digest(r["system"] + "\n" + r["user"]) for r in req}
    dest = OUT / "rules-plan.json"
    if dest.exists() and plan != json.loads(dest.read_text()):
        raise RuntimeError("Changed diagnostic prompts")
    save(dest, plan)


if __name__ == "__main__":
    WORK.mkdir(exist_ok=True)
    with (WORK / "rules.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        prepare()
        with concurrent.futures.ThreadPoolExecutor(4) as pool:
            tasks = [
                pool.submit(run, k, 304, "rules", i, 2)
                for k in ROUTES
                for i in range(2)
            ]
            for task in tasks:
                task.result()
