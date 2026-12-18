"""Offline by default. A single pre-committed roster per directory, no route fallback."""

import argparse
import concurrent.futures
import datetime as dt
import fcntl
import json
import re
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from design import OUT, WORK, digest, save
from analyze import read
from reference import sha
import pilot, replication

SEAL = "8237efdaf7c49b3b2410a240d998f32588a00f97f6704d1dd556b2a4314c96ae"
RATES = {
    "cc/claude-sonnet-5-5": [2, 10],
    "cx/gpt-6.3-astra": [8, 40],
    "cc/claude-opus-5-5": [4, 20],
    "cx/gpt-6.2-astra": [8, 40],
}
PACKS = {"pair": (2, 50), "four": (4, 120)}
BASE = WORK / "phase3"


def core():
    if sha(OUT / "replication.json") != SEAL or replication.compile_plan() != read(
        "replication"
    ):
        raise ValueError("Replication seal mismatch")
    plan = read("replication")
    tasks = [r for r in plan["requests"] if r["batch"] in plan["core_batches"]]
    if [r["stage"] for r in tasks] != [0] * 960 + [1] * 256:
        raise ValueError("Unexpected stage layout")
    batches = {
        s: {r["id"]: r for r in json.loads((WORK / f"{s}-requests.json").read_text())}
        for s in plan["core_batches"]
    }
    pairs = []
    for row in tasks:
        prompt = batches[row["batch"]][row["id"]]
        if digest(prompt["system"] + "\n" + prompt["user"]) != row["prompt"]:
            raise ValueError("Prompt drift")
        pairs.append((row, prompt))
    return pairs


def payload(route, prompt):
    if route not in RATES:
        raise ValueError("Unsupported route")
    return dict(
        model=route,
        reasoning_effort="low" if route.startswith("cx/") else "none",
        max_tokens=512,
        stream=False,
        messages=[dict(role=key, content=prompt[key]) for key in ("system", "user")],
    )


def manifest(pack, tasks, start):
    n, cap = PACKS[pack]
    routes = list(RATES)[:n]
    return dict(
        pack=pack,
        study_sha256=SEAL,
        runner_sha256=sha(__file__),
        scoring_sha256=sha(Path(__file__).with_name("report.py")),
        rates={k: RATES[k] for k in routes},
        routes=routes,
        primary=routes,
        start=start.isoformat(),
        deadline=(start + dt.timedelta(hours=24)).isoformat(),
        rate_unit="reference USD per million reported input/output tokens, no discounts",
        budget_micro_usd=cap * 1_000_000,
        quota_floor=0.25,
        identity="dated gateway aliases, no verified weight revisions",
        tools=False,
        sampling="route default",
        reasoning_effort={r: "low" if r.startswith("cx/") else "none" for r in routes},
        amendment_sha256=sha(Path(__file__).with_name("AMENDMENT-1.md")),
        maximum_requested_output=512,
        max_message_bytes=max(
            len((p["system"] + p["user"]).encode()) for r, p in tasks
        ),
        responses_per_route=len(tasks),
        max_posts_per_route=1500,
        stop="On unresolved transport, budget, quota, unknown usage, response identity mismatch, protocol drift or deadline. No performance-dependent stopping.",
        prompt_order=digest(json.dumps([r for r, p in tasks], sort_keys=True)),
    )


def charge(route, usage):
    values = [usage.get(k) for k in ("prompt_tokens", "completion_tokens")]
    if any(type(x) != int or x < 0 for x in values) or not values[0]:
        raise ValueError("Missing metering")
    return sum(x * y for x, y in zip(values, RATES[route]))


def parse(raw):
    try:
        obj = json.loads(raw)
    except (ValueError, TypeError):
        return None
    if (
        type(obj) == dict
        and set(obj) == {"uci"}
        and type(obj["uci"]) == str
        and re.fullmatch("[a-h][1-8][a-h][1-8][qrbn]?", obj["uci"])
    ):
        return obj["uci"]
    return None


def now():
    return dt.datetime.now(dt.UTC)


def key_for(route, index):
    return f"{route.replace('/', '__')}/{index:04d}"


class Ledger:
    def __init__(self, folder, roster):
        self.root = folder
        self.roster = roster
        self.reserved = 0
        self.used = 0
        self.lock = threading.Lock()
        self.stop = threading.Event()
        self.receipts = {}
        self.posts = {r: 0 for r in roster["routes"]}
        self.journal = folder / "usage.jsonl"
        if self.journal.exists():
            pending = set()
            for line in self.journal.read_text().splitlines():
                e = json.loads(line)
                k = e["key"]
                if e["event"] == "post":
                    pending.add(k)
                    self.posts[e["route"]] += 1
                else:
                    pending.remove(k)
                    if e["event"] == "ok":
                        if (
                            k in self.receipts
                            or sha(folder / (k + ".json")) != e["hash"]
                        ):
                            raise ValueError("Duplicate or changed response")
                        self.receipts[k] = e["hash"]
                        self.used += e["charge"]
            if pending:
                raise RuntimeError(
                    "Unresolved post requires a usage audit before resume"
                )

    def log(self, **event):
        with self.journal.open("a") as f:
            f.write(json.dumps(dict(utc=now().isoformat(), **event)) + "\n")

    def reserve(self, route, k):
        with self.lock:
            if self.stop.is_set():
                raise RuntimeError("Paused")
            if now() >= dt.datetime.fromisoformat(self.roster["deadline"]):
                raise RuntimeError("Outside collection window")
            if self.posts[route] >= self.roster["max_posts_per_route"]:
                raise RuntimeError("Attempt ceiling reached")
            # Buffer unseen upstream wrappers and completion-token overruns.
            amount = charge(route, dict(prompt_tokens=8192, completion_tokens=4096))
            if self.used + self.reserved + amount > self.roster["budget_micro_usd"]:
                raise RuntimeError("Insufficient remaining reference budget")
            self.reserved += amount
            self.posts[route] += 1
            self.log(event="post", key=k, route=route)
            return amount

    def send(self, route, index, task, token):
        row, prompt = task
        k = key_for(route, index)
        if k in self.receipts:
            return
        body = payload(route, prompt)
        for delay in (0, 5, 15, 45, 90):
            if self.stop.wait(delay):
                return
            pilot.quota(route.split("/")[0])
            reservation = self.reserve(route, k)
            start = time.monotonic()
            try:
                res = pilot.call("POST", "/v1/chat/completions", token, body)
            except RuntimeError as err:
                if str(err) not in {
                    f"9Router HTTP {s}, stopping" for s in (429, 502, 503, 504)
                }:
                    raise
                with self.lock:
                    self.log(event="transport", key=k, reason=str(err))
                    self.reserved -= reservation
                continue
            if res.get("model") not in (route, route.split("/")[1]):
                raise ValueError("Returned model mismatch")
            usage = {
                k: res["usage"].get(k) for k in ["prompt_tokens", "completion_tokens"]
            }
            cost = charge(route, usage)
            c = res["choices"][0]
            raw = c["message"].get("content") or ""
            record = dict(
                **row,
                index=index,
                route=route,
                resolved=res["model"],
                utc=now().isoformat(),
                request=digest(json.dumps(body, sort_keys=True)),
                response_hash=digest(raw),
                uci=parse(raw),
                refusal=bool(c["message"].get("refusal")),
                finish=c.get("finish_reason"),
                latency_ms=round((time.monotonic() - start) * 1000),
                usage=usage,
            )
            path = self.root / (k + ".json")
            save(path, record)
            with self.lock:
                self.reserved -= reservation
                self.used += cost
                self.receipts[k] = sha(path)
                self.log(event="ok", key=k, charge=cost, hash=self.receipts[k])
                if self.used > self.roster["budget_micro_usd"]:
                    raise RuntimeError("Metered usage exceeded reference budget")
                if len(self.receipts) % 50 == 0:
                    print(
                        "Completed",
                        len(self.receipts),
                        "reference units",
                        round(self.used / 1e6, 3),
                        flush=True,
                    )
            return
        raise RuntimeError("Transport retries exhausted")


def collect(root, roster, tasks, lanes=2):
    ledger = Ledger(root, roster)
    routes = roster["routes"]
    token = pilot.key()
    available = {r["id"] for r in pilot.call("GET", "/v1/models", token)["data"]}
    if not set(routes) <= available:
        raise RuntimeError("Pinned endpoint unavailable")

    def lane(r, offset, stage):
        try:
            for index, t in enumerate(tasks):
                if ledger.stop.is_set():
                    return
                if index % lanes == offset and t[0]["stage"] == stage:
                    ledger.send(r, index, t, token)
        except Exception:
            ledger.stop.set()
            raise

    for stage in (0, 1):
        with concurrent.futures.ThreadPoolExecutor(len(routes) * lanes) as pool:
            jobs = [
                pool.submit(lane, r, n, stage) for n in range(lanes) for r in routes
            ]
            for job in jobs:
                job.result()
        if len(ledger.receipts) < len(routes) * (960 if stage == 0 else 1216):
            raise RuntimeError("Incomplete stage")
    if set(ledger.receipts) != {key_for(r, i) for r in routes for i in range(1216)}:
        raise ValueError("Unexpected coverage")
    save(
        root / "sealed.json",
        dict(
            roster=sha(root / "roster.json"),
            journal=sha(ledger.journal),
            records=ledger.receipts,
        ),
    )
    print("Sealed", len(ledger.receipts), "responses")


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--pack", choices=PACKS, default="pair")
    cli.add_argument("--collect", action="store_true")
    cli.add_argument("--lanes", type=int, choices=(1, 2, 3, 4), default=2)
    args = cli.parse_args()
    tasks = core()
    if not args.collect:
        print(json.dumps(manifest(args.pack, tasks, now()), indent=2))
        return
    BASE.mkdir(exist_ok=True, parents=True)
    with (BASE / "collection.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        root = BASE / args.pack
        if (root / "sealed.json").exists():
            raise RuntimeError("Already collected")
        if any(
            (BASE / other / "roster.json").exists()
            for other in PACKS
            if other != args.pack
        ):
            raise RuntimeError("Existing roster differs")
        path = root / "roster.json"
        if not path.exists():
            save(path, manifest(args.pack, tasks, now()))
            (root / "roster.sha256").write_text(sha(path) + "\n")
        roster = json.loads(path.read_text())
        if sha(path) != (
            root / "roster.sha256"
        ).read_text().strip() or roster != manifest(
            args.pack, tasks, dt.datetime.fromisoformat(roster["start"])
        ):
            raise ValueError("Roster drift")
        collect(root, roster, tasks, args.lanes)


if __name__ == "__main__":
    main()
