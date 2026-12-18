"""Local 9Router pilot only. No redirects, aliases, model fallback or automatic retries."""

import argparse, concurrent.futures, datetime as dt, fcntl, http.client, json, os, sqlite3, time
from pathlib import Path
from design import OUT, WORK, digest, save, pilot, census, render, repeats

ROUTES = {"cc": "claude-haiku-5-5", "cx": "gpt-6-luna"}
HOME = Path.home() / ".9router"
BASE = "127.0.0.1"
PORT = 20128


def key():
    if os.getenv("CHESS960_GATEWAY_KEY"):
        return os.environ["CHESS960_GATEWAY_KEY"]
    db = sqlite3.connect((HOME / "db/data.sqlite").as_uri() + "?mode=ro", uri=True)
    try:
        return db.execute(
            "SELECT key FROM apiKeys WHERE isActive=1 LIMIT 1"
        ).fetchone()[0]
    finally:
        db.close()


def quota(provider):
    with (HOME / "plan-quota/quota.jsonl").open("rb") as f:
        f.seek(max(0, os.fstat(f.fileno()).st_size - 65536))
        info = json.loads(f.read().splitlines()[-1])
    age = time.time() - dt.datetime.fromisoformat(info["utc"]).timestamp()
    if not 0 <= age <= 3600:
        raise RuntimeError("Stale quota monitor")
    target = {"cc": "claude", "cx": "codex"}[provider]
    windows = [
        q
        for p in info["plans"]
        if p["provider"] == target
        for name, q in p["quotas"].items()
        if "fable" not in name and not q.get("unlimited")
    ]
    if not windows or any(
        (q["total"] - q["used"]) / q["total"] < 0.25 for q in windows
    ):
        raise RuntimeError("Unavailable or low quota")


def call(method, path, token, body=None):
    conn = http.client.HTTPConnection(BASE, PORT, timeout=90)
    try:
        conn.request(
            method,
            path,
            json.dumps(body) if body else None,
            {"Authorization": "Bearer " + token, "Content-Type": "application/json"},
        )
        r = conn.getresponse()
        if r.status != 200:
            raise RuntimeError(f"9Router HTTP {r.status}, stopping")
        return json.loads(r.read())
    finally:
        conn.close()


def payload(provider, r):
    return dict(
        model=provider + "/" + ROUTES[provider],
        max_tokens=512,
        stream=False,
        reasoning_effort="none",
        messages=[{"role": k, "content": r[k]} for k in ("system", "user")],
    )


def run(provider, limit, study="pilot", lane=0, lanes=1):
    if (OUT / (study + "-" + provider + ".jsonl")).exists():
        print("Already archived", study, provider)
        return
    path = OUT / study / provider
    path.mkdir(parents=True, exist_ok=True)
    token = key()
    if provider + "/" + ROUTES[provider] not in {
        x["id"] for x in call("GET", "/v1/models", token)["data"]
    }:
        raise RuntimeError("Pinned route unavailable")
    plan = json.loads((OUT / (study + "-plan.json")).read_text())
    requests = json.loads((WORK / (study + "-requests.json")).read_text())
    if {r["id"]: digest(r["system"] + "\n" + r["user"]) for r in requests} != plan:
        raise RuntimeError("Changed plan")
    if study == "panel":
        from panel import items

        if set(plan) != {x["id"] for x in items()}:
            raise RuntimeError("Panel ID drift")
    elif study != "rules" and set(plan) != {
        x["id"] for x in {"pilot": pilot, "census": census, "repeats": repeats}[study]()
    }:
        raise RuntimeError("Unexpected pilot IDs")
    for j, r in enumerate(requests[:limit]):
        if j % lanes != lane:
            continue
        dest = path / (r["id"] + ".json")
        body = payload(provider, r)
        request_hash = digest(json.dumps(body, sort_keys=True))
        if dest.exists():
            if json.loads(dest.read_text())["request"] != request_hash:
                raise RuntimeError("Request drift")
            continue
        quota(provider)
        start = time.monotonic()
        for delay in (0, 5, 15, 45, 90):
            if delay:
                time.sleep(delay)
                quota(provider)
            try:
                result = call("POST", "/v1/chat/completions", token, body)
                break
            except RuntimeError as error:
                if str(error) not in {
                    f"9Router HTTP {k}, stopping" for k in (429, 502, 503, 504)
                }:
                    raise
                print("Transport error", provider, r["id"], str(error), flush=True)
        else:
            raise RuntimeError("Panel transport unavailable")
        resolved = result.get("model")
        if resolved not in (ROUTES[provider], body["model"]):
            raise RuntimeError(f"Unexpected model {resolved!r}, stopping")
        c = result["choices"][0]
        raw = c["message"].get("content") or ""
        try:
            parsed = json.loads(raw)
            uci = (
                parsed["uci"]
                if isinstance(parsed, dict)
                and set(parsed) == {"uci"}
                and isinstance(parsed["uci"], str)
                else None
            )
        except ValueError:
            uci = None
        answer = None
        if study == "rules":
            try:
                value = json.loads(raw)
                if (
                    isinstance(value, dict)
                    and set(value) == {"legal"}
                    and type(value["legal"]) is bool
                ):
                    answer = value["legal"]
            except ValueError:
                pass
        usage = {
            k: v
            for k, v in (result.get("usage") or {}).items()
            if k
            in (
                "prompt_tokens",
                "completion_tokens",
                "total_tokens",
                "completion_tokens_details",
                "prompt_tokens_details",
            )
        }
        save(
            dest,
            dict(
                id=r["id"],
                route=body["model"],
                resolved=resolved,
                prompt=plan[r["id"]],
                request=request_hash,
                utc=dt.datetime.now(dt.UTC).isoformat(),
                latency_ms=round(1000 * (time.monotonic() - start)),
                response_hash=digest(raw),
                **({"legal": answer} if study == "rules" else {"uci": uci}),
                finish=c.get("finish_reason"),
                usage=usage,
            ),
        )
        if j % 20 == 0:
            print(provider, j + 1, uci, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "--limit", type=int, required=True, choices=range(1, 929), metavar="1..928"
    )
    g = p.add_mutually_exclusive_group()
    g.add_argument("--census", action="store_true")
    g.add_argument("--repeats", action="store_true")
    p.add_argument("--lanes", type=int, default=1, choices=(1, 2, 3))
    p.add_argument("--route", choices=ROUTES)
    args = p.parse_args()
    study = "census" if args.census else "repeats" if args.repeats else "pilot"
    WORK.mkdir(exist_ok=True)
    with (WORK / (study + ".lock")).open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.census:
            req = render(census(), "census")
            plan = {r["id"]: digest(r["system"] + "\n" + r["user"]) for r in req}
            dest = OUT / "census-plan.json"
            if dest.exists() and plan != json.loads(dest.read_text()):
                raise RuntimeError("Frozen plan changed")
            save(dest, plan)
        with concurrent.futures.ThreadPoolExecutor(2 * args.lanes) as pool:
            tasks = [
                pool.submit(run, k, args.limit, study, i, args.lanes)
                for k in ROUTES
                if not args.route or args.route == k
                for i in range(args.lanes)
            ]
            for task in tasks:
                task.result()
