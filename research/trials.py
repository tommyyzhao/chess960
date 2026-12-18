"""Run BAML trials through an authenticated, loopback-only metering guard."""

import argparse, concurrent.futures, datetime as dt, fcntl, json, os, secrets, shutil, subprocess, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from design import ROOT, OUT, WORK, digest, save, SEED
from diagnostics import schedule
from pilot import ROUTES, key, quota, call
from reference import sha

PLAN = OUT / "trial-plan.json"
DIR = WORK / "trials"


def plan():
    tasks = schedule()
    if json.loads((OUT / "schedule.json").read_text()) != tasks:
        raise ValueError("unexpected schedule")
    controls = [
        dict(position=518, side=s, engine_elo=e, nodes=10000, stop_ply=16)
        for s in ("white", "black")
        for e in (900, 1200)
        for _ in range(4)
    ]
    return tasks + controls


def route(p):
    return p + "/" + ROUTES[p]


def dest(p, i, t):
    return (
        DIR
        / route(p).replace("/", "__")
        / f"{i}_{t['position']}_{t['side']}_{t['engine_elo']}_{t['nodes']}_{t['stop_ply']}.json"
    )


def logpath(p, i):
    return DIR / "meter" / f"{p}-{i}.jsonl"


def check_body(p, body):
    if (
        body.get("model") != route(p)
        or body.get("stream") is not False
        or body.get("reasoning_effort") != "none"
        or body.get("max_tokens") != 512
        or body.get("temperature") != (0 if p == "cc" else None)
        or set(body)
        - {
            "model",
            "stream",
            "reasoning_effort",
            "max_tokens",
            "temperature",
            "messages",
        }
    ):
        raise ValueError("trial settings changed")


class Guard(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_POST(self):
        auth = self.headers.get("Authorization", "")
        job = self.server.active.get(auth)
        if self.path != "/v1/chat/completions" or not job or self.server.stop.is_set():
            self.send_error(403)
            return
        p, i = job
        try:
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            check_body(p, body)
            quota(p)
            start = time.monotonic()
            for delay in (0, 5, 15):
                if delay:
                    time.sleep(delay)
                    quota(p)
                try:
                    r = call("POST", self.path, self.server.token, body)
                    break
                except RuntimeError as e:
                    if str(e) not in {
                        f"9Router HTTP {k}, stopping" for k in (429, 502, 503, 504)
                    }:
                        raise
                    print("Transient", p, i, str(e), flush=True)
            else:
                self.send_error(503)
                return
            if r.get("model") not in [route(p), ROUTES[p]]:
                raise ValueError("model mismatch")
            usage = r.get("usage") or {}
            row = dict(
                utc=dt.datetime.now(dt.UTC).isoformat(),
                ms=round(1000 * (time.monotonic() - start)),
                request=digest(json.dumps(body, sort_keys=True)),
                response=digest(json.dumps(r["choices"], sort_keys=True)),
                resolved=r["model"],
                input=usage.get("prompt_tokens"),
                output=usage.get("completion_tokens"),
            )
            with logpath(p, i).open("a") as f:
                f.write(json.dumps(row) + "\n")
            data = json.dumps(r).encode()
        except Exception as ex:
            self.server.stop.set()
            print(
                "Guard stopped",
                p,
                i,
                type(ex).__name__,
                str(ex) if isinstance(ex, RuntimeError) else "",
                flush=True,
            )
            self.send_error(403)
            return
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


def run(workers, limit, provider=None):
    if (OUT / "trials.json").exists():
        print("Trials already archived")
        return
    tasks = plan()
    if PLAN.exists() and tasks != json.loads(PLAN.read_text()):
        raise ValueError("plan drift")
    if not PLAN.exists():
        save(PLAN, tasks)
    (DIR / "meter").mkdir(exist_ok=True, parents=True)
    files = [
        ROOT / "baml_src/ns_research/schedule.baml",
        ROOT / "baml_src/ns_game/game.baml",
        ROOT / "baml_src/ns_agents/players.baml",
        ROOT / "bridge/chess_bridge.py",
        PLAN,
    ]
    meta = {x.name: sha(x) for x in files}
    meta["engine"] = sha(shutil.which("fairy-stockfish"))
    meta["baml"] = subprocess.check_output(["baml", "--version"], text=True).strip()
    freeze = DIR / "settings.json"
    if freeze.exists() and json.loads(freeze.read_text()) != meta:
        raise ValueError("configuration drift")
    if not freeze.exists():
        save(freeze, meta)
    order = sorted(range(len(tasks)), key=lambda i: digest(f"{SEED}:dispatch:{i}"))[
        :limit
    ]
    jobs = [
        (p, i)
        for i in order
        for p in ROUTES
        if (provider is None or provider == p) and not dest(p, i, tasks[i]).exists()
    ]
    if not jobs:
        return
    token = key()
    available = {x["id"] for x in call("GET", "/v1/models", token)["data"]}
    for p in set(j[0] for j in jobs):
        quota(p)
        if route(p) not in available:
            raise RuntimeError("pinned model absent")
    server = ThreadingHTTPServer(("127.0.0.1", 0), Guard)
    server.token = token
    server.active = {}
    server.stop = threading.Event()
    threading.Thread(target=server.serve_forever, daemon=True).start()

    def one(job):
        p, i = job
        with (DIR / f"{p}-{i}.lock").open("w") as lease:
            fcntl.flock(lease, fcntl.LOCK_EX)
            play(job)

    def play(job):
        if server.stop.is_set():
            return
        p, i = job
        if dest(p, i, tasks[i]).exists():
            return
        password = secrets.token_urlsafe(32)
        auth = "Bearer " + password
        server.active[auth] = job
        try:
            env = {
                k: os.environ[k]
                for k in ("HOME", "PATH", "TMPDIR", "LANG")
                if k in os.environ
            }
            env.update(TRIAL_TOKEN=password, TRIAL_GUARD_PORT=str(server.server_port))
            with (DIR / f"{p}-{i}.log").open("w") as f:
                proc = subprocess.run(
                    [
                        "baml",
                        "run",
                        "-e",
                        f'root.research.play_trial({i}, "{route(p)}")',
                    ],
                    env=env,
                    stdout=f,
                    stderr=f,
                    cwd=ROOT,
                )
            if proc.returncode or not dest(p, i, tasks[i]).exists():
                server.stop.set()
                raise RuntimeError(f"failed trial {p} {i}")
            g = json.loads(dest(p, i, tasks[i]).read_text())
            print(p, i, len(g["plies"]), g.get("reason", "censored"), flush=True)
        finally:
            del server.active[auth]

    try:
        with concurrent.futures.ThreadPoolExecutor(workers) as pool:
            list(pool.map(one, jobs))
        if server.stop.is_set():
            raise RuntimeError("collection interrupted")
    finally:
        server.shutdown()
        server.server_close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--provider", choices=ROUTES)
    parser.add_argument("--workers", type=int, choices=range(1, 13), default=6)
    parser.add_argument("--limit", type=int, choices=range(1, 145), default=144)
    args = parser.parse_args()
    WORK.mkdir(exist_ok=True)
    locks = []
    for p in ROUTES:
        if not args.provider or p == args.provider:
            f = (WORK / f"trials-{p}.lock").open("w")
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            locks.append(f)
    run(args.workers, args.limit, args.provider)
