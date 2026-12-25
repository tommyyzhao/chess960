"""Exploratory full-game arena, separate from the sealed opening study."""

import argparse, concurrent.futures, datetime as dt, fcntl, http.client, itertools, json, os, secrets, shutil, sqlite3, subprocess, sys, threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from design import ROOT, OUT, WORK, save, digest
from reference import sha
import pilot

# v4 cohort: Claude 5.6 vs Gemini 4, head-to-head only (stage 1).
BASE = WORK / "arena-v4"
RAW = Path.home() / "Projects/private-archives/opensource/chess960/evidence/arena-gemini-h2h-20261224/raw"
GATEWAY = ("127.0.0.1", 20130)
EFFORT = "low"  # lowest level every route accepts (Astra rejects "none")
MAX_TOKENS = 32768  # leaderboard ceiling; a move never needs more
# 9router usage quirks, measured 13 Dec 2026:
# every prompt_tokens carries a flat +2,000 (chunk 5330.js, `prompt_tokens+=2e3`),
# and non-streamed gaip replies put thinking tokens in prompt_tokens, not
# completion_tokens. Google bills thinking as output.
USAGE_PAD = 2000


def quota(provider):
    # pilot.quota skips plans with no reading; pilot.py is hash-frozen, so block here.
    last = (pilot.HOME / "plan-quota/quota.jsonl").read_bytes().splitlines()[-1]
    target = {"cc": "claude", "cx": "codex"}[provider]
    if not all(p.get("quotas") for p in json.loads(last)["plans"] if p["provider"] == target):
        raise RuntimeError("Missing quota reading")
    pilot.quota(provider)


def tokens(route, usage):
    reasoning = (usage.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0
    x, y = usage.get("prompt_tokens"), usage.get("completion_tokens")
    if type(x) != int or type(y) != int:
        raise ValueError("No metering")
    x -= USAGE_PAD
    if route.startswith("gaip/"):
        x, y = x - reasoning, y + reasoning
    if x <= 0:
        raise ValueError("Gateway usage accounting changed")
    return dict(prompt_tokens=x, completion_tokens=y)
# Reference USD per 1M input/output tokens, for the cap only: every route here is
# subscription. The 5.6 rates are assumed equal to 5.5.
RATES = {
    "cc/claude-opus-5-6": [4, 20],
    "cc/claude-sonnet-5-6": [3, 15],
    "gaip/gemini-4-neon": [3, 15],
    "gaip/gemini-4-hydrogen": [1.5, 7.5],
}
NAMES = list(RATES)
NEW = []  # no engine games in this cohort
PAIRS = [(NAMES[0], NAMES[2]), (NAMES[1], NAMES[3])]
STARTS = 5  # openings per pairing, both colors each
ENGINES = {
    "sf1320": "Stockfish-Elo1320-10000n",
    "sf1600": "Stockfish-Elo1600-10000n",
    "sf1900": "Stockfish-Elo1900-10000n",
    "fsf1200": "FSF-Elo1200-10000n",
    "fsf900": "FSF-Elo900-10000n",
}
CAP = 0  # micro-USD reference budget, set from --budget


def first(stage):
    n = 2 * len(NEW)  # stage 0: n engine games, 1: head-to-heads, then n each
    return [0, n][stage] if stage < 2 else (stage - 1) * n + len(PAIRS) * STARTS * 2


def read(path):
    return json.loads(path.read_text())


def name(r):
    return ENGINES[r] if r in ENGINES else f"{r}({EFFORT})"


def key():
    db = sqlite3.connect(
        (Path.home() / ".9router-bench/db/data.sqlite").as_uri() + "?mode=ro", uri=True
    )
    try:
        return db.execute("SELECT key FROM apiKeys WHERE isActive=1 LIMIT 1").fetchone()[0]
    finally:
        db.close()


def call(method, path, token, body=None):
    # Non-streaming calls die at the gateway's 60 s header timeout on long
    # thinking turns, so stream upstream and rebuild one chat.completion.
    # gaip streams stall after the first thinking chunk, so gaip goes unstreamed.
    stream = bool(body) and body["model"].startswith("cc/")
    conn = http.client.HTTPConnection(*GATEWAY, timeout=300)  # per read
    try:
        if stream:
            body = body | dict(stream=True, stream_options=dict(include_usage=True))
        conn.request(
            method,
            path,
            json.dumps(body) if body else None,
            {"Authorization": "Bearer " + token, "Content-Type": "application/json"},
        )
        r = conn.getresponse()
        if r.status != 200:
            raise RuntimeError(f"9Router HTTP {r.status}, stopping")
        return assemble(r) if stream else json.loads(r.read())
    finally:
        conn.close()


def assemble(lines):
    model = usage = finish = None
    content, refusal = [], []
    for line in lines:
        line = line.strip()
        if not line.startswith(b"data:"):
            continue
        data = line[5:].strip()
        if data == b"[DONE]":
            break
        chunk = json.loads(data)
        model = chunk.get("model") or model
        usage = chunk.get("usage") or usage
        for c in chunk.get("choices") or []:
            d = c.get("delta") or {}
            content.append(d.get("content") or "")
            refusal.append(d.get("refusal") or "")
            finish = c.get("finish_reason") or finish
    msg = dict(role="assistant", content="".join(content))
    if any(refusal):
        msg["refusal"] = "".join(refusal)
    return dict(
        object="chat.completion",
        model=model,
        usage=usage or {},
        choices=[dict(index=0, finish_reason=finish, message=msg)],
    )


def price(route, usage):
    x, y = usage["prompt_tokens"], usage["completion_tokens"]
    if type(x) != int or type(y) != int or x <= 0 or y < 0:
        raise ValueError("No metering")
    a, b = RATES[route]
    return a * x + b * y


def validate(f, body):
    r = body["model"]
    if (
        r not in RATES
        or r not in (f["white"], f["black"])
        or body.get("reasoning_effort") != EFFORT
        or body.get("temperature") is not None
        or body.get("stream") is not False
        or body.get("max_tokens") != MAX_TOKENS
        or set(body)
        - {
            "messages",
            "temperature",
            "model",
            "reasoning_effort",
            "max_tokens",
            "stream",
        }
    ):
        raise ValueError("Settings mismatch")
    return r


def config():
    files = [
        "baml_src/ns_research/matches.baml",
        "baml_src/ns_game/game.baml",
        "baml_src/ns_agents/players.baml",
        "bridge/chess_bridge.py",
        "results/calibration/anchors_10000n.json",
        "baml_src/ns_eval/eval.baml",
        "research/output/split.json",
    ]
    return dict(
        rates=RATES,
        quota_floor=0.25,
        effort=EFFORT,
        max_tokens=MAX_TOKENS,
        gateway=list(GATEWAY),
        engines=ENGINES,
        hashes={p: sha(ROOT / p) for p in files},
        binaries={e: sha(shutil.which(e)) for e in ["stockfish", "fairy-stockfish"]},
        baml=subprocess.check_output(["baml", "--version"], text=True).strip(),
    )


def fixtures(stage):
    # Paired games: both colors on one start. Engine stages share one start per
    # stage; the round robin gives each pairing its own start (public[64:]) so no
    # single board drives the head-to-head results.
    public = read(OUT / "split.json")["public"]
    pos = public[stage]
    if stage == 1:
        return [
            dict(position=public[64 + STARTS * k + j], white=w, black=b)
            for k, (x, y) in enumerate(PAIRS)
            for j in range(STARTS)
            for w, b in [(x, y), (y, x)]
        ]
    else:
        pairs = []
        for r in NEW:
            anchor = "sf1320"
            if stage >= 2:
                outcomes = []
                for path in sorted(
                    BASE.glob("[0-9]*.fixture"), key=lambda p: int(p.stem)
                ):
                    if int(path.stem) >= first(stage):
                        continue
                    f = read(path)
                    if r not in (f["white"], f["black"]) or not {
                        f["white"],
                        f["black"],
                    }.intersection(ENGINES):
                        continue
                    g = read(path.with_suffix(".json"))
                    outcomes.append(
                        (
                            f["black"] if f["white"] == r else f["white"],
                            0.5 if g["winner"] == "draw" else int(f[g["winner"]] == r),
                        )
                    )
                ladder = ["fsf900", "fsf1200", "sf1320", "sf1600", "sf1900"]
                last = ladder.index(outcomes[-1][0])
                score = outcomes[-1][1] + outcomes[-2][1]
                anchor = ladder[max(0, min(len(ladder) - 1, last + (score > 1) - (score < 1)))]
            pairs.append((r, anchor))
    return [
        dict(position=pos, white=w, black=b)
        for a, b in pairs
        for w, b in [(a, b), (b, a)]
    ]


class Ledger:
    def __init__(self, path):
        self.path = path
        self.stop = threading.Event()
        self.lock = threading.Lock()
        self.spent = self.reserved = self.seq = 0
        self.failed = set()
        pending = set()
        if path.exists():
            for line in path.read_text().splitlines():
                e = json.loads(line)
                if e["event"] == "post":
                    self.seq += 1
                    if e["id"] != self.seq:
                        raise ValueError("Sequence mismatch")
                    pending.add(e["id"])
                else:
                    pending.remove(e["id"])
                    if e["event"] == "ok":
                        if price(e["route"], e["usage"]) != e["cost"]:
                            raise ValueError("Bad charge")
                        self.spent += e["cost"]
                    elif e["event"] != "transport":
                        raise ValueError("Invalid event")
        if pending:
            raise RuntimeError("Reconcile interrupted requests before continuing")

    def log(self, event, **kw):
        with self.path.open("a") as h:
            h.write(
                json.dumps(
                    dict(utc=dt.datetime.now(dt.UTC).isoformat(), event=event, **kw)
                )
                + "\n"
            )
            h.flush()
            os.fsync(h.fileno())

    def post(self, game, r, body, token):
        for delay in [0, 5, 15, 30, 60, 120]:
            if self.stop.wait(delay):
                raise RuntimeError("Guard paused")
            if r.startswith("cc/"):
                quota("cc")  # subscription headroom; gaip is pay-as-you-go
            reserve = price(r, dict(prompt_tokens=12288, completion_tokens=MAX_TOKENS))
            with self.lock:
                if self.stop.is_set() or self.spent + self.reserved + reserve > CAP:
                    self.stop.set()
                    raise RuntimeError("Reference budget stop")
                self.seq += 1
                seq = self.seq
                self.reserved += reserve
                self.log(
                    "post",
                    id=seq,
                    game=game,
                    route=r,
                    request=digest(json.dumps(body, sort_keys=True)),
                )
            try:
                res = call("POST", "/v1/chat/completions", token, body)
            except (RuntimeError, OSError, json.JSONDecodeError) as e:
                if isinstance(e, RuntimeError) and str(e) not in {
                    f"9Router HTTP {k}, stopping" for k in [429, 502, 503, 504]
                }:
                    raise
                with self.lock:
                    self.reserved -= reserve
                    self.log("transport", id=seq, game=game, reason=str(e))
                continue
            if res.get("model") not in [r, r.split("/")[1]]:
                raise ValueError("Model substitution")
            # Full request and reply on disk, so failed attempts can be read later.
            RAW.mkdir(parents=True, exist_ok=True)
            (RAW / f"{seq}.json").write_text(
                json.dumps(dict(game=game, request=body, response=res))
            )
            u = tokens(r, res["usage"])
            # BAML game logs see corrected counts; the raw file keeps the original.
            details = res["usage"].get("completion_tokens_details")
            res = res | dict(usage=u | dict(total_tokens=sum(u.values())))
            if details:
                res["usage"]["completion_tokens_details"] = details
            charge = price(r, u)
            with self.lock:
                self.spent += charge
                self.reserved -= reserve
                self.log(
                    "ok",
                    id=seq,
                    game=game,
                    route=r,
                    resolved=res["model"],
                    usage=u,
                    cost=charge,
                    response=digest(json.dumps(res["choices"], sort_keys=True)),
                    finish=res["choices"][0].get("finish_reason"),
                )
                if self.spent > CAP:
                    self.stop.set()
                if seq % 100 == 0:
                    print("Attempts", seq, "meter", self.spent / 1e6, flush=True)
            # The game needs the chosen action only.
            for c in res["choices"]:
                msg = c["message"]
                c["message"] = {
                    k: msg[k] for k in ("content", "role", "refusal") if k in msg
                }
            return res
        raise RuntimeError("Retries exhausted")


class Guard(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_POST(self):
        s = self.server
        job = s.jobs.get(self.headers.get("Authorization"))
        if self.path != "/v1/chat/completions" or job is None or s.ledger.stop.is_set():
            self.send_error(403)
            return
        i, f = job
        try:
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            r = validate(f, body)
            payload = json.dumps(s.ledger.post(i, r, body, s.token)).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
        except Exception as e:
            s.ledger.stop.set()
            s.ledger.failed.add(i)
            print(
                "Guard stopped",
                i,
                type(e).__name__,
                str(e) if isinstance(e, (RuntimeError, ValueError)) else "",
                flush=True,
            )
            self.send_error(403)


def play(s, i, f):
    if s.ledger.stop.is_set():
        return
    secret = secrets.token_urlsafe(32)
    creds = "Bearer " + secret
    s.jobs[creds] = (i, f)
    env = {
        k: os.environ[k] for k in ("PATH", "HOME", "TMPDIR", "LANG") if k in os.environ
    }
    env.update(
        TRIAL_TOKEN=secret,
        TRIAL_GUARD_PORT=str(s.server_port),
        CHESS960_CAPTURE_THINKING="false",
        BAML_TELEMETRY="low",  # the guard proxy already saves raw replies
    )
    try:
        with (BASE / f"{i}.log").open("a") as h:
            proc = subprocess.run(
                ["baml", "run", "-e", f"root.research.play_fixture({i})"],
                cwd=ROOT,
                env=env,
                stdout=h,
                stderr=h,
            )
        path = BASE / f"{i}.json"
        if proc.returncode or not path.exists() or i in s.ledger.failed:
            s.ledger.stop.set()
            raise RuntimeError(f"Interrupted game {i}")
        g = read(path)
        if (
            any(name(f[k]) != g[k + "_name"] for k in ["white", "black"])
            or g["position_id"] != f["position"]
        ):
            raise ValueError("Identity mismatch")
        print("Finished", i, g["plies_played"], g["reason"], flush=True)
    finally:
        del s.jobs[creds]


def stage_run(stage, workers):
    start = first(stage)
    if any(not (BASE / f"{i}.json").exists() for i in range(start)):
        raise RuntimeError("Prior stage incomplete")
    plan = fixtures(stage)
    s = ThreadingHTTPServer(("127.0.0.1", 0), Guard)
    s.jobs = {}
    s.token = key()
    s.ledger = Ledger(BASE / "meter.jsonl")
    # ponytail: fixed $12 headroom so a started stage can finish (pilot: ~$0.5/game,
    # 2n games per stage); derive from observed per-game cost if rosters grow.
    if CAP - s.ledger.spent < 12_000_000:
        raise RuntimeError("Budget too low to finish another stage")
    if not set(RATES) <= {x["id"] for x in call("GET", "/v1/models", s.token)["data"]}:
        raise RuntimeError("Model unavailable")
    jobs = []
    for i, f in enumerate(plan, start):
        path = BASE / f"{i}.fixture"
        if path.exists() and read(path) != f:
            raise ValueError("Fixture mismatch")
        if not path.exists():
            save(path, f)
        if not path.with_suffix(".json").exists():
            jobs.append((i, f))
    threading.Thread(target=s.serve_forever, daemon=True).start()
    try:
        with concurrent.futures.ThreadPoolExecutor(workers) as pool:
            tasks = [pool.submit(play, s, i, f) for i, f in jobs]
            for t in tasks:
                t.result()
        if s.ledger.stop.is_set():
            raise RuntimeError("Gateway paused")
    finally:
        s.shutdown()
        s.server_close()
    print("Stage", stage, "meter", s.ledger.spent / 1e6, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", type=int, choices=range(24))
    parser.add_argument("--collect", action="store_true")
    parser.add_argument("--workers", type=int, choices=range(1, 13), default=8)
    parser.add_argument("--budget", type=float, help="reference USD cap for --collect")
    a = parser.parse_args()
    if a.collect and not a.budget:
        parser.error("--collect needs --budget")
    CAP = round((a.budget or 0) * 1e6)
    os.umask(0o077)
    BASE.mkdir(parents=True, exist_ok=True)
    if not a.collect:
        print(fixtures(a.stage))
        sys.exit()
    with (BASE / "run.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        p = BASE / "configuration.json"
        if not p.exists():
            save(p, config())
        if read(p) != config():
            raise ValueError("Configuration drift")
        stage_run(a.stage, a.workers)
