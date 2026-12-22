"""Lichess bot that plays one benchmark anchor engine, unchanged, against human Chess960 challengers.

The engine call is the bridge's own EnginePool.play with the arena's settings (10,000 nodes,
Threads=1, Hash=64, UCI_LimitStrength), so the Lichess rating applies to the same player the
LLMs faced. Accepts real-time Chess960 from humans, or from bots whose recent rated Chess960 games
were mostly against humans (so their rating is human-anchored). Also accepts standard chess from
humans at 3+ minutes: challengers rarely have an established Chess960 rating, but do have a standard one.

  bridge/.venv/bin/python research/lichess/anchor_bot.py sf1320 --token-file ~/.config/fischerbench/lichess.token
"""

import argparse
import json
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import chess

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "bridge"))
from chess_bridge import EnginePool  # noqa: E402

API = "https://lichess.org"
ANCHORS = {  # name -> (engine kind, UCI_Elo); must match ns_research/matches.baml
    "sf1320": ("stockfish", 1320),
    "sf1600": ("stockfish", 1600),
    "fsf1200": ("fairy-stockfish", 1200),
    "fsf900": ("fairy-stockfish", 900),
}
NODES = 10000
MIN_STANDARD_CLOCK = 180  # seconds, initial time; shorter games mostly measure flagging
MAX_GAMES = 4  # ponytail: fixed concurrency cap; raise if humans queue up
BOT_SAMPLE, BOT_MIN_GAMES, BOT_MIN_HUMAN = 100, 20, 0.5  # a bot needs >=20 of its last 100 rated 960 games, >=50% vs humans
BOT_SHARE = {}  # bot id -> (human games, games) from the check, copied into its game records
OUT = Path.home() / "Projects/private-archives/chess960/evidence/lichess-anchor-20261213"
TOKEN = ME = ""
ACTIVE = set()
LOCK = threading.Lock()


def log(msg):
    print(time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), msg, flush=True)


def open_(path, form=None, stream=False):
    data = None if form is None else urllib.parse.urlencode(form).encode()
    r = urllib.request.Request(
        API + path,
        data=data,
        headers={"Authorization": f"Bearer {TOKEN}", "User-Agent": "fischerbench-anchor"} | ({"Accept": "application/x-ndjson"} if stream else {}),
    )
    return urllib.request.urlopen(r, timeout=60 if stream else 30)  # streams keepalive ~6 s


def post(path, form=None):
    for _ in range(3):
        try:
            return json.loads(open_(path, form or {}).read() or b"{}")
        except urllib.error.HTTPError as e:
            log(f"POST {path} -> {e.code} {e.read()[:200]!r}")
            if e.code != 429:
                return None
            time.sleep(60)


def lines(path):
    with open_(path, stream=True) as r:
        for raw in r:
            if raw.strip():
                yield json.loads(raw)


def human_share(uid):
    """(games vs humans, games) over uid's last BOT_SAMPLE rated Chess960 games."""
    human = n = 0
    for g in lines(f"/api/games/user/{uid}?max={BOT_SAMPLE}&rated=true&perfType=chess960&moves=false"):
        opp = [p for p in g["players"].values() if p.get("user", {}).get("id") != uid]
        n += 1
        human += bool(opp and "user" in opp[0] and opp[0]["user"].get("title") != "BOT")
    return human, n


def bot_ok(uid):
    try:
        BOT_SHARE[uid] = human_share(uid)
    except Exception as e:
        log(f"human_share {uid}: {e!r}")
        return False
    h, n = BOT_SHARE[uid]
    return n >= BOT_MIN_GAMES and h >= BOT_MIN_HUMAN * n


def on_challenge(c):
    uid = c["challenger"]["id"]
    if uid == ME:
        return
    standard = c["variant"]["key"] == "standard"
    bot = c["challenger"].get("title") == "BOT"
    reason = (
        "variant" if c["variant"]["key"] not in ("chess960", "standard")
        else "timeControl" if c["timeControl"]["type"] != "clock"
        else "noBot" if standard and bot
        else "tooFast" if standard and c["timeControl"]["limit"] < MIN_STANDARD_CLOCK
        else "later" if len(ACTIVE) >= MAX_GAMES
        else "noBot" if bot and not bot_ok(uid)
        else None
    )
    share = f" human={BOT_SHARE[uid][0]}/{BOT_SHARE[uid][1]}" if bot and uid in BOT_SHARE else ""
    log(f"challenge {c['id']} from {uid} {c['variant']['key']} {c['speed']} rated={c['rated']}{share} -> {reason or 'accept'}")
    if reason:
        post(f"/api/challenge/{c['id']}/decline", {"reason": reason})
    else:
        post(f"/api/challenge/{c['id']}/accept")


def play(gid, kind, elo):
    pool, rec, color, fen, done = EnginePool(), {"id": gid, "anchor": ARGS.anchor, "moves": []}, None, None, -1
    try:
        for ev in lines(f"/api/bot/game/stream/{gid}"):
            if ev["type"] == "gameFull":
                color = "white" if ev["white"].get("id") == ME else "black"
                fen, rec["header"] = ev["initialFen"], {k: ev[k] for k in ("white", "black", "variant", "speed", "rated", "clock") if k in ev}
                state = ev["state"]
                opp = ev["black" if color == "white" else "white"]
                if opp.get("id") in BOT_SHARE:
                    rec["opponent_human_share"] = BOT_SHARE[opp["id"]]
                post(f"/api/bot/game/{gid}/chat", {"room": "player", "text": "FischerBench research bot: a fixed engine setting, used to put our LLM ratings on a human scale. Good luck!"})
            elif ev["type"] == "gameState":
                state = ev
            else:
                continue
            if state["status"] != "started":
                rec["result"] = {k: state.get(k) for k in ("status", "winner")}
                break
            moves = state["moves"].split()
            board = chess.Board(None if fen == "startpos" else fen, chess960=True)
            for m in moves:
                board.push_uci(m)
            if ("white" if board.turn else "black") != color or len(moves) == done:
                continue
            t = time.monotonic()
            mv = pool.play(board, kind, 0, 0, uci_elo=elo, nodes=NODES)
            done = len(moves)
            uci = board.uci(mv, chess960=rec["header"]["variant"]["key"] == "chess960")  # standard castling is e1g1, not e1h1
            post(f"/api/bot/game/{gid}/move/{uci}")
            rec["moves"].append({"ply": done, "uci": uci, "ms": round((time.monotonic() - t) * 1000)})
    except Exception as e:  # keep the bot alive; the game record notes the failure
        rec["error"] = repr(e)
        log(f"game {gid}: {e!r}")
    finally:
        pool.close()
        with LOCK:
            ACTIVE.discard(gid)
        time.sleep(3)
        try:
            (OUT / "games" / f"{gid}.pgn").write_bytes(open_(f"/game/export/{gid}?clocks=true").read())
        except Exception as e:
            rec["pgn_error"] = repr(e)
        (OUT / "games" / f"{gid}.json").write_text(json.dumps(rec))
        log(f"game {gid} saved {rec.get('result')}")


def main():
    global TOKEN, ME
    TOKEN = Path(ARGS.token_file).expanduser().read_text().strip()
    acct = json.loads(open_("/api/account").read())
    ME = acct["id"]
    if ARGS.upgrade:  # one-way: Lichess only allows it for accounts with zero games
        if acct.get("count", {}).get("all", 0):
            sys.exit(f"{ME} has played games; Lichess will refuse the bot upgrade")
        print(post("/api/bot/account/upgrade"))
        return
    if acct.get("title") != "BOT":
        sys.exit(f"{ME} is not a bot account yet; run with --upgrade first")
    kind, elo = ANCHORS[ARGS.anchor]
    (OUT / "games").mkdir(parents=True, exist_ok=True)
    log(f"online as {ME}: {ARGS.anchor} = {kind} UCI_Elo {elo}, {NODES} nodes, Threads=1, Hash=64")
    while True:
        try:
            for ev in lines("/api/stream/event"):
                if ev["type"] == "challenge":
                    on_challenge(ev["challenge"])
                elif ev["type"] == "gameStart":
                    gid = ev["game"]["gameId"]
                    with LOCK:
                        if gid in ACTIVE:
                            continue
                        ACTIVE.add(gid)
                    threading.Thread(target=play, args=(gid, kind, elo), daemon=True).start()
        except Exception as e:
            log(f"event stream: {e!r}; reconnecting")
            time.sleep(10)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("anchor", choices=ANCHORS)
    p.add_argument("--token-file", required=True)
    p.add_argument("--upgrade", action="store_true")
    ARGS = p.parse_args()
    main()
