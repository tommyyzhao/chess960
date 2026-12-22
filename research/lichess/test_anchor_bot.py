"""Offline check: bridge/.venv/bin/python research/lichess/test_anchor_bot.py"""
import chess

import anchor_bot as b

sent = []
b.ME, b.post, b.log = "me", lambda path, form=None: sent.append((path.rsplit("/", 1)[1], (form or {}).get("reason"))), lambda m: None
b.bot_ok = lambda uid: uid == "goodbot"


def ask(variant, limit=300, uid="human", title=None, kind="clock"):
    b.on_challenge({"id": "x", "challenger": {"id": uid, "title": title}, "variant": {"key": variant}, "speed": "s", "rated": True, "timeControl": {"type": kind, "limit": limit}})
    return sent.pop()


OK = ("accept", None)
assert ask("standard") == ask("standard", 180) == ask("chess960") == ask("chess960", 30) == OK
assert ask("standard", 60) == ("decline", "tooFast")
assert ask("standard", uid="goodbot", title="BOT") == ("decline", "noBot")
assert ask("chess960", uid="goodbot", title="BOT") == OK
assert ask("chess960", uid="badbot", title="BOT") == ("decline", "noBot")
assert ask("atomic") == ask("fromPosition") == ("decline", "variant")
assert ask("standard", kind="unlimited") == ("decline", "timeControl")

# play() keeps chess960=True boards; standard castling must round-trip as e1g1
board = chess.Board("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1", chess960=True)
mv = board.parse_uci("e1g1")
assert mv.uci() == "e1h1" and board.uci(mv, chess960=False) == "e1g1" and board.uci(mv, chess960=True) == "e1h1"
board.push_uci("e1g1")
assert board.king(chess.WHITE) == chess.G1
print("ok")
