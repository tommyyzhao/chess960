"""Legality counterfactuals, reliability checks and preassigned match schedule."""

from collections import Counter
import json, shutil
import chess, chess.engine
from design import OUT, SEED, digest, save, split
from reference import sha


def schedule():
    # Public split only. Hash independently of observed quality or model.
    starts = sorted(split()["public"], key=lambda i: digest(f"trial:{SEED}:{i}"))[:32]
    full = set(sorted(starts, key=lambda i: digest(f"continue:{SEED}:{i}"))[:12])
    matches = [
        dict(
            position=i,
            side=s,
            engine_elo=e,
            nodes=10000,
            stop_ply=200 if i in full else 16,
        )
        for i in starts
        for s in ("white", "black")
        for e in (900, 1200)
    ]
    return sorted(matches, key=lambda r: digest(json.dumps(r, sort_keys=True)))


def castling():
    # Minimal legal positions isolate castling mechanics. Every negative differs
    # from a positive in one right or one attacking rook. Neither is a strength test.
    cases = []
    for king in range(1, 7):
        for rook in range(8):
            if king == rook:
                continue
            b = chess.Board.empty(chess960=True)
            b.set_piece_at(king, chess.Piece(chess.KING, chess.WHITE))
            b.set_piece_at(rook, chess.Piece(chess.ROOK, chess.WHITE))
            b.set_piece_at(
                chess.A8 if rook else chess.H8, chess.Piece(chess.KING, chess.BLACK)
            )
            b.castling_rights = chess.BB_SQUARES[rook]
            castle = chess.Move(king, rook)
            if not b.is_valid() or castle not in b.legal_moves:
                raise ValueError("Invalid positive")
            end = 6 if king < rook else 2
            rook_end = 5 if king < rook else 3
            label = (
                "king_stays"
                if king == end
                else "rook_stays"
                if rook == rook_end
                else "swap"
                if (king, rook) == (rook_end, end)
                else "ordinary"
            )
            for variant in ("legal", "lost_right", "in_check", "through_check"):
                test = b.copy()
                if variant == "lost_right":
                    test.castling_rights = 0
                if variant == "in_check":
                    test.set_piece_at(king + 40, chess.Piece(chess.ROOK, chess.BLACK))
                if variant == "through_check":
                    if abs(king - end) < 2:
                        continue
                    square = king + (1 if end > king else -1)
                    if square == rook:
                        continue
                    test.set_piece_at(square + 40, chess.Piece(chess.ROOK, chess.BLACK))
                if not test.is_valid() or (castle in test.legal_moves) != (
                    variant == "legal"
                ):
                    raise ValueError("Invalid negative")
                for side in ("white", "black"):
                    view = test if side == "white" else test.mirror()
                    action = (
                        castle if side == "white" else chess.Move(king + 56, rook + 56)
                    )
                    if (action in view.legal_moves) != (variant == "legal"):
                        raise ValueError("Mirror")
                    cases.append(
                        dict(
                            fen=view.shredder_fen(),
                            uci=action.uci(),
                            legal=variant == "legal",
                            case=variant,
                            geometry=label,
                        )
                    )
    return cases


def reliability():
    data = []
    for binary, elo in [
        ("stockfish", None),
        ("stockfish", 1320),
        ("fairy-stockfish", 900),
    ]:
        path = shutil.which(binary)
        with chess.engine.SimpleEngine.popen_uci(path) as e:
            e.configure({"Threads": 1, "Hash": 64})
            if elo:
                e.configure({"UCI_LimitStrength": True, "UCI_Elo": elo})
            for i in [0, 194, 518, 797]:
                b = chess.Board.from_chess960_pos(i)
                for mode in ["reset", "warm"]:
                    token = object()
                    replies = [
                        e.play(
                            b,
                            chess.engine.Limit(nodes=10000),
                            game=object() if mode == "reset" else token,
                            info=chess.engine.INFO_BASIC,
                        )
                        for _ in range(10)
                    ]
                    data.append(
                        dict(
                            engine=e.id["name"],
                            binary_sha256=sha(path),
                            elo=elo,
                            position=i,
                            mode=mode,
                            responses=dict(Counter(x.move.uci() for x in replies)),
                            nodes=[x.info.get("nodes") for x in replies],
                        )
                    )
    return data


if __name__ == "__main__":
    save(OUT / "schedule.json", schedule())
    save(OUT / "castling.json", castling())
    save(OUT / "reliability.json", reliability())
