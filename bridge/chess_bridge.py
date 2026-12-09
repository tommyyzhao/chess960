#!/usr/bin/env python3
"""Thin chess bridge: the ONLY non-BAML code in this project.

Supports both a persistent JSON-lines stdio server (`serve`) for fast games
with reused Stockfish / Fairy-Stockfish processes, and single-shot CLI commands
for debugging. All chess legality (including Chess960 generalized castling,
repetition draws, and 50/75-move draws) is delegated to python-chess; engine
moves to Stockfish or Fairy-Stockfish in UCI_Chess960 mode.

Persistent mode (preferred, used by BAML):
  chess_bridge.py serve
  Reads one JSON object per line on stdin, writes one JSON object per line to
  stdout: {"cmd": "start"|"legal"|"apply"|"status"|"board"|"engine"|"perft"|"pgn"|"version", ...}

Canonical FEN dialect: Shredder-FEN (castling rights name the rook files,
e.g. HAha). python-chess parses X-FEN/Shredder-FEN on input; output always
uses shredder_fen() so castling rights are unambiguous in Chess960.
Moves are UCI in Chess960 encoding (castling = king captures its own rook).
"""
from __future__ import annotations

import json
import os
import sys
from typing import Any

import chess
import chess.engine
import chess.pgn

ENGINE_PATHS = {
    "stockfish": os.environ.get("STOCKFISH_PATH", "stockfish"),
    "fairy-stockfish": os.environ.get("FAIRY_STOCKFISH_PATH", "fairy-stockfish"),
    "maia": os.environ.get("LC0_PATH", "lc0"),
    "patricia": os.path.expanduser(
        os.environ.get("PATRICIA_PATH", "~/.chess960-engines/patricia-bin")
    ),
    "martuni": os.path.expanduser(
        os.environ.get("MARTUNI_PATH", "~/.chess960-engines/martuni-bin")
    ),
}

MAIA_WEIGHTS_DIR = os.path.expanduser(
    os.environ.get("MAIA_WEIGHTS_DIR", "~/.chess960-weights")
)

PIECE_VALUES = {
    chess.PAWN: 1,
    chess.KNIGHT: 3,
    chess.BISHOP: 3,
    chess.ROOK: 5,
    chess.QUEEN: 9,
}


def board_from_history(fen: str, moves: list[str] | None = None) -> chess.Board:
    board = chess.Board(fen, chess960=True)
    if moves:
        for uci in moves:
            move = chess.Move.from_uci(uci)
            if move not in board.legal_moves:
                raise ValueError(f"illegal history move {uci} on {board.shredder_fen()}")
            board.push(move)
    return board


def material(board: chess.Board, color: chess.Color) -> int:
    return sum(v * len(board.pieces(pt, color)) for pt, v in PIECE_VALUES.items())


def termination_name(board: chess.Board) -> str | None:
    outcome = board.outcome(claim_draw=True)
    if outcome is None:
        return None
    mapping = {
        chess.Termination.CHECKMATE: "checkmate",
        chess.Termination.STALEMATE: "stalemate",
        chess.Termination.INSUFFICIENT_MATERIAL: "insufficient_material",
        chess.Termination.SEVENTYFIVE_MOVES: "seventyfive_moves",
        chess.Termination.FIVEFOLD_REPETITION: "fivefold_repetition",
        chess.Termination.FIFTY_MOVES: "fifty_moves",
        chess.Termination.THREEFOLD_REPETITION: "threefold_repetition",
    }
    return mapping.get(outcome.termination, "game_over")


def status_dict(board: chess.Board) -> dict[str, Any]:
    term = termination_name(board)
    over = term is not None
    return {
        "fen": board.shredder_fen(),
        "turn": "white" if board.turn == chess.WHITE else "black",
        "legal_count": board.legal_moves.count(),
        "is_check": board.is_check(),
        "is_checkmate": board.is_checkmate(),
        "is_stalemate": board.is_stalemate(),
        "is_insufficient_material": board.is_insufficient_material(),
        "is_threefold_repetition": board.can_claim_threefold_repetition(),
        "is_fivefold_repetition": board.is_fivefold_repetition(),
        "is_fifty_moves": board.can_claim_fifty_moves(),
        "is_seventyfive_moves": board.is_seventyfive_moves(),
        "is_game_over": over,
        "termination": term,
        "result": board.result(claim_draw=True) if over else "*",
        "material_white": material(board, chess.WHITE),
        "material_black": material(board, chess.BLACK),
    }


def classify_castling_mistake(board: chess.Board, raw_uci: str) -> str | None:
    text = raw_uci.strip()
    upper = text.upper()
    if upper in {"O-O", "O-O-O", "0-0", "0-0-0"}:
        return "san_castling"
    low = text.lower()
    if len(low) == 4:
        king_sq = board.king(board.turn)
        if king_sq is not None:
            from_sq = chess.SQUARE_NAMES.index(low[:2]) if low[:2] in chess.SQUARE_NAMES else -1
            to_sq = chess.SQUARE_NAMES.index(low[2:4]) if low[2:4] in chess.SQUARE_NAMES else -1
            if from_sq == king_sq and to_sq >= 0:
                back_rank = 0 if board.turn == chess.WHITE else 7
                std_targets = {chess.square(6, back_rank), chess.square(2, back_rank)}
                legal_castles = [m for m in board.legal_moves if board.is_castling(m)]
                if to_sq in std_targets and legal_castles:
                    return "standard_uci_castling"
                target_piece = board.piece_at(to_sq)
                if (
                    target_piece is not None
                    and target_piece.color == board.turn
                    and target_piece.piece_type == chess.ROOK
                ):
                    return "illegal_castling"
    return None


class EnginePool:
    """Reuses up to one warm UCI process per engine kind (stockfish, fairy-stockfish, maia)."""

    def __init__(self) -> None:
        self._engines: dict[str, chess.engine.SimpleEngine] = {}
        self._last_config: dict[str, tuple[int | None, int]] = {}

    def _ensure(self, engine_kind: str, uci_elo: int | None = None) -> chess.engine.SimpleEngine:
        if engine_kind not in ENGINE_PATHS:
            raise ValueError(f"unknown engine kind: {engine_kind}")
        if engine_kind == "maia":
            tier = uci_elo or 1100
            cache_key = f"maia-{tier}"
            if cache_key not in self._engines:
                weights_path = os.path.join(MAIA_WEIGHTS_DIR, f"maia-{tier}.pb.gz")
                if not os.path.exists(weights_path):
                    raise ValueError(f"Maia weights not found: {weights_path}")
                cmd = [
                    ENGINE_PATHS["maia"],
                    f"--weights={weights_path}",
                    "--backend=blas",
                    "--threads=1",
                ]
                eng = chess.engine.SimpleEngine.popen_uci(cmd)
                self._engines[cache_key] = eng
            return self._engines[cache_key]
        if engine_kind not in self._engines:
            eng = chess.engine.SimpleEngine.popen_uci(ENGINE_PATHS[engine_kind])
            det_opts: dict[str, Any] = {}
            if "Threads" in eng.options:
                det_opts["Threads"] = 1
            if "Hash" in eng.options:
                det_opts["Hash"] = 64
            if det_opts:
                eng.configure(det_opts)
            self._engines[engine_kind] = eng
        return self._engines[engine_kind]

    def engine_name(self, engine_kind: str) -> str:
        try:
            eng = self._ensure(engine_kind)
            return str(eng.id.get("name", engine_kind))
        except Exception as e:
            return f"unavailable: {e}"

    def play(
        self,
        board: chess.Board,
        engine_kind: str = "stockfish",
        level: int = 0,
        movetime_ms: int = 100,
        uci_elo: int | None = None,
        nodes: int | None = None,
    ) -> chess.Move:
        eng = self._ensure(engine_kind, uci_elo=uci_elo)
        if engine_kind == "maia":
            eff_nodes = nodes if (nodes is not None and nodes > 0) else 1
            result = eng.play(board, chess.engine.Limit(nodes=eff_nodes))
            if result.move is None:
                raise RuntimeError("maia returned no move")
            return result.move
        if engine_kind == "patricia":
            sk = max(1, min(21, level if level > 0 else 1))
            cfg_key = (None, sk)
            if self._last_config.get(engine_kind) != cfg_key:
                eng.configure({"Skill_Level": sk})
                self._last_config[engine_kind] = cfg_key
            eff_ms = movetime_ms if movetime_ms > 0 else 50
            result = eng.play(board, chess.engine.Limit(time=eff_ms / 1000.0))
            if result.move is None:
                raise RuntimeError("patricia returned no move")
            return result.move
        if engine_kind == "martuni":
            eff_ms = movetime_ms if movetime_ms > 0 else 50
            result = eng.play(board, chess.engine.Limit(time=eff_ms / 1000.0))
            if result.move is None:
                raise RuntimeError("martuni returned no move")
            return result.move
        cfg_key = (uci_elo, level)
        if self._last_config.get(engine_kind) != cfg_key:
            if uci_elo is not None:
                eng.configure({"UCI_LimitStrength": True, "UCI_Elo": uci_elo})
            else:
                eng.configure({"UCI_LimitStrength": False, "Skill Level": level})
            self._last_config[engine_kind] = cfg_key
        if nodes is not None and nodes > 0:
            limit = chess.engine.Limit(nodes=nodes, time=movetime_ms / 1000.0 if movetime_ms > 0 else None)
        else:
            limit = chess.engine.Limit(time=movetime_ms / 1000.0)
        result = eng.play(board, limit)
        if result.move is None:
            raise RuntimeError(f"{engine_kind} returned no move")
        return result.move

    def close(self) -> None:
        for eng in list(self._engines.values()):
            try:
                eng.quit()
            except Exception:
                pass
        self._engines.clear()
        self._last_config.clear()


def cmd_start(pos_id: int) -> dict[str, Any]:
    if not 0 <= pos_id <= 959:
        raise ValueError(f"position id out of range: {pos_id}")
    board = chess.Board(chess960=True)
    board.set_chess960_pos(pos_id)
    return {
        "position_id": pos_id,
        "back_rank": board.board_fen().split("/")[-1],
        **status_dict(board),
        "legal_moves": sorted(m.uci() for m in board.legal_moves),
    }


def cmd_legal(fen: str, moves: list[str] | None = None) -> dict[str, Any]:
    board = board_from_history(fen, moves)
    opts = [
        {"uci": m.uci(), "san": board.san(m), "is_castling": board.is_castling(m)}
        for m in board.legal_moves
    ]
    opts.sort(key=lambda x: x["uci"])
    return {"fen": board.shredder_fen(), "moves": opts}


def cmd_apply(fen: str, uci: str, moves: list[str] | None = None) -> dict[str, Any]:
    board = board_from_history(fen, moves)
    cleaned = uci.strip()
    try:
        move = chess.Move.from_uci(cleaned)
    except (ValueError, chess.InvalidMoveError) as e:
        return {
            "ok": False,
            "error": f"malformed uci: {cleaned}",
            "castling_diagnostic": classify_castling_mistake(board, cleaned),
            "detail": str(e),
        }
    if move not in board.legal_moves:
        return {
            "ok": False,
            "error": f"illegal move: {cleaned}",
            "castling_diagnostic": classify_castling_mistake(board, cleaned),
            "legal_moves": sorted(m.uci() for m in board.legal_moves),
        }
    is_castle = board.is_castling(move)
    san = board.san(move)
    board.push(move)
    return {
        "ok": True,
        "san": san,
        "uci": move.uci(),
        "is_castling": is_castle,
        "castling_diagnostic": None,
        **status_dict(board),
    }


def cmd_board(
    fen: str,
    moves: list[str] | None = None,
    borders: bool = False,
) -> dict[str, Any]:
    board = board_from_history(fen, moves)
    uni = board.unicode(borders=True, empty_square="·") if borders else board.unicode()
    return {
        "fen": board.shredder_fen(),
        "unicode": uni,
    }


def cmd_status(fen: str, moves: list[str] | None = None) -> dict[str, Any]:
    return status_dict(board_from_history(fen, moves))


def cmd_engine(
    pool: EnginePool,
    fen: str,
    engine_kind: str = "stockfish",
    level: int = 0,
    movetime_ms: int = 100,
    moves: list[str] | None = None,
    uci_elo: int | None = None,
    nodes: int | None = None,
) -> dict[str, Any]:
    board = board_from_history(fen, moves)
    if board.is_game_over(claim_draw=True):
        return {"ok": False, "error": "game over"}
    move = pool.play(
        board,
        engine_kind=engine_kind,
        level=level,
        movetime_ms=movetime_ms,
        uci_elo=uci_elo,
        nodes=nodes,
    )
    return {
        "ok": True,
        "uci": move.uci(),
        "san": board.san(move),
        "is_castling": board.is_castling(move),
    }


def cmd_perft(fen: str, depth: int, moves: list[str] | None = None) -> dict[str, Any]:
    def perft(b: chess.Board, d: int) -> int:
        if d == 0:
            return 1
        n = 0
        for m in b.legal_moves:
            b.push(m)
            n += perft(b, d - 1)
            b.pop()
        return n

    return {"nodes": perft(board_from_history(fen, moves), depth)}


def cmd_pgn(
    start_fen: str,
    moves: list[str],
    white: str = "White",
    black: str = "Black",
    result: str = "*",
    event: str = "Chess960 LLM Benchmark",
) -> dict[str, Any]:
    board = chess.Board(start_fen, chess960=True)
    game = chess.pgn.Game()
    game.headers["Event"] = event
    game.headers["Variant"] = "Fischerandom"
    game.headers["SetUp"] = "1"
    game.headers["FEN"] = board.shredder_fen()
    game.headers["White"] = white
    game.headers["Black"] = black
    game.headers["Result"] = result
    node = game
    for uci in moves:
        move = chess.Move.from_uci(uci)
        if move not in board.legal_moves:
            raise ValueError(f"illegal move in pgn export: {uci}")
        board.push(move)
        node = node.add_variation(move)
    return {"pgn": str(game)}


def cmd_version(pool: EnginePool) -> dict[str, Any]:
    return {
        "protocol_version": 3,
        "python_chess_version": chess.__version__,
        "stockfish_name": pool.engine_name("stockfish"),
        "fairy_stockfish_name": pool.engine_name("fairy-stockfish"),
    }


def dispatch(req: dict[str, Any], pool: EnginePool) -> dict[str, Any]:
    cmd = req.get("cmd")
    moves = req.get("moves")
    if cmd == "start":
        return cmd_start(int(req["position_id"]))
    if cmd == "legal":
        return cmd_legal(str(req["fen"]), moves)
    if cmd == "apply":
        return cmd_apply(str(req["fen"]), str(req["uci"]), moves)
    if cmd == "status":
        return cmd_status(str(req["fen"]), moves)
    if cmd == "board":
        return cmd_board(str(req["fen"]), moves, borders=bool(req.get("borders", False)))
    if cmd == "engine":
        uci_elo = req.get("uci_elo")
        nodes = req.get("nodes")
        return cmd_engine(
            pool,
            str(req["fen"]),
            engine_kind=str(req.get("engine", "stockfish")),
            level=int(req.get("level", 0)),
            movetime_ms=int(req.get("movetime_ms", 100)),
            moves=moves,
            uci_elo=int(uci_elo) if uci_elo is not None else None,
            nodes=int(nodes) if nodes is not None else None,
        )
    if cmd == "perft":
        return cmd_perft(str(req["fen"]), int(req["depth"]), moves)
    if cmd == "pgn":
        return cmd_pgn(
            str(req["fen"]),
            list(moves or []),
            white=str(req.get("white", "White")),
            black=str(req.get("black", "Black")),
            result=str(req.get("result", "*")),
            event=str(req.get("event", "Chess960 LLM Benchmark")),
        )
    if cmd == "version":
        return cmd_version(pool)
    raise ValueError(f"unknown command: {cmd}")


def run_serve() -> int:
    pool = EnginePool()
    try:
        for line in sys.stdin:
            stripped = line.strip()
            if not stripped:
                continue
            try:
                req = json.loads(stripped)
                out = dispatch(req, pool)
                resp = {"ok": True, "data": out}
            except Exception as e:
                resp = {"ok": False, "error": f"{type(e).__name__}: {e}"}
            sys.stdout.write(json.dumps(resp) + "\n")
            sys.stdout.flush()
    finally:
        pool.close()
    return 0


def main() -> int:
    if len(sys.argv) < 2:
        sys.stderr.write("usage: chess_bridge.py <serve|start|legal|apply|status|board|engine|perft|version> ...\n")
        return 1
    cmd, args = sys.argv[1], sys.argv[2:]
    if cmd == "serve":
        return run_serve()
    pool = EnginePool()
    try:
        if cmd == "start":
            out = cmd_start(int(args[0]))
        elif cmd == "legal":
            out = cmd_legal(args[0])
        elif cmd == "apply":
            out = cmd_apply(args[0], args[1])
        elif cmd == "status":
            out = cmd_status(args[0])
        elif cmd == "board":
            out = cmd_board(args[0])
        elif cmd == "engine":
            eng = args[3] if len(args) > 3 else "stockfish"
            out = cmd_engine(pool, args[0], engine_kind=eng, level=int(args[1]), movetime_ms=int(args[2]))
        elif cmd == "perft":
            out = cmd_perft(args[0], int(args[1]))
        elif cmd == "version":
            out = cmd_version(pool)
        else:
            sys.stderr.write(f"unknown command: {cmd}\n")
            return 1
    except Exception as e:
        sys.stderr.write(f"{type(e).__name__}: {e}\n")
        return 1
    finally:
        pool.close()
    json.dump(out, sys.stdout)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
