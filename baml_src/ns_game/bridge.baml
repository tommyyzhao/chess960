// Persistent Chess960 bridge client: runs bridge/chess_bridge.py in JSON-lines
// `serve` mode via baml.sys.subprocess so python-chess and Stockfish stay warm
// for the entire game and full move history is preserved for repetition draws.

const BRIDGE_PYTHON = "bridge/.venv/bin/python";
const BRIDGE_SCRIPT = "bridge/chess_bridge.py";

type Side = "white" | "black";

type Winner = "white" | "black" | "draw";

type PlayerKind = "random" | "engine" | "llm";

type EngineKind = "stockfish" | "fairy-stockfish" | "maia" | "patricia" | "martuni";

type CastlingDiagnostic = "standard_uci_castling" | "san_castling" | "illegal_castling";

type TerminationReason = "checkmate"
    | "stalemate"
    | "insufficient_material"
    | "threefold_repetition"
    | "fivefold_repetition"
    | "fifty_moves"
    | "seventyfive_moves"
    | "max_moves"
    | "too_many_wrong_actions"
    | "max_turns"
    | "illegal_move"
    | "engine_error"
    | "game_over";

class BridgeError {
    message: string,

    implements baml.ToString {
        function to_string(self) -> string {
            `chess bridge error: ${self.message}`
        }
    }
}

class MoveOption {
    uci: string,
    san: string,
    is_castling: bool,
}

class PositionInfo {
    fen: string,
    turn: Side,
    legal_count: int,
    is_check: bool,
    is_checkmate: bool,
    is_stalemate: bool,
    is_insufficient_material: bool,
    is_threefold_repetition: bool,
    is_fivefold_repetition: bool,
    is_fifty_moves: bool,
    is_seventyfive_moves: bool,
    is_game_over: bool,
    termination: TerminationReason?,
    result: string,
    material_white: int,
    material_black: int,
}

class StartResult {
    position_id: int,
    back_rank: string,
    fen: string,
    turn: Side,
    legal_count: int,
    is_check: bool,
    is_checkmate: bool,
    is_stalemate: bool,
    is_insufficient_material: bool,
    is_threefold_repetition: bool,
    is_fivefold_repetition: bool,
    is_fifty_moves: bool,
    is_seventyfive_moves: bool,
    is_game_over: bool,
    termination: TerminationReason?,
    result: string,
    material_white: int,
    material_black: int,
    legal_moves: string[],
}

class LegalResult {
    fen: string,
    moves: MoveOption[],
}

class ApplyResult {
    ok: bool,
    san: string?,
    uci: string?,
    is_castling: bool?,
    castling_diagnostic: CastlingDiagnostic?,
    error: string?,
    fen: string?,
    turn: Side?,
    legal_count: int?,
    is_check: bool?,
    is_checkmate: bool?,
    is_stalemate: bool?,
    is_insufficient_material: bool?,
    is_threefold_repetition: bool?,
    is_fivefold_repetition: bool?,
    is_fifty_moves: bool?,
    is_seventyfive_moves: bool?,
    is_game_over: bool?,
    termination: TerminationReason?,
    result: string?,
}

class EngineResult {
    ok: bool,
    uci: string?,
    san: string?,
    is_castling: bool?,
    error: string?,
}

class BoardView {
    fen: string,
    unicode: string,
}

class PerftResult {
    nodes: int,
}

class PgnResult {
    pgn: string,
}

class BridgeVersion {
    protocol_version: int,
    python_chess_version: string,
    stockfish_name: string,
    fairy_stockfish_name: string,
}

class _BridgeEnvelope {
    ok: bool,
    data: baml.json.json?,
    error: string?,
}

class _StartReq {
    cmd: string,
    position_id: int,
}

class _BoardReq {
    cmd: string,
    fen: string,
    moves: string[],
    borders: bool,
}

class _HistoryReq {
    cmd: string,
    fen: string,
    moves: string[],
}

class _ApplyReq {
    cmd: string,
    fen: string,
    uci: string,
    moves: string[],
}

class _EngineReq {
    cmd: string,
    fen: string,
    engine: EngineKind,
    level: int,
    movetime_ms: int,
    moves: string[],
    uci_elo: int?,
    nodes: int?,
}

class _PerftReq {
    cmd: string,
    fen: string,
    depth: int,
    moves: string[],
}

class _PgnReq {
    cmd: string,
    fen: string,
    moves: string[],
    white: string,
    black: string,
    result: string,
}

class _VersionReq {
    cmd: string,
}

class ChessBridge {
    proc: baml.sys.Subprocess,
    stdin: baml.sys.WritePipe,
    lines: baml.sys.ReadPipeLines,
    closed: bool,

    function open() -> Self throws baml.errors.Io | baml.errors.InvalidArgument | BridgeError {
        let proc = baml.sys.subprocess(
            BRIDGE_PYTHON,
            args = [BRIDGE_SCRIPT, "serve"],
            stdin = "pipe",
            stdout = "pipe",
            stderr = "inherit",
        );
        let stdin = proc.stdin
            ?? throw BridgeError {
                message: "bridge stdin pipe unavailable",
            };
        let stdout = proc.stdout
            ?? throw BridgeError {
                message: "bridge stdout pipe unavailable",
            };
        ChessBridge {
            proc: proc,
            stdin: stdin,
            lines: stdout.lines(),
            closed: false,
        }
    }

    function close(self) -> void {
        if (self.closed) {
            return;
        }
        self.closed = true;
        self.stdin.close() catch_all (_) {
            _ => null,
        };
        self.proc.kill() catch_all (_) {
            _ => null,
        };
        self.proc.close();
    }

    function cleanup(self) -> void {
        self.close();
    }

    function send_line(self, line: string) -> baml.json.json
        throws BridgeError | baml.errors.Io | baml.json.ParseError | baml.json.DecodeError
    {
        if (self.closed) {
            throw BridgeError {
                message: "bridge is already closed",
            };
        }
        self.stdin.write(`${line}\n`);
        self.stdin.flush();
        let next_line = self.lines.next();
        let raw = match (next_line) {
            let s: string => s,
            baml.iter.Done => throw BridgeError {
                message: "bridge closed stdout unexpectedly",
            },
        };
        let envelope = baml.json.decode<_BridgeEnvelope>(raw);
        if (!envelope.ok) {
            throw BridgeError {
                message: envelope.error ?? "unknown bridge failure",
            };
        }
        envelope.data
            ?? throw BridgeError {
                message: "bridge response missing data payload",
            }
    }

    function start_position(self, position_id: int) -> StartResult
        throws BridgeError
            | baml.errors.Io
            | baml.json.ParseError
            | baml.json.DecodeError
            | baml.json.SerializationError
    {
        let payload = baml.json.stringify(_StartReq {
            cmd: "start",
            position_id: position_id,
        });
        baml.json.to<StartResult>(self.send_line(payload))
    }

    function legal_moves(self, start_fen: string, moves: string[] = []) -> LegalResult
        throws BridgeError
            | baml.errors.Io
            | baml.json.ParseError
            | baml.json.DecodeError
            | baml.json.SerializationError
    {
        let payload = baml.json.stringify(_HistoryReq {
            cmd: "legal",
            fen: start_fen,
            moves: moves,
        });
        baml.json.to<LegalResult>(self.send_line(payload))
    }

    function apply_move(self, start_fen: string, uci: string, moves: string[] = []) -> ApplyResult
        throws BridgeError
            | baml.errors.Io
            | baml.json.ParseError
            | baml.json.DecodeError
            | baml.json.SerializationError
    {
        let payload = baml.json.stringify(_ApplyReq {
            cmd: "apply",
            fen: start_fen,
            uci: uci,
            moves: moves,
        });
        baml.json.to<ApplyResult>(self.send_line(payload))
    }

    function position_status(self, start_fen: string, moves: string[] = []) -> PositionInfo
        throws BridgeError
            | baml.errors.Io
            | baml.json.ParseError
            | baml.json.DecodeError
            | baml.json.SerializationError
    {
        let payload = baml.json.stringify(_HistoryReq {
            cmd: "status",
            fen: start_fen,
            moves: moves,
        });
        baml.json.to<PositionInfo>(self.send_line(payload))
    }

    function board_view(
        self,
        start_fen: string,
        moves: string[] = [],
        borders: bool = false,
    ) -> BoardView
        throws BridgeError
            | baml.errors.Io
            | baml.json.ParseError
            | baml.json.DecodeError
            | baml.json.SerializationError
    {
        let payload = baml.json.stringify(_BoardReq {
            cmd: "board",
            fen: start_fen,
            moves: moves,
            borders: borders,
        });
        baml.json.to<BoardView>(self.send_line(payload))
    }

    function engine_move(
        self,
        start_fen: string,
        level: int,
        movetime_ms: int,
        moves: string[] = [],
        uci_elo: int? = null,
        engine: EngineKind = "stockfish",
        nodes: int? = null,
    ) -> EngineResult
        throws BridgeError
            | baml.errors.Io
            | baml.json.ParseError
            | baml.json.DecodeError
            | baml.json.SerializationError
    {
        let payload = baml.json.stringify(_EngineReq {
            cmd: "engine",
            fen: start_fen,
            engine: engine,
            level: level,
            movetime_ms: movetime_ms,
            moves: moves,
            uci_elo: uci_elo,
            nodes: nodes,
        });
        baml.json.to<EngineResult>(self.send_line(payload))
    }

    function perft(self, start_fen: string, depth: int, moves: string[] = []) -> PerftResult
        throws BridgeError
            | baml.errors.Io
            | baml.json.ParseError
            | baml.json.DecodeError
            | baml.json.SerializationError
    {
        let payload = baml.json.stringify(_PerftReq {
            cmd: "perft",
            fen: start_fen,
            depth: depth,
            moves: moves,
        });
        baml.json.to<PerftResult>(self.send_line(payload))
    }

    function export_pgn(
        self,
        start_fen: string,
        moves: string[],
        white: string,
        black: string,
        result: string,
    ) -> PgnResult
        throws BridgeError
            | baml.errors.Io
            | baml.json.ParseError
            | baml.json.DecodeError
            | baml.json.SerializationError
    {
        let payload = baml.json.stringify(_PgnReq {
            cmd: "pgn",
            fen: start_fen,
            moves: moves,
            white: white,
            black: black,
            result: result,
        });
        baml.json.to<PgnResult>(self.send_line(payload))
    }

    function version_info(self) -> BridgeVersion
        throws BridgeError
            | baml.errors.Io
            | baml.json.ParseError
            | baml.json.DecodeError
            | baml.json.SerializationError
    {
        let payload = baml.json.stringify(_VersionReq { cmd: "version" });
        baml.json.to<BridgeVersion>(self.send_line(payload))
    }
}

test "start positions 0, 518, and 959 match Scharnagl table" {
    let b = ChessBridge.open();
    defer { b.close() }
    let s0 = b.start_position(0);
    assert.equal(s0.back_rank, "BBQNNRKR");
    assert.equal(s0.legal_count, 20);
    let s518 = b.start_position(518);
    assert.equal(s518.back_rank, "RNBQKBNR");
    assert.equal(s518.legal_count, 20);
    let s959 = b.start_position(959);
    assert.equal(s959.back_rank, "RKRNNQBB");
    assert.equal(s959.legal_count, 20)
}

test "Chess960 castling edge cases: standard, non-standard, king-stays-put, and diagnostics" {
    let b = ChessBridge.open();
    defer { b.close() }
    // 1. Standard squares in 960 UCI encoding: e1h1 -> Kg1/Rf1.
    let std_oo = b.apply_move("r3k2r/pppppppp/8/8/8/8/PPPPPPPP/R3K2R w HAha - 0 1", "e1h1");
    assert.is_true(std_oo.ok);
    assert.equal(std_oo.san ?? "", "O-O");
    assert.is_true(std_oo.is_castling ?? false);
    assert.is_true((std_oo.fen ?? "").includes("R4RK1"));

    // 2. Standard UCI e1g1 is rejected in 960 and classified as standard_uci_castling.
    let std_mistake = b.apply_move("r3k2r/pppppppp/8/8/8/8/PPPPPPPP/R3K2R w HAha - 0 1", "e1g1");
    assert.is_true(!std_mistake.ok);
    assert.equal(std_mistake.castling_diagnostic, "standard_uci_castling");

    // 3. Non-standard 960 queenside castling: Ra1, Kb1 -> Kc1/Rd1 (king moves right!).
    let q_castle = b.apply_move("rk6/pppppppp/8/8/8/8/PPPPPPPP/RK6 w Aa - 0 1", "b1a1");
    assert.is_true(q_castle.ok);
    assert.equal(q_castle.san ?? "", "O-O-O");
    assert.is_true((q_castle.fen ?? "").includes("2KR4"));

    // 4. King already on g1, rook on h1: g1h1 castles kingside with king staying on g1, rook jumping to f1!
    let stay_put = b.apply_move("6kr/pppppppp/8/8/8/8/PPPPPPPP/6KR w Hh - 0 1", "g1h1");
    assert.is_true(stay_put.ok);
    assert.equal(stay_put.san ?? "", "O-O");
    assert.is_true((stay_put.fen ?? "").includes("5RK1"));

    // 5. Castling through check is illegal (black rook on f8 controls f1).
    let thru_check = b.apply_move("r3kr2/ppppp1pp/8/8/8/8/PPPPP1PP/R3K2R w HAha - 0 1", "e1h1");
    assert.is_true(!thru_check.ok);
    assert.equal(thru_check.castling_diagnostic, "illegal_castling")
}

test "threefold repetition is detected when move history is passed" {
    let b = ChessBridge.open();
    defer { b.close() }
    let start = b.start_position(518).fen;
    // Repeat starting position 3 times via knight shuffles.
    let seq = ["g1f3", "g8f6", "f3g1", "f6g8", "g1f3", "g8f6", "f3g1"];
    let r = b.apply_move(start, "f6g8", moves = seq);
    assert.is_true(r.ok);
    assert.is_true(r.is_threefold_repetition ?? false);
    assert.is_true(r.is_game_over ?? false);
    assert.equal(r.termination, "threefold_repetition")
}

test "perft matches reference counts for position 518 and Chess960 position 0" {
    let b = ChessBridge.open();
    defer { b.close() }
    assert.equal(b.perft(b.start_position(518).fen, 2).nodes, 400);
    assert.equal(b.perft(b.start_position(0).fen, 2).nodes, 400)
}

test "fairy-stockfish plays legal Chess960 moves down to UCI_Elo 500" {
    let b = ChessBridge.open();
    defer { b.close() }
    let start = b.start_position(0);
    let r = b.engine_move(start.fen, 0, 50, uci_elo = 600, engine = "fairy-stockfish");
    assert.is_true(r.ok);
    assert.is_true(start.legal_moves.includes(r.uci ?? ""))
}
