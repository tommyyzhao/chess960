// Chess960 game loop with faithful 3-action dialog protocol, move history,
// structured player interface, token/latency/castling telemetry, and frozen
// GameLog v2 schema.

const GAME_LOG_SCHEMA_VERSION = 2;
const MAX_MOVES = 100;
const MAX_DIALOG_TURNS = 10;
const MAX_MISTAKES = 3;
// Our clean ply-1 opening prompt is ~420 tokens. Warn if an endpoint or proxy
// injects extra hidden system-prompt tokens on top of the benchmark prompt.
const PROMPT_BLOAT_WARN_TOKENS = 1000;
// Backoff schedule (seconds) for transient upstream 503/429/timeout bursts.
const TRANSIENT_BACKOFF_SECS: int[] = [5, 18, 35, 60];

class DialogStep {
    turn: int,
    action: "get_current_board" | "get_legal_moves" | "make_move" | "parse_error",
    uci: string?,
    accepted: bool,
    castling_diagnostic: CastlingDiagnostic?,
    input_tokens: int,
    output_tokens: int,
    reasoning_tokens: int,
    latency_ms: int,
}

class MoveChosen {
    uci: string,
    dialog_turns: int,
    mistakes: int,
    get_board_count: int,
    get_legal_count: int,
    castling_mistakes: CastlingDiagnostic[],
    input_tokens: int,
    output_tokens: int,
    reasoning_tokens: int,
    latency_ms: int,
    dialog: DialogStep[],
}

class MoveFailed {
    reason: TerminationReason,
    dialog_turns: int,
    mistakes: int,
    get_board_count: int,
    get_legal_count: int,
    castling_mistakes: CastlingDiagnostic[],
    input_tokens: int,
    output_tokens: int,
    reasoning_tokens: int,
    latency_ms: int,
    dialog: DialogStep[],
}

type MoveOutcome = MoveChosen | MoveFailed;

class MoveContext {
    position_id: int,
    start_fen: string,
    current_fen: string,
    moves_uci: string[],
    moves_san: string[],
    side: Side,
    ply: int,
}

type GameError = BridgeError
    | baml.errors.Io
    | baml.errors.ParseError
    | baml.errors.InvalidArgument
    | baml.errors.Timeout
    | baml.errors.UnknownError
    | baml.json.ParseError
    | baml.json.DecodeError
    | baml.json.SerializationError
    | reflect.errors.CompilationError
    | ai.errors.Failure;

interface Player {
    function name(self) -> string throws never;
    function kind(self) -> PlayerKind throws never;
    function choose_move(self, bridge: ChessBridge, ctx: MoveContext) -> MoveOutcome
        throws GameError;
}

class RandomPlayer {
    seed: int,

    implements Player {
        function name(self) -> string {
            "Random"
        }

        function kind(self) -> PlayerKind {
            "random"
        }

        function choose_move(self, bridge: ChessBridge, ctx: MoveContext) -> MoveOutcome
            throws BridgeError
                | baml.errors.Io
                | baml.errors.InvalidArgument
                | baml.json.ParseError
                | baml.json.DecodeError
                | baml.json.SerializationError
        {
            let legal = bridge.legal_moves(ctx.start_fen, moves = ctx.moves_uci);
            let ucis = legal.moves.map((m) -> { m.uci });
            let pick = root.agents.random_uci(ucis, self.seed * 100000 + ctx.ply);
            MoveChosen {
                uci: pick,
                dialog_turns: 1,
                mistakes: 0,
                get_board_count: 0,
                get_legal_count: 1,
                castling_mistakes: [],
                input_tokens: 0,
                output_tokens: 0,
                reasoning_tokens: 0,
                latency_ms: 0,
                dialog: [],
            }
        }
    }
}

function elapsed_ms(started: baml.time.Instant) -> int throws never {
    baml.Int.parse(started.elapsed().to_milliseconds().to_string()) catch (e) {
        baml.errors.ParseError => 0,
    }
}

class EnginePlayer {
    engine: EngineKind,
    level: int,
    movetime_ms: int,
    uci_elo: int?,
    nodes: int?,

    function new(
        level: int,
        movetime_ms: int = 100,
        uci_elo: int? = null,
        engine: EngineKind = "stockfish",
        nodes: int? = null,
    ) -> Self {
        EnginePlayer {
            engine: engine,
            level: level,
            movetime_ms: movetime_ms,
            uci_elo: uci_elo,
            nodes: nodes,
        }
    }

    function fairy(uci_elo: int, movetime_ms: int = 100, nodes: int? = null) -> Self {
        EnginePlayer {
            engine: "fairy-stockfish",
            level: 0,
            movetime_ms: movetime_ms,
            uci_elo: uci_elo,
            nodes: nodes,
        }
    }

    function stockfish_elo(uci_elo: int, movetime_ms: int = 100, nodes: int? = null) -> Self {
        EnginePlayer {
            engine: "stockfish",
            level: 0,
            movetime_ms: movetime_ms,
            uci_elo: uci_elo,
            nodes: nodes,
        }
    }

    implements Player {
        function name(self) -> string {
            let prefix = match (self.engine) {
                "stockfish" => "Stockfish",
                "fairy-stockfish" => "FSF",
            };
            let budget = if let n: int = self.nodes {
                `${n}n`
            } else {
                `${self.movetime_ms}ms`
            };
            if let target: int = self.uci_elo {
                `${prefix}-Elo${target}-${budget}`
            } else {
                `${prefix}-L${self.level}-${budget}`
            }
        }

        function kind(self) -> PlayerKind {
            "engine"
        }

        function choose_move(self, bridge: ChessBridge, ctx: MoveContext) -> MoveOutcome
            throws BridgeError
                | baml.errors.Io
                | baml.json.ParseError
                | baml.json.DecodeError
                | baml.json.SerializationError
        {
            let started = baml.time.Instant.now();
            let r = bridge.engine_move(
                ctx.start_fen,
                self.level,
                self.movetime_ms,
                moves = ctx.moves_uci,
                uci_elo = self.uci_elo,
                engine = self.engine,
                nodes = self.nodes,
            );
            let ms = elapsed_ms(started);
            if let uci: string = r.uci {
                if (r.ok) {
                    return MoveChosen {
                        uci: uci,
                        dialog_turns: 1,
                        mistakes: 0,
                        get_board_count: 0,
                        get_legal_count: 0,
                        castling_mistakes: [],
                        input_tokens: 0,
                        output_tokens: 0,
                        reasoning_tokens: 0,
                        latency_ms: ms,
                        dialog: [],
                    };
                }
            }
            MoveFailed {
                reason: "engine_error",
                dialog_turns: 1,
                mistakes: 0,
                get_board_count: 0,
                get_legal_count: 0,
                castling_mistakes: [],
                input_tokens: 0,
                output_tokens: 0,
                reasoning_tokens: 0,
                latency_ms: ms,
                dialog: [],
            }
        }
    }
}

class LlmPlayer {
    model_name: string,
    client: ai.Client,

    implements Player {
        function name(self) -> string {
            self.model_name
        }

        function kind(self) -> PlayerKind {
            "llm"
        }

        function choose_move(self, bridge: ChessBridge, ctx: MoveContext) -> MoveOutcome {
            llm_choose_move(bridge, ctx, self.client)
        }
    }
}

class PlyRecord {
    ply: int,
    side: Side,
    uci: string,
    san: string,
    fen_after: string,
    is_castling: bool,
    dialog_turns: int,
    mistakes: int,
    get_board_count: int,
    get_legal_count: int,
    castling_mistakes: CastlingDiagnostic[],
    input_tokens: int,
    output_tokens: int,
    reasoning_tokens: int,
    latency_ms: int,
    dialog: DialogStep[],
}

class SideStats {
    dialog_turns: int,
    mistakes: int,
    castling_attempts: int,
    castling_successes: int,
    input_tokens: int,
    output_tokens: int,
    reasoning_tokens: int,

    function empty() -> Self {
        SideStats {
            dialog_turns: 0,
            mistakes: 0,
            castling_attempts: 0,
            castling_successes: 0,
            input_tokens: 0,
            output_tokens: 0,
            reasoning_tokens: 0,
        }
    }

    function add_outcome(self, outcome: MoveOutcome, succeeded_castle: bool) -> void {
        match (outcome) {
            let ok: MoveChosen => {
                self.dialog_turns += ok.dialog_turns;
                self.mistakes += ok.mistakes;
                self.castling_attempts += ok.castling_mistakes.length() + if (succeeded_castle) {
                    1
                } else {
                    0
                };
                self.castling_successes += if (succeeded_castle) { 1 } else { 0 };
                self.input_tokens += ok.input_tokens;
                self.output_tokens += ok.output_tokens;
                self.reasoning_tokens += ok.reasoning_tokens;
            },
            let fail: MoveFailed => {
                self.dialog_turns += fail.dialog_turns;
                self.mistakes += fail.mistakes;
                self.castling_attempts += fail.castling_mistakes.length();
                self.input_tokens += fail.input_tokens;
                self.output_tokens += fail.output_tokens;
                self.reasoning_tokens += fail.reasoning_tokens;
            },
        }
    }
}

class GameLog {
    schema_version: int,
    timestamp_utc: string,
    position_id: int,
    start_fen: string,
    final_fen: string,
    white_name: string,
    black_name: string,
    white_kind: PlayerKind,
    black_kind: PlayerKind,
    winner: Winner,
    reason: TerminationReason,
    forfeited_by: Side?,
    plies: PlyRecord[],
    plies_played: int,
    white_dialog_turns: int,
    black_dialog_turns: int,
    white_mistakes: int,
    black_mistakes: int,
    white_castling_attempts: int,
    white_castling_successes: int,
    black_castling_attempts: int,
    black_castling_successes: int,
    white_input_tokens: int,
    white_output_tokens: int,
    white_reasoning_tokens: int,
    black_input_tokens: int,
    black_output_tokens: int,
    black_reasoning_tokens: int,
    duration_ms: int,
    pgn: string,
    python_chess_version: string,
    stockfish_name: string,
}

class _TurnUsage {
    input_tokens: int,
    output_tokens: int,
    reasoning_tokens: int,
}

function sum_usage(entries: ai.events.ModelUsage[]) -> _TurnUsage {
    let inp = 0;
    let out = 0;
    let rsn = 0;
    for (let entry in entries) {
        inp += entry.usage.input_tokens ?? 0;
        out += entry.usage.output_tokens ?? 0;
        rsn += entry.usage.reasoning_tokens ?? 0;
    }
    _TurnUsage {
        input_tokens: inp,
        output_tokens: out,
        reasoning_tokens: rsn,
    }
}

function format_move_history(moves_san: string[]) -> string {
    if (moves_san.length() == 0) {
        return "(none — opening move)";
    }
    let parts: string[] = [];
    let i = 0;
    while (i < moves_san.length()) {
        let move_num = i / 2 + 1;
        let w = moves_san.at(i) ?? "";
        if let b: string = moves_san.at(i + 1) {
            parts.push(`${move_num}. ${w} ${b}`);
        } else {
            parts.push(`${move_num}. ${w}`);
        }
        i += 2;
    }
    parts.join(" ")
}

function initial_transcript(ctx: MoveContext) -> string {
    let last_line = if (ctx.moves_san.length() > 0) {
        let last_san = ctx.moves_san.at(ctx.moves_san.length() - 1) ?? "";
        let last_uci = ctx.moves_uci.at(ctx.moves_uci.length() - 1) ?? "";
        `Opponent's last move: ${last_san} (${last_uci})\n`
    } else {
        ""
    };
    `
        Chess960 starting position #${ctx.position_id} | Ply ${ctx.ply + 1} | You play ${ctx.side}.
        Current position (Shredder-FEN): ${ctx.current_fen}
        ${last_line}Moves so far: ${format_move_history(ctx.moves_san)}
        Choose an action: get_current_board, get_legal_moves, or make_move.
    `
}

class _ParsedTurn {
    action: root.agents.DialogAction,
    usage: _TurnUsage,
    latency_ms: int,
}

class _ModelOutputError {
    detail: string,
    latency_ms: int,
}

type _TurnCall = _ParsedTurn | _ModelOutputError;

function is_non_retryable_body(body: string?) -> bool throws never {
    let text = (body ?? "").to_lower_case();
    text.includes("insufficient_balance")
        || text.includes("usage limit")
        || text.includes("invalid_api_key")
        || text.includes("[402]")
        || text.includes("[400]")
        || text.includes("[422]")
}

// Calls the LLM once via ai.Agent (schema_attempts = 1 so every bad output
// counts transparently as one mistake). Only model output errors (ParseFailed,
// Refused, FinishReasonError) are caught as dialog mistakes. Transient 503/429/
// timeout errors back off cleanly; hard billing/auth/4xx errors propagate
// immediately without saving bogus losses.
function invoke_dialog_turn(
    transcript: string,
    llm_client: ai.Client,
    backoff_secs: int[] = TRANSIENT_BACKOFF_SECS,
) -> _TurnCall
    throws baml.errors.Io
        | baml.errors.ParseError
        | baml.errors.InvalidArgument
        | baml.errors.Timeout
        | baml.errors.UnknownError
        | reflect.errors.CompilationError
        | ai.errors.Failure
{
    let attempt = 0;
    while (true) {
        let started = baml.time.Instant.now();
        let agent = ai.Agent.new(client = llm_client, schema_attempts = 1);
        let res = agent.run(root.agents.DialogTurn@spec(transcript)) catch (e) {
            let pf: ai.errors.ParseFailed => {
                return _ModelOutputError {
                    detail: pf.message ?? "output did not match any valid action schema",
                    latency_ms: elapsed_ms(started),
                };
            },
            let ref: ai.errors.Refused => {
                return _ModelOutputError {
                    detail: `model refused: ${ref.reason ?? "unknown"}`,
                    latency_ms: elapsed_ms(started),
                };
            },
            let fr: ai.errors.FinishReasonError => {
                return _ModelOutputError {
                    detail: `truncated/stopped output: ${fr.finish_reason}`,
                    latency_ms: elapsed_ms(started),
                };
            },
            let nf: ai.errors.NetworkFailure => {
                if (attempt < backoff_secs.length() && !is_non_retryable_body(nf.raw_body)) {
                    let wait_s = backoff_secs.at(attempt) ?? 15;
                    log.warn(
                        `transient network error (${nf.detail}); sleeping ${wait_s}s before retry`,
                    );
                    baml.sys.sleep(baml.time.Duration.from_seconds(wait_s));
                    attempt += 1;
                    continue;
                }
                throw nf;
            },
            let rl: ai.errors.RateLimited => {
                if (attempt < backoff_secs.length() && !is_non_retryable_body(rl.raw_body)) {
                    let wait_s = backoff_secs.at(attempt) ?? 15;
                    log.warn(`rate limited; sleeping ${wait_s}s before retry`);
                    baml.sys.sleep(baml.time.Duration.from_seconds(wait_s));
                    attempt += 1;
                    continue;
                }
                throw rl;
            },
            let pe: ai.errors.ProviderError => {
                if (attempt < backoff_secs.length() && !is_non_retryable_body(pe.raw_body)) {
                    let wait_s = backoff_secs.at(attempt) ?? 15;
                    log.warn(`transient provider error; sleeping ${wait_s}s before retry`);
                    baml.sys.sleep(baml.time.Duration.from_seconds(wait_s));
                    attempt += 1;
                    continue;
                }
                throw pe;
            },
            let to: baml.errors.Timeout => {
                if (attempt < backoff_secs.length()) {
                    let wait_s = backoff_secs.at(attempt) ?? 15;
                    log.warn(`request timed out; sleeping ${wait_s}s before retry`);
                    baml.sys.sleep(baml.time.Duration.from_seconds(wait_s));
                    attempt += 1;
                    continue;
                }
                throw to;
            },
        };
        return _ParsedTurn {
            action: res.value,
            usage: sum_usage(res.usage),
            latency_ms: elapsed_ms(started),
        };
    }
}

class _DialogState {
    turns: int,
    mistakes: int,
    boards: int,
    legals: int,
    input_tokens: int,
    output_tokens: int,
    reasoning_tokens: int,
    latency_ms: int,
    castling_mistakes: CastlingDiagnostic[],
    dialog: DialogStep[],

    function empty() -> Self {
        _DialogState {
            turns: 0,
            mistakes: 0,
            boards: 0,
            legals: 0,
            input_tokens: 0,
            output_tokens: 0,
            reasoning_tokens: 0,
            latency_ms: 0,
            castling_mistakes: [],
            dialog: [],
        }
    }

    function record(
        self,
        action: "get_current_board" | "get_legal_moves" | "make_move" | "parse_error",
        uci: string?,
        accepted: bool,
        diag: CastlingDiagnostic?,
        usage: _TurnUsage,
        ms: int,
    ) -> void {
        self.input_tokens += usage.input_tokens;
        self.output_tokens += usage.output_tokens;
        self.reasoning_tokens += usage.reasoning_tokens;
        self.latency_ms += ms;
        if let cd: CastlingDiagnostic = diag {
            self.castling_mistakes.push(cd);
        }
        self.dialog.push(DialogStep {
            turn: self.turns,
            action: action,
            uci: uci,
            accepted: accepted,
            castling_diagnostic: diag,
            input_tokens: usage.input_tokens,
            output_tokens: usage.output_tokens,
            reasoning_tokens: usage.reasoning_tokens,
            latency_ms: ms,
        });
    }

    function to_chosen(self, uci: string) -> MoveChosen {
        MoveChosen {
            uci: uci,
            dialog_turns: self.turns,
            mistakes: self.mistakes,
            get_board_count: self.boards,
            get_legal_count: self.legals,
            castling_mistakes: self.castling_mistakes,
            input_tokens: self.input_tokens,
            output_tokens: self.output_tokens,
            reasoning_tokens: self.reasoning_tokens,
            latency_ms: self.latency_ms,
            dialog: self.dialog,
        }
    }

    function to_failed(self, reason: TerminationReason) -> MoveFailed {
        MoveFailed {
            reason: reason,
            dialog_turns: self.turns,
            mistakes: self.mistakes,
            get_board_count: self.boards,
            get_legal_count: self.legals,
            castling_mistakes: self.castling_mistakes,
            input_tokens: self.input_tokens,
            output_tokens: self.output_tokens,
            reasoning_tokens: self.reasoning_tokens,
            latency_ms: self.latency_ms,
            dialog: self.dialog,
        }
    }
}

// One LLM ply: run the 3-action dialog until MakeMove commits or budgets end.
function llm_choose_move(
    bridge: ChessBridge,
    ctx: MoveContext,
    llm_client: ai.Client,
    backoff_secs: int[] = TRANSIENT_BACKOFF_SECS,
) -> MoveOutcome {
    let legal_uci = bridge
        .legal_moves(ctx.start_fen, moves = ctx.moves_uci)
        .moves.map((m) -> { m.uci });
    let transcript = initial_transcript(ctx);
    let st = _DialogState.empty();
    let zero_usage = _TurnUsage {
        input_tokens: 0,
        output_tokens: 0,
        reasoning_tokens: 0,
    };

    while (st.turns < MAX_DIALOG_TURNS) {
        st.turns += 1;
        match (invoke_dialog_turn(transcript, llm_client, backoff_secs = backoff_secs)) {
            let bad: _ModelOutputError => {
                st.mistakes += 1;
                st.record("parse_error", null, false, null, zero_usage, bad.latency_ms);
                transcript = `${transcript}\nTurn ${st.turns}: Invalid response format (${bad.detail}). Reply with valid JSON for get_current_board, get_legal_moves, or make_move.`;
                if (st.mistakes >= MAX_MISTAKES) {
                    return st.to_failed("too_many_wrong_actions");
                }
            },
            let ok: _ParsedTurn => {
                if (
                    ctx.ply == 0
                        && st.turns == 1
                        && ok.usage.input_tokens > PROMPT_BLOAT_WARN_TOKENS
                ) {
                    log.warn(
                        `prompt bloat detected on ply 1 turn 1 (${ok.usage.input_tokens} input tokens vs ~420 expected) — check endpoint system-prompt configuration`,
                    );
                }
                match (ok.action) {
                    root.agents.GetCurrentBoard => {
                        st.boards += 1;
                        let view = bridge.board_view(ctx.start_fen, moves = ctx.moves_uci);
                        st.record(
                            "get_current_board",
                            null,
                            true,
                            null,
                            ok.usage,
                            ok.latency_ms,
                        );
                        transcript = `${transcript}\nTurn ${st.turns} [get_current_board]:\n${view.unicode}\nFEN: ${view.fen}`;
                    },
                    root.agents.GetLegalMoves => {
                        st.legals += 1;
                        st.record("get_legal_moves", null, true, null, ok.usage, ok.latency_ms);
                        transcript = `${transcript}\nTurn ${st.turns} [get_legal_moves]: ${legal_uci.join(", ")}`;
                    },
                    root.agents.MakeMove { uci: let raw_uci } => {
                        let uci = raw_uci.trim().to_lower_case();
                        if (legal_uci.includes(uci)) {
                            st.record("make_move", uci, true, null, ok.usage, ok.latency_ms);
                            return st.to_chosen(uci);
                        }
                        st.mistakes += 1;
                        let check =
                            bridge.apply_move(ctx.start_fen, raw_uci, moves = ctx.moves_uci);
                        st.record(
                            "make_move",
                            raw_uci,
                            false,
                            check.castling_diagnostic,
                            ok.usage,
                            ok.latency_ms,
                        );
                        transcript = `${transcript}\nTurn ${st.turns} [make_move "${raw_uci}"]: Illegal move. Try another move or call get_legal_moves.`;
                        if (st.mistakes >= MAX_MISTAKES) {
                            return st.to_failed("too_many_wrong_actions");
                        }
                    },
                }
            },
        }
    }

    st.to_failed("max_turns")
}

function other_side(side: Side) -> Side {
    match (side) {
        "white" => "black",
        "black" => "white",
    }
}

function pgn_result(winner: Winner) -> string {
    match (winner) {
        "white" => "1-0",
        "black" => "0-1",
        "draw" => "1/2-1/2",
    }
}

function play_game(position_id: int, white: Player, black: Player) -> GameLog throws GameError {
    let started = baml.time.Instant.now();
    let bridge = ChessBridge.open();
    defer { bridge.close() }

    let version = bridge.version_info();
    let start = bridge.start_position(position_id);
    let current_fen = start.fen;
    let turn: Side = start.turn;
    let moves_uci: string[] = [];
    let moves_san: string[] = [];
    let plies: PlyRecord[] = [];
    let white_stats = SideStats.empty();
    let black_stats = SideStats.empty();

    let winner: Winner = "draw";
    let reason: TerminationReason = "max_moves";
    let forfeited_by: Side? = null;
    let ply = 0;

    while (ply < MAX_MOVES * 2) {
        let active = match (turn) {
            "white" => white,
            "black" => black,
        };
        let stats = match (turn) {
            "white" => white_stats,
            "black" => black_stats,
        };
        let ctx = MoveContext {
            position_id: position_id,
            start_fen: start.fen,
            current_fen: current_fen,
            moves_uci: moves_uci,
            moves_san: moves_san,
            side: turn,
            ply: ply,
        };
        let outcome = active.choose_move(bridge, ctx);
        match (outcome) {
            let fail: MoveFailed => {
                stats.add_outcome(outcome, false);
                winner = other_side(turn);
                reason = fail.reason;
                forfeited_by = turn;
                break;
            },
            let chosen: MoveChosen => {
                let applied = bridge.apply_move(start.fen, chosen.uci, moves = moves_uci);
                if (!applied.ok) {
                    stats.add_outcome(outcome, false);
                    winner = other_side(turn);
                    reason = "illegal_move";
                    forfeited_by = turn;
                    break;
                }
                let is_castle = applied.is_castling ?? false;
                stats.add_outcome(outcome, is_castle);
                current_fen = applied.fen ?? current_fen;
                let san = applied.san ?? "";
                moves_uci.push(chosen.uci);
                moves_san.push(san);
                plies.push(PlyRecord {
                    ply: ply,
                    side: turn,
                    uci: chosen.uci,
                    san: san,
                    fen_after: current_fen,
                    is_castling: is_castle,
                    dialog_turns: chosen.dialog_turns,
                    mistakes: chosen.mistakes,
                    get_board_count: chosen.get_board_count,
                    get_legal_count: chosen.get_legal_count,
                    castling_mistakes: chosen.castling_mistakes,
                    input_tokens: chosen.input_tokens,
                    output_tokens: chosen.output_tokens,
                    reasoning_tokens: chosen.reasoning_tokens,
                    latency_ms: chosen.latency_ms,
                    dialog: chosen.dialog,
                });
                if (applied.is_game_over ?? false) {
                    reason = applied.termination ?? "game_over";
                    winner = if (reason == "checkmate") {
                        turn
                    } else {
                        "draw"
                    };
                    break;
                }
                turn = applied.turn ?? other_side(turn);
                ply += 1;
            },
        }
    }

    let pgn = bridge.export_pgn(
        start.fen,
        moves_uci,
        white.name(),
        black.name(),
        pgn_result(winner),
    ).pgn;

    GameLog {
        schema_version: GAME_LOG_SCHEMA_VERSION,
        timestamp_utc: baml.time.Instant.now().to_string(),
        position_id: position_id,
        start_fen: start.fen,
        final_fen: current_fen,
        white_name: white.name(),
        black_name: black.name(),
        white_kind: white.kind(),
        black_kind: black.kind(),
        winner: winner,
        reason: reason,
        forfeited_by: forfeited_by,
        plies: plies,
        plies_played: plies.length(),
        white_dialog_turns: white_stats.dialog_turns,
        black_dialog_turns: black_stats.dialog_turns,
        white_mistakes: white_stats.mistakes,
        black_mistakes: black_stats.mistakes,
        white_castling_attempts: white_stats.castling_attempts,
        white_castling_successes: white_stats.castling_successes,
        black_castling_attempts: black_stats.castling_attempts,
        black_castling_successes: black_stats.castling_successes,
        white_input_tokens: white_stats.input_tokens,
        white_output_tokens: white_stats.output_tokens,
        white_reasoning_tokens: white_stats.reasoning_tokens,
        black_input_tokens: black_stats.input_tokens,
        black_output_tokens: black_stats.output_tokens,
        black_reasoning_tokens: black_stats.reasoning_tokens,
        duration_ms: elapsed_ms(started),
        pgn: pgn,
        python_chess_version: version.python_chess_version,
        stockfish_name: version.stockfish_name,
    }
}

// Offline fake client for testing the full 3-action dialog loop without network I/O.
class _ScriptedClient {
    replies: string[],
    cursor: int,

    implements ai.Client {
        function requested_model(self) -> string {
            "scripted-test"
        }

        function provider(self) -> string {
            "test"
        }

        function render(self, input: ai.ModelTurnInput) -> baml.http.Request {
            baml.http.Request.from_url("http://localhost/scripted")
        }

        function invoke(self, input: ai.ModelTurnInput) -> ai.ModelTurn {
            let text = self.replies.at(self.cursor) ?? "";
            self.cursor += 1;
            ai.ModelTurn {
                parsed_output: null,
                content: [ai.content.Text { text: text }],
                stop_reason: ai.content.StopReason.Complete,
                resolved_model: null,
                requested_model: "scripted-test",
                calls: [],
                child_turns: [],
                error: null,
            }
        }
    }
}

test "random vs random completes quickly via persistent bridge with valid PGN" {
    let log = play_game(518, RandomPlayer { seed: 3 }, RandomPlayer { seed: 9 });
    assert.is_true(log.plies_played > 0);
    assert.is_true(log.reason != "illegal_move");
    assert.is_true(log.pgn.includes(`[Variant "Fischerandom"]`))
}

test "random vs Stockfish-960 completes from Chess960 position 0" {
    let log = play_game(
        0,
        RandomPlayer { seed: 5 },
        EnginePlayer.new(0, movetime_ms = 50),
    );
    assert.is_true(log.plies_played > 0);
    assert.is_true(log.reason != "illegal_move")
}

test "offline 3-action dialog exercises board, legal moves, illegal move recovery, and commit" {
    let bridge = ChessBridge.open();
    defer { bridge.close() }
    let start = bridge.start_position(518);
    let fake = _ScriptedClient {
        replies: [
            `{"action": "get_current_board"}`,
            `{"action": "get_legal_moves"}`,
            `{"action": "make_move", "uci": "e2e5"}`,
            `{"action": "make_move", "uci": "e2e4"}`,
        ],
        cursor: 0,
    };
    let ctx = MoveContext {
        position_id: 518,
        start_fen: start.fen,
        current_fen: start.fen,
        moves_uci: [],
        moves_san: [],
        side: "white",
        ply: 0,
    };
    let outcome = llm_choose_move(bridge, ctx, fake);
    match (outcome) {
        let ok: MoveChosen => {
            assert.equal(ok.uci, "e2e4");
            assert.equal(ok.dialog_turns, 4);
            assert.equal(ok.mistakes, 1);
            assert.equal(ok.get_board_count, 1);
            assert.equal(ok.get_legal_count, 1);
        },
        MoveFailed => assert.is_true(false),
    }
}

test "offline dialog forfeits after 3 mistakes including parse errors" {
    let bridge = ChessBridge.open();
    defer { bridge.close() }
    let start = bridge.start_position(518);
    let fake = _ScriptedClient {
        replies: [
            `not json at all`,
            `{"action": "make_move", "uci": "e2e5"}`,
            `{"action": "make_move", "uci": "a1a8"}`,
        ],
        cursor: 0,
    };
    let ctx = MoveContext {
        position_id: 518,
        start_fen: start.fen,
        current_fen: start.fen,
        moves_uci: [],
        moves_san: [],
        side: "white",
        ply: 0,
    };
    let outcome = llm_choose_move(bridge, ctx, fake);
    match (outcome) {
        let fail: MoveFailed => {
            assert.equal(fail.reason, "too_many_wrong_actions");
            assert.equal(fail.mistakes, 3);
            assert.equal(fail.dialog_turns, 3);
        },
        MoveChosen => assert.is_true(false),
    }
}

class _FailingInfraClient {
    implements ai.Client {
        function requested_model(self) -> string {
            "failing-infra-test"
        }

        function provider(self) -> string {
            "test"
        }

        function render(self, input: ai.ModelTurnInput) -> baml.http.Request {
            baml.http.Request.from_url("http://localhost/fail")
        }

        function invoke(self, input: ai.ModelTurnInput) -> ai.ModelTurn {
            throw ai.errors.RateLimited {
                provider: "test",
                retry_after_ms: null,
                status_code: 429,
                raw_body: "429 simulated",
            };
        }
    }
}

test "infrastructure errors propagate instead of counting as chess mistakes" {
    let bridge = ChessBridge.open();
    defer { bridge.close() }
    let start = bridge.start_position(518);
    let ctx = MoveContext {
        position_id: 518,
        start_fen: start.fen,
        current_fen: start.fen,
        moves_uci: [],
        moves_san: [],
        side: "white",
        ply: 0,
    };
    let propagated = {
        llm_choose_move(bridge, ctx, _FailingInfraClient {}, backoff_secs = []);
        false
    } catch (e) {
        ai.errors.RateLimited => true,
    };
    assert.is_true(propagated)
}
