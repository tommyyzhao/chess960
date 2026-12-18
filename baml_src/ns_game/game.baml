// Chess960 game loop with faithful 3-action dialog protocol, move history,
// structured player interface, token/latency/castling telemetry, and frozen
// GameLog v2 schema.

const GAME_LOG_SCHEMA_VERSION = 2;
const PROTOCOL_V3_SCHEMA_VERSION = 3;
const MAX_MOVES = 100;
const MAX_DIALOG_TURNS = 10;
const MAX_MISTAKES = 3;
// Our clean ply-1 opening prompt is ~420 tokens. Warn if an endpoint or proxy
// injects extra hidden system-prompt tokens on top of the benchmark prompt.
const PROMPT_BLOAT_WARN_TOKENS = 1000;
const PROMPT_BLOAT_WARN_TOKENS_V3 = 1800;
// Backoff schedule (seconds) for transient upstream 503/429/timeout bursts.
const TRANSIENT_BACKOFF_SECS: int[] = [5, 18, 35, 60];

type ThinkingKind = "raw_cot" | "summary" | "redacted" | "none";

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
    plan: string?,
    raw_output: string?,
    finish_reason: string?,
    cached_input_tokens: int?,
    resolved_model: string?,
    thinking: string?,
    thinking_kind: ThinkingKind?,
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

    function maia(uci_elo: int, nodes: int = 1) -> Self {
        EnginePlayer {
            engine: "maia",
            level: 0,
            movetime_ms: 0,
            uci_elo: uci_elo,
            nodes: nodes,
        }
    }

    function patricia(skill_level: int, movetime_ms: int = 50) -> Self {
        EnginePlayer {
            engine: "patricia",
            level: skill_level,
            movetime_ms: movetime_ms,
            uci_elo: null,
            nodes: null,
        }
    }

    function martuni(movetime_ms: int = 50) -> Self {
        EnginePlayer {
            engine: "martuni",
            level: 0,
            movetime_ms: movetime_ms,
            uci_elo: null,
            nodes: null,
        }
    }

    implements Player {
        function name(self) -> string {
            let prefix = match (self.engine) {
                "stockfish" => "Stockfish",
                "fairy-stockfish" => "FSF",
                "maia" => "Maia",
                "patricia" => "Patricia",
                "martuni" => "Martuni",
            };
            let budget = if let n: int = self.nodes {
                `${n}n`
            } else {
                `${self.movetime_ms}ms`
            };
            if (self.engine == "martuni") {
                `${prefix}-${budget}`
            } else if let target: int = self.uci_elo {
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

type LlmProtocol = "v2_3tool" | "v3_direct" | "v3_direct_cot";

class LlmPlayer {
    model_name: string,
    client: ai.Client,
    protocol: LlmProtocol,

    function v2(model_name: string, llm_client: ai.Client) -> Self {
        LlmPlayer {
            model_name: model_name,
            client: llm_client,
            protocol: "v2_3tool",
        }
    }

    function v3(model_name: string, llm_client: ai.Client) -> Self {
        let proto: LlmProtocol = if (root.agents.model_uses_cot(model_name)) {
            "v3_direct_cot"
        } else {
            "v3_direct"
        };
        LlmPlayer {
            model_name: model_name,
            client: llm_client,
            protocol: proto,
        }
    }

    function with_protocol(
        model_name: string,
        llm_client: ai.Client,
        protocol: LlmProtocol,
    ) -> Self {
        LlmPlayer {
            model_name: model_name,
            client: llm_client,
            protocol: protocol,
        }
    }

    implements Player {
        function name(self) -> string {
            self.model_name
        }

        function kind(self) -> PlayerKind {
            "llm"
        }

        function choose_move(self, bridge: ChessBridge, ctx: MoveContext) -> MoveOutcome {
            match (self.protocol) {
                "v2_3tool" =>
                    llm_choose_move(bridge, ctx, self.client, model_name = self.model_name),
                "v3_direct" => llm_choose_move_v3(
                    bridge,
                    ctx,
                    self.client,
                    with_plan = false,
                    model_name = self.model_name,
                ),
                "v3_direct_cot" => llm_choose_move_v3(
                    bridge,
                    ctx,
                    self.client,
                    with_plan = true,
                    model_name = self.model_name,
                ),
            }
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
    white_protocol: LlmProtocol?,
    black_protocol: LlmProtocol?,
    temperature: float?,
    max_tokens: int?,
}

class _TurnUsage {
    input_tokens: int,
    output_tokens: int,
    reasoning_tokens: int,
    cached_input_tokens: int?,
}

function _json_nonempty_str(v: json?) -> string? throws never {
    if let s: string = v {
        if (s.trim().length() > 0) {
            return s;
        }
    }
    null
}

function extract_reasoning_from_http_body(body: string?) -> string? throws never {
    let raw = body ?? "";
    if (raw.length() == 0) {
        return null;
    }
    let parsed = baml.json.parse(raw) catch_all (_) {
        _ => null,
    };
    if let root_obj: map<string, json> = parsed {
        // 1. OpenAI Chat Completions: choices[0].message.{reasoning_content, reasoning, thinking}
        if let choices: json[] = root_obj.get("choices") {
            if let first: map<string, json> = choices.at(0) {
                if let msg: map<string, json> = first.get("message") {
                    if let rc: string = _json_nonempty_str(msg.get("reasoning_content")) {
                        return rc;
                    }
                    if let r: string = _json_nonempty_str(msg.get("reasoning")) {
                        return r;
                    }
                    if let t: string = _json_nonempty_str(msg.get("thinking")) {
                        return t;
                    }
                }
            }
        }
        // 2. Anthropic Messages API: content[].{type: "thinking", thinking: "..."}
        if let blocks: json[] = root_obj.get("content") {
            let parts: string[] = [];
            for (let b in blocks) {
                if let bobj: map<string, json> = b {
                    if let bt: string = bobj.get("type") {
                        if (bt == "thinking") {
                            if let th: string = _json_nonempty_str(bobj.get("thinking")) {
                                parts.push(th);
                            }
                        }
                    }
                }
            }
            if (parts.length() > 0) {
                return parts.join("\n\n");
            }
        }
        // 3. OpenAI Responses API: output[].{type: "reasoning", summary: [{text: "..."}]}
        if let outputs: json[] = root_obj.get("output") {
            let parts: string[] = [];
            for (let o in outputs) {
                if let oobj: map<string, json> = o {
                    if let ot: string = oobj.get("type") {
                        if (ot == "reasoning") {
                            if let summ: json[] = oobj.get("summary") {
                                for (let item in summ) {
                                    if let sobj: map<string, json> = item {
                                        if let txt: string = _json_nonempty_str(sobj.get("text")) {
                                            parts.push(txt);
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
            if (parts.length() > 0) {
                return parts.join("\n\n");
            }
        }
    }
    null
}

function classify_thinking_kind(
    model_name: string,
    thinking: string?,
    reasoning_tokens: int,
) -> ThinkingKind throws never {
    if let t: string = thinking {
        if (t.trim().length() > 0) {
            let m = model_name.to_lower_case();
            if (
                m.includes("claude")
                    || m.includes("gpt-6")
                    || m.includes("/o1")
                    || m.includes("/o3")
                    || m.includes("/o4")
                    || m.includes("gemini")
            ) {
                return "summary";
            }
            return "raw_cot";
        }
    }
    if (reasoning_tokens > 0) {
        return "redacted";
    }
    "none"
}

class _EventCapture {
    input_tokens: int,
    output_tokens: int,
    reasoning_tokens: int,
    cached_input_tokens: int?,
    raw_output: string?,
    resolved_model: string?,
    thinking: string?,

    function empty() -> Self {
        _EventCapture {
            input_tokens: 0,
            output_tokens: 0,
            reasoning_tokens: 0,
            cached_input_tokens: null,
            raw_output: null,
            resolved_model: null,
            thinking: null,
        }
    }

    function on_event(self, ev: ai.events.Event) -> void throws never {
        match (ev) {
            let call: ai.events.ModelCall => {
                if let m: string = call.resolved_model.model {
                    self.resolved_model = m;
                }
                if let u: ai.events.Usage = call.usage {
                    self.input_tokens += u.input_tokens ?? 0;
                    self.output_tokens += u.output_tokens ?? 0;
                    self.reasoning_tokens += u.reasoning_tokens ?? 0;
                    if let c: int = u.cached_input_tokens {
                        self.cached_input_tokens = (self.cached_input_tokens ?? 0) + c;
                    }
                }
                if (self.thinking == null) {
                    if let resp: ai.events.HttpResponse = call.http_response {
                        if let extracted: string = extract_reasoning_from_http_body(resp.body) {
                            self.thinking = extracted;
                        }
                    }
                }
            },
            let msg: ai.events.AssistantMessage => {
                let parts: string[] = [];
                let r_parts: string[] = [];
                for (let blk in msg.content) {
                    match (blk) {
                        let t: ai.content.Text => {
                            parts.push(t.text);
                        },
                        let r: ai.content.Reasoning => {
                            if (r.summary.trim().length() > 0) {
                                r_parts.push(r.summary);
                            }
                        },
                        _ => {},
                    }
                }
                if (parts.length() > 0) {
                    self.raw_output = parts.join("");
                }
                if (r_parts.length() > 0) {
                    self.thinking = r_parts.join("\n");
                }
            },
            _ => {},
        }
    }

    function to_usage(self) -> _TurnUsage throws never {
        _TurnUsage {
            input_tokens: self.input_tokens,
            output_tokens: self.output_tokens,
            reasoning_tokens: self.reasoning_tokens,
            cached_input_tokens: self.cached_input_tokens,
        }
    }
}

function sum_usage(entries: ai.events.ModelUsage[]) -> _TurnUsage {
    let inp = 0;
    let out = 0;
    let rsn = 0;
    let cached: int? = null;
    for (let entry in entries) {
        inp += entry.usage.input_tokens ?? 0;
        out += entry.usage.output_tokens ?? 0;
        rsn += entry.usage.reasoning_tokens ?? 0;
        if let c: int = entry.usage.cached_input_tokens {
            cached = (cached ?? 0) + c;
        }
    }
    _TurnUsage {
        input_tokens: inp,
        output_tokens: out,
        reasoning_tokens: rsn,
        cached_input_tokens: cached,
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
    raw_output: string?,
    resolved_model: string?,
    thinking: string?,
}

class _ModelOutputError {
    detail: string,
    latency_ms: int,
    usage: _TurnUsage,
    raw_output: string?,
    finish_reason: string?,
    resolved_model: string?,
    thinking: string?,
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
// Refused, FinishReasonError) are caught as dialog mistakes — preserving actual
// token usage, raw output, and stop reason via `on_event`. Transient 503/429/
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
        let cap = _EventCapture.empty();
        let agent = ai.Agent.new(
            client = llm_client,
            schema_attempts = 1,
            on_event = (ev: ai.events.Event) -> {
                cap.on_event(ev);
                null
            },
        );
        let res = agent.run(root.agents.DialogTurn@spec(transcript)) catch (e) {
            let pf: ai.errors.ParseFailed => {
                return _ModelOutputError {
                    detail: pf.message ?? "output did not match any valid action schema",
                    latency_ms: elapsed_ms(started),
                    usage: cap.to_usage(),
                    raw_output: pf.raw_output,
                    finish_reason: "parse_failed",
                    resolved_model: cap.resolved_model,
                    thinking: cap.thinking,
                };
            },
            let ref: ai.errors.Refused => {
                return _ModelOutputError {
                    detail: `model refused: ${ref.reason ?? "unknown"}`,
                    latency_ms: elapsed_ms(started),
                    usage: cap.to_usage(),
                    raw_output: cap.raw_output,
                    finish_reason: "refused",
                    resolved_model: cap.resolved_model,
                    thinking: cap.thinking,
                };
            },
            let fr: ai.errors.FinishReasonError => {
                return _ModelOutputError {
                    detail: `truncated/stopped output: ${fr.finish_reason}`,
                    latency_ms: elapsed_ms(started),
                    usage: cap.to_usage(),
                    raw_output: fr.raw_output,
                    finish_reason: `${fr.finish_reason}`,
                    resolved_model: cap.resolved_model,
                    thinking: cap.thinking,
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
            raw_output: cap.raw_output,
            resolved_model: cap.resolved_model,
            thinking: cap.thinking,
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
        plan: string? = null,
        raw_output: string? = null,
        finish_reason: string? = null,
        resolved_model: string? = null,
        thinking: string? = null,
        thinking_kind: ThinkingKind? = null,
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
            plan: plan,
            raw_output: raw_output,
            finish_reason: finish_reason,
            cached_input_tokens: usage.cached_input_tokens,
            resolved_model: resolved_model,
            thinking: thinking,
            thinking_kind: thinking_kind,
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
    model_name: string = "",
) -> MoveOutcome {
    let legal_uci = bridge
        .legal_moves(ctx.start_fen, moves = ctx.moves_uci)
        .moves.map((m) -> { m.uci });
    let transcript = initial_transcript(ctx);
    let st = _DialogState.empty();

    while (st.turns < MAX_DIALOG_TURNS) {
        st.turns += 1;
        match (invoke_dialog_turn(transcript, llm_client, backoff_secs = backoff_secs)) {
            let bad: _ModelOutputError => {
                st.mistakes += 1;
                st.record(
                    "parse_error",
                    null,
                    false,
                    null,
                    bad.usage,
                    bad.latency_ms,
                    raw_output = bad.raw_output,
                    finish_reason = bad.finish_reason,
                    resolved_model = bad.resolved_model,
                    thinking = bad.thinking,
                    thinking_kind = classify_thinking_kind(
                        bad.resolved_model ?? model_name,
                        bad.thinking,
                        bad.usage.reasoning_tokens,
                    ),
                );
                transcript = `${transcript}\nTurn ${st.turns}: Invalid response format (${bad.detail}). Reply with valid JSON for get_current_board, get_legal_moves, or make_move.`;
                if (st.mistakes >= MAX_MISTAKES) {
                    return st.to_failed("too_many_wrong_actions");
                }
            },
            let ok: _ParsedTurn => {
                let tkind = classify_thinking_kind(
                    ok.resolved_model ?? model_name,
                    ok.thinking,
                    ok.usage.reasoning_tokens,
                );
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
                        let view = bridge
                            .board_view(ctx.start_fen, moves = ctx.moves_uci, borders = false);
                        st.record(
                            "get_current_board",
                            null,
                            true,
                            null,
                            ok.usage,
                            ok.latency_ms,
                            raw_output = ok.raw_output,
                            resolved_model = ok.resolved_model,
                            thinking = ok.thinking,
                            thinking_kind = tkind,
                        );
                        transcript = `${transcript}\nTurn ${st.turns} [get_current_board]:\n${view.unicode}\nFEN: ${view.fen}`;
                    },
                    root.agents.GetLegalMoves => {
                        st.legals += 1;
                        st.record(
                            "get_legal_moves",
                            null,
                            true,
                            null,
                            ok.usage,
                            ok.latency_ms,
                            raw_output = ok.raw_output,
                            resolved_model = ok.resolved_model,
                            thinking = ok.thinking,
                            thinking_kind = tkind,
                        );
                        transcript = `${transcript}\nTurn ${st.turns} [get_legal_moves]: ${legal_uci.join(", ")}`;
                    },
                    root.agents.MakeMove { uci: let raw_uci } => {
                        let uci = raw_uci.trim().to_lower_case();
                        if (legal_uci.includes(uci)) {
                            st.record(
                                "make_move",
                                uci,
                                true,
                                null,
                                ok.usage,
                                ok.latency_ms,
                                raw_output = ok.raw_output,
                                resolved_model = ok.resolved_model,
                                thinking = ok.thinking,
                                thinking_kind = tkind,
                            );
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
                            raw_output = ok.raw_output,
                            resolved_model = ok.resolved_model,
                            thinking = ok.thinking,
                            thinking_kind = tkind,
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

function direct_board_prompt(
    ctx: MoveContext,
    unicode_board: string,
    legal_uci: string[],
) -> string {
    let last_line = if (ctx.moves_san.length() > 0) {
        let last_san = ctx.moves_san.at(ctx.moves_san.length() - 1) ?? "";
        let last_uci = ctx.moves_uci.at(ctx.moves_uci.length() - 1) ?? "";
        `Opponent's last move: ${last_san} (${last_uci})\n`
    } else {
        ""
    };
    `
        Chess960 #${ctx.position_id} | Ply ${ctx.ply + 1} | Side to move: ${ctx.side}
        ${unicode_board}
        Shredder-FEN: ${ctx.current_fen}
        ${last_line}Moves so far: ${format_move_history(ctx.moves_san)}
        Legal moves (${legal_uci.length()}): ${legal_uci.join(", ")}
        Choose the single strongest legal move.
    `
}

class _ParsedDirectMove {
    uci: string,
    plan: string?,
    usage: _TurnUsage,
    latency_ms: int,
    raw_output: string?,
    resolved_model: string?,
    thinking: string?,
}

type _DirectCall = _ParsedDirectMove | _ModelOutputError;

function _run_direct_spec<T>(
    spec: ai.FunctionSpec<T>,
    llm_client: ai.Client,
    cap: _EventCapture,
) -> (T, _TurnUsage)
    throws baml.errors.InvalidArgument
        | baml.errors.Timeout
        | baml.errors.UnknownError
        | reflect.errors.CompilationError
        | ai.errors.Failure
{
    if (root.agents.stream_enabled()) {
        if let sc: ai.stream.StreamingClient = llm_client {
            let val = ai.stream
                .from_spec(spec, client = sc, on_event = (ev: ai.events.Event) -> {
                    cap.on_event(ev);
                    null
                })
                .final() catch (se) {
                    let s_err: trace.SpanError => {
                        throw baml.errors.InvalidArgument {
                            message: `stream span error: ${s_err}`,
                        };
                    },
                };
            return (val, cap.to_usage());
        }
    }
    let agent = ai.Agent.new(
        client = llm_client,
        schema_attempts = 1,
        on_event = (ev: ai.events.Event) -> {
            cap.on_event(ev);
            null
        },
    );
    let res = agent.run(spec);
    (res.value, sum_usage(res.usage))
}

function invoke_direct_move(
    board_prompt: string,
    llm_client: ai.Client,
    with_plan: bool = false,
    prev_attempt: string? = null,
    retry_feedback: string? = null,
    backoff_secs: int[] = TRANSIENT_BACKOFF_SECS,
) -> _DirectCall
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
        let cap = _EventCapture.empty();
        if (with_plan) {
            let (let val, let used) = if (prev_attempt != null && retry_feedback != null) {
                _run_direct_spec(
                    root.agents
                        .ChooseMoveWithPlanRetry@spec(board_prompt, prev_attempt, retry_feedback),
                    llm_client,
                    cap,
                )
            } else {
                _run_direct_spec(
                    root.agents.ChooseMoveWithPlan@spec(board_prompt),
                    llm_client,
                    cap,
                )
            } catch (e) {
                let pf: ai.errors.ParseFailed => {
                    return _ModelOutputError {
                        detail: pf.message ?? "output did not match DirectMoveWithPlan schema",
                        latency_ms: elapsed_ms(started),
                        usage: cap.to_usage(),
                        raw_output: pf.raw_output,
                        finish_reason: "parse_failed",
                        resolved_model: cap.resolved_model,
                        thinking: cap.thinking,
                    };
                },
                let ref: ai.errors.Refused => {
                    return _ModelOutputError {
                        detail: `model refused: ${ref.reason ?? "unknown"}`,
                        latency_ms: elapsed_ms(started),
                        usage: cap.to_usage(),
                        raw_output: cap.raw_output,
                        finish_reason: "refused",
                        resolved_model: cap.resolved_model,
                        thinking: cap.thinking,
                    };
                },
                let fr: ai.errors.FinishReasonError => {
                    return _ModelOutputError {
                        detail: `truncated/stopped output: ${fr.finish_reason}`,
                        latency_ms: elapsed_ms(started),
                        usage: cap.to_usage(),
                        raw_output: fr.raw_output,
                        finish_reason: `${fr.finish_reason}`,
                        resolved_model: cap.resolved_model,
                        thinking: cap.thinking,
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
            return _ParsedDirectMove {
                uci: val.uci,
                plan: val.plan,
                usage: used,
                latency_ms: elapsed_ms(started),
                raw_output: cap.raw_output,
                resolved_model: cap.resolved_model,
                thinking: cap.thinking,
            };
        }

        let (let val, let used) = if (prev_attempt != null && retry_feedback != null) {
            _run_direct_spec(
                root.agents.ChooseMoveRetry@spec(board_prompt, prev_attempt, retry_feedback),
                llm_client,
                cap,
            )
        } else {
            _run_direct_spec(root.agents.ChooseMove@spec(board_prompt), llm_client, cap)
        } catch (e) {
            let pf: ai.errors.ParseFailed => {
                return _ModelOutputError {
                    detail: pf.message ?? "output did not match DirectMove schema",
                    latency_ms: elapsed_ms(started),
                    usage: cap.to_usage(),
                    raw_output: pf.raw_output,
                    finish_reason: "parse_failed",
                    resolved_model: cap.resolved_model,
                    thinking: cap.thinking,
                };
            },
            let ref: ai.errors.Refused => {
                return _ModelOutputError {
                    detail: `model refused: ${ref.reason ?? "unknown"}`,
                    latency_ms: elapsed_ms(started),
                    usage: cap.to_usage(),
                    raw_output: cap.raw_output,
                    finish_reason: "refused",
                    resolved_model: cap.resolved_model,
                    thinking: cap.thinking,
                };
            },
            let fr: ai.errors.FinishReasonError => {
                return _ModelOutputError {
                    detail: `truncated/stopped output: ${fr.finish_reason}`,
                    latency_ms: elapsed_ms(started),
                    usage: cap.to_usage(),
                    raw_output: fr.raw_output,
                    finish_reason: `${fr.finish_reason}`,
                    resolved_model: cap.resolved_model,
                    thinking: cap.thinking,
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
        return _ParsedDirectMove {
            uci: val.uci,
            plan: null,
            usage: used,
            latency_ms: elapsed_ms(started),
            raw_output: cap.raw_output,
            resolved_model: cap.resolved_model,
            thinking: cap.thinking,
        };
    }
}

// Protocol v3 (zero-tool direct move): sends bordered 2D Unicode board + FEN +
// move history + legal moves on turn 1; retries up to MAX_MISTAKES with native
// assistant/user feedback on illegal or unparseable moves.
function llm_choose_move_v3(
    bridge: ChessBridge,
    ctx: MoveContext,
    llm_client: ai.Client,
    with_plan: bool = false,
    backoff_secs: int[] = TRANSIENT_BACKOFF_SECS,
    model_name: string = "",
) -> MoveOutcome {
    let legal_uci = bridge
        .legal_moves(ctx.start_fen, moves = ctx.moves_uci)
        .moves.map((m) -> { m.uci });
    let view = bridge.board_view(ctx.start_fen, moves = ctx.moves_uci, borders = true);
    let board_prompt = direct_board_prompt(ctx, view.unicode, legal_uci);
    let st = _DialogState.empty();
    let prev_attempt: string? = null;
    let retry_feedback: string? = null;

    while (st.mistakes < MAX_MISTAKES) {
        st.turns += 1;
        match (
            invoke_direct_move(
                board_prompt,
                llm_client,
                with_plan = with_plan,
                prev_attempt = prev_attempt,
                retry_feedback = retry_feedback,
                backoff_secs = backoff_secs,
            )
        ) {
            let bad: _ModelOutputError => {
                st.mistakes += 1;
                st.record(
                    "parse_error",
                    null,
                    false,
                    null,
                    bad.usage,
                    bad.latency_ms,
                    raw_output = bad.raw_output,
                    finish_reason = bad.finish_reason,
                    resolved_model = bad.resolved_model,
                    thinking = bad.thinking,
                    thinking_kind = classify_thinking_kind(
                        bad.resolved_model ?? model_name,
                        bad.thinking,
                        bad.usage.reasoning_tokens,
                    ),
                );
                prev_attempt = bad.raw_output ?? "(invalid response)";
                retry_feedback = `Your reply could not be parsed (${bad.detail}). Pick strictly one move from the Legal moves list above and return valid JSON.`;
            },
            let ok: _ParsedDirectMove => {
                let tkind = classify_thinking_kind(
                    ok.resolved_model ?? model_name,
                    ok.thinking,
                    ok.usage.reasoning_tokens,
                );
                if (
                    ctx.ply == 0
                        && st.turns == 1
                        && ok.usage.input_tokens > PROMPT_BLOAT_WARN_TOKENS_V3
                ) {
                    log.warn(
                        `prompt bloat detected on ply 1 turn 1 (${ok.usage.input_tokens} input tokens vs ~1300 expected) — check endpoint system-prompt configuration`,
                    );
                }
                let uci = ok.uci.trim().to_lower_case();
                if (legal_uci.includes(uci)) {
                    st.record(
                        "make_move",
                        uci,
                        true,
                        null,
                        ok.usage,
                        ok.latency_ms,
                        plan = ok.plan,
                        raw_output = ok.raw_output,
                        resolved_model = ok.resolved_model,
                        thinking = ok.thinking,
                        thinking_kind = tkind,
                    );
                    return st.to_chosen(uci);
                }
                st.mistakes += 1;
                let check = bridge.apply_move(ctx.start_fen, ok.uci, moves = ctx.moves_uci);
                st.record(
                    "make_move",
                    ok.uci,
                    false,
                    check.castling_diagnostic,
                    ok.usage,
                    ok.latency_ms,
                    plan = ok.plan,
                    raw_output = ok.raw_output,
                    resolved_model = ok.resolved_model,
                    thinking = ok.thinking,
                    thinking_kind = tkind,
                );
                prev_attempt = ok.raw_output ?? if let p: string = ok.plan {
                    `{"plan": "${p}", "uci": "${ok.uci}"}`
                } else {
                    `{"uci": "${ok.uci}"}`
                };
                retry_feedback = `"${ok.uci}" is not a legal Chess960 UCI move here. Pick strictly from the Legal moves list above and reply with valid JSON.`;
            },
        }
    }

    st.to_failed("too_many_wrong_actions")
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

class GameCheckpoint {
    schema_version: int,
    position_id: int,
    start_fen: string,
    white_name: string,
    black_name: string,
    current_fen: string,
    turn: Side,
    ply: int,
    moves_uci: string[],
    moves_san: string[],
    plies: PlyRecord[],
    white_stats: SideStats,
    black_stats: SideStats,
    accumulated_duration_ms: int,
}

function _parent_dir(path: string) -> string? throws never {
    let parts = path.split("/");
    if (parts.length() <= 1) {
        return null;
    }
    let out: string[] = [];
    let i = 0;
    while (i < parts.length() - 1) {
        if let p: string = parts.at(i) {
            out.push(p);
        }
        i += 1;
    }
    let joined = out.join("/");
    if (joined.length() == 0) {
        null
    } else {
        joined
    }
}

function _try_load_checkpoint(
    path: string,
    schema_version: int,
    position_id: int,
    start_fen: string,
    white_name: string,
    black_name: string,
) -> GameCheckpoint? throws never {
    let exists = baml.fs.exists(path) catch (e) {
        baml.errors.Io => false,
    };
    if (!exists) {
        return null;
    }
    let text = baml.fs.read(path) catch (e) {
        baml.errors.Io => return null,
        baml.errors.ParseError => return null,
    };
    let decoded = baml.json.decode<GameCheckpoint>(text) catch (e) {
        baml.json.ParseError => null,
        baml.json.DecodeError => null,
    };
    if let cp: GameCheckpoint = decoded {
        if (
            cp.schema_version == schema_version
                && cp.position_id == position_id
                && cp.start_fen == start_fen
                && cp.white_name == white_name
                && cp.black_name == black_name
                && cp.ply > 0
                && cp.ply == cp.plies.length()
                && cp.moves_uci.length() == cp.ply
                && cp.moves_san.length() == cp.ply
        ) {
            return cp;
        }
    }
    null
}

function _save_checkpoint(path: string, cp: GameCheckpoint) -> void throws never {
    if let dir: string = _parent_dir(path) {
        baml.fs.mkdir(dir, baml.fs.MkdirOptions { recursive: true }) catch (e) {
            baml.errors.Io => {
                log.warn(`checkpoint mkdir failed for ${dir}: ${e}`);
                return;
            },
        };
    }
    let payload = baml.json.stringify(cp) catch (e) {
        baml.json.SerializationError => {
            log.warn(`checkpoint serialize failed for ${path}: ${e}`);
            return;
        },
    };
    baml.fs.write_atomic(path, payload.to_utf8()) catch (e) {
        baml.errors.Io => {
            log.warn(`checkpoint write failed for ${path}: ${e}`);
        },
    };
}

function play_game(
    position_id: int,
    white: Player,
    black: Player,
    schema_version: int = GAME_LOG_SCHEMA_VERSION,
    checkpoint_path: string? = null,
) -> GameLog throws GameError {
    match (
        play_window(
            position_id,
            white,
            black,
            MAX_MOVES * 2,
            schema_version = schema_version,
            checkpoint_path = checkpoint_path,
        )
    ) {
        let log: GameLog => log,
        let partial: CensoredOpening => throw BridgeError {
            message: "unexpected censored game",
        },
    }
}

// An administratively stopped opening cannot be decoded as a game or counted as a draw.
class CensoredOpening {
    status: "censored",
    position_id: int,
    white_name: string,
    black_name: string,
    start_fen: string,
    final_fen: string,
    plies: PlyRecord[],
}

function play_window(
    position_id: int,
    white: Player,
    black: Player,
    stop_ply: int,
    schema_version: int = PROTOCOL_V3_SCHEMA_VERSION,
    checkpoint_path: string? = null,
) -> GameLog | CensoredOpening throws GameError {
    if (stop_ply < 1 || stop_ply > MAX_MOVES * 2) {
        throw baml.errors.InvalidArgument {
            message: "invalid stopping ply",
        };
    }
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
    let prior_duration_ms = 0;

    if let cp_path: string = checkpoint_path {
        if let cp: GameCheckpoint = _try_load_checkpoint(
            cp_path,
            schema_version,
            position_id,
            start.fen,
            white.name(),
            black.name(),
        ) {
            current_fen = cp.current_fen;
            turn = cp.turn;
            ply = cp.ply;
            moves_uci = cp.moves_uci;
            moves_san = cp.moves_san;
            plies = cp.plies;
            white_stats = cp.white_stats;
            black_stats = cp.black_stats;
            prior_duration_ms = cp.accumulated_duration_ms;
            log.info(
                `checkpoint resume: pos=${position_id} ${white.name()} vs ${black.name()} at ply ${ply}`,
            );
        }
    }

    if (ply > stop_ply) {
        throw baml.errors.InvalidArgument {
            message: "checkpoint exceeds requested window",
        };
    }
    while (ply < stop_ply) {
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
                if let cp_path: string = checkpoint_path {
                    _save_checkpoint(cp_path, GameCheckpoint {
                        schema_version: schema_version,
                        position_id: position_id,
                        start_fen: start.fen,
                        white_name: white.name(),
                        black_name: black.name(),
                        current_fen: current_fen,
                        turn: turn,
                        ply: ply,
                        moves_uci: moves_uci,
                        moves_san: moves_san,
                        plies: plies,
                        white_stats: white_stats,
                        black_stats: black_stats,
                        accumulated_duration_ms: prior_duration_ms + elapsed_ms(started),
                    });
                }
            },
        }
    }

    if (reason == "max_moves" && stop_ply < MAX_MOVES * 2) {
        return CensoredOpening {
            status: "censored",
            position_id: position_id,
            white_name: white.name(),
            black_name: black.name(),
            start_fen: start.fen,
            final_fen: current_fen,
            plies: plies,
        };
    }
    let pgn = bridge.export_pgn(
        start.fen,
        moves_uci,
        white.name(),
        black.name(),
        pgn_result(winner),
    ).pgn;

    let white_protocol: LlmProtocol? = match (white) {
        let lp: LlmPlayer => lp.protocol,
        _ => null,
    };
    let black_protocol: LlmProtocol? = match (black) {
        let lp: LlmPlayer => lp.protocol,
        _ => null,
    };
    let has_llm = white.kind() == "llm" || black.kind() == "llm";
    let recorded_temp: float? = if (!has_llm) {
        null
    } else {
        let w_ok = if (white.kind() == "llm") {
            root.agents.supports_explicit_temperature(white.name())
        } else {
            true
        };
        let b_ok = if (black.kind() == "llm") {
            root.agents.supports_explicit_temperature(black.name())
        } else {
            true
        };
        if (w_ok && b_ok) {
            root.agents.GATEWAY_TEMPERATURE
        } else {
            null
        }
    };

    GameLog {
        schema_version: schema_version,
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
        duration_ms: prior_duration_ms + elapsed_ms(started),
        pgn: pgn,
        python_chess_version: version.python_chess_version,
        stockfish_name: version.stockfish_name,
        white_protocol: white_protocol,
        black_protocol: black_protocol,
        temperature: recorded_temp,
        max_tokens: if (has_llm) {
            root.agents.GATEWAY_MAX_TOKENS
        } else {
            null
        },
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

test "protocol v3 direct move commits in 1 turn and recovers via multi-turn retry" {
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

    // 1-turn legal direct move
    let clean_fake = _ScriptedClient {
        replies: [`{"uci": "e2e4"}`],
        cursor: 0,
    };
    match (llm_choose_move_v3(bridge, ctx, clean_fake, with_plan = false)) {
        let ok: MoveChosen => {
            assert.equal(ok.uci, "e2e4");
            assert.equal(ok.dialog_turns, 1);
            assert.equal(ok.mistakes, 0);
            assert.equal(ok.get_board_count, 0);
            assert.equal(ok.get_legal_count, 0);
        },
        MoveFailed => assert.is_true(false),
    };

    // Illegal attempt followed by clean retry recovery
    let retry_fake = _ScriptedClient {
        replies: [`{"uci": "e2e5"}`, `{"uci": "d2d4"}`],
        cursor: 0,
    };
    match (llm_choose_move_v3(bridge, ctx, retry_fake, with_plan = false)) {
        let ok: MoveChosen => {
            assert.equal(ok.uci, "d2d4");
            assert.equal(ok.dialog_turns, 2);
            assert.equal(ok.mistakes, 1);
        },
        MoveFailed => assert.is_true(false),
    };

    // Optional CoT plan variant
    let cot_fake = _ScriptedClient {
        replies: [`{"plan": "Control the center.", "uci": "c2c4"}`],
        cursor: 0,
    };
    match (llm_choose_move_v3(bridge, ctx, cot_fake, with_plan = true)) {
        let ok: MoveChosen => {
            assert.equal(ok.uci, "c2c4");
            assert.equal(ok.dialog_turns, 1);
            assert.equal(ok.mistakes, 0);
        },
        MoveFailed => assert.is_true(false),
    }
}

test "thinking extraction and taxonomy classify summary, raw_cot, redacted, and none" {
    let openai_body = `{"choices":[{"message":{"role":"assistant","content":"ok","reasoning_content":"Checking castling on d1/g1."}}]}`;
    assert.equal(
        extract_reasoning_from_http_body(openai_body) ?? "",
        "Checking castling on d1/g1.",
    );
    let claude_body = `{"content":[{"type":"thinking","thinking":"Evaluating rook lift."},{"type":"text","text":"ok"}]}`;
    assert.equal(
        extract_reasoning_from_http_body(claude_body) ?? "",
        "Evaluating rook lift.",
    );
    let resp_body =
        `{"output":[{"type":"reasoning","summary":[{"text":"Comparing e2e4 and c2c4."}]}]}`;
    assert.equal(
        extract_reasoning_from_http_body(resp_body) ?? "",
        "Comparing e2e4 and c2c4.",
    );
    assert.equal(
        classify_thinking_kind("cc/claude-opus-5(medium)", "Checking castling", 120),
        "summary",
    );
    assert.equal(
        classify_thinking_kind("mistral/zai-glm-5-3-flash(high)", "Checking castling", 120),
        "raw_cot",
    );
    assert.equal(
        classify_thinking_kind("cx/gpt-6-luna(medium)", null, 198),
        "redacted",
    );
    assert.equal(
        classify_thinking_kind("cc/claude-opus-5(none)", null, 0),
        "none",
    )
}

test "play_game resumes cleanly from a mid-game checkpoint" {
    let ckpt_path = "/tmp/chess960_test_resume_ckpt.json";
    let had_old = baml.fs.exists(ckpt_path) catch (e) {
        baml.errors.Io => false,
    };
    if (had_old) {
        baml.fs.remove(ckpt_path) catch (e) {
            baml.errors.Io => {},
        };
    }

    // Play a deterministic Random vs Random game once with no checkpoint as reference.
    let w = RandomPlayer { seed: 42 };
    let b = RandomPlayer { seed: 99 };
    let full = play_game(518, w, b, schema_version = PROTOCOL_V3_SCHEMA_VERSION);
    assert.is_true(full.plies.length() >= 4);

    // Synthesize a checkpoint at ply 2 from the reference game, preserving a fake thinking trace.
    let split_ply = 2;
    let prefix_plies: PlyRecord[] = [];
    let prefix_uci: string[] = [];
    let prefix_san: string[] = [];
    let w_stats = SideStats.empty();
    let b_stats = SideStats.empty();
    let i = 0;
    while (i < split_ply) {
        if let rec: PlyRecord = full.plies.at(i) {
            let patched = if (i == 0) {
                PlyRecord {
                    ...rec,
                    dialog: [
                        DialogStep {
                            turn: 1,
                            action: "make_move",
                            uci: rec.uci,
                            accepted: true,
                            castling_diagnostic: null,
                            input_tokens: 100,
                            output_tokens: 50,
                            reasoning_tokens: 30,
                            latency_ms: 10,
                            plan: null,
                            raw_output: null,
                            finish_reason: "stop",
                            cached_input_tokens: null,
                            resolved_model: null,
                            thinking: "Preserved checkpoint trace.",
                            thinking_kind: "raw_cot",
                        },
                    ],
                }
            } else {
                rec
            };
            prefix_plies.push(patched);
            prefix_uci.push(rec.uci);
            prefix_san.push(rec.san);
            if (rec.side == "white") {
                w_stats.dialog_turns += rec.dialog_turns;
            } else {
                b_stats.dialog_turns += rec.dialog_turns;
            }
        }
        i += 1;
    }
    let last_prefix = prefix_plies.at(split_ply - 1);
    let resume_fen = if let lp: PlyRecord = last_prefix {
        lp.fen_after
    } else {
        full.start_fen
    };
    _save_checkpoint(ckpt_path, GameCheckpoint {
        schema_version: PROTOCOL_V3_SCHEMA_VERSION,
        position_id: 518,
        start_fen: full.start_fen,
        white_name: w.name(),
        black_name: b.name(),
        current_fen: resume_fen,
        turn: "white",
        ply: split_ply,
        moves_uci: prefix_uci,
        moves_san: prefix_san,
        plies: prefix_plies,
        white_stats: w_stats,
        black_stats: b_stats,
        accumulated_duration_ms: 1234,
    });

    // Resume from ply 2 and verify exact move-by-move equivalence + preserved thinking trace + duration.
    let resumed = play_game(
        518,
        w,
        b,
        schema_version = PROTOCOL_V3_SCHEMA_VERSION,
        checkpoint_path = ckpt_path,
    );
    baml.fs.remove(ckpt_path) catch (e) {
        baml.errors.Io => {},
    };
    assert.equal(resumed.final_fen, full.final_fen);
    assert.equal(resumed.plies_played, full.plies_played);
    assert.equal(resumed.winner, full.winner);
    assert.equal(resumed.reason, full.reason);
    assert.equal(resumed.pgn, full.pgn);
    assert.is_true(resumed.duration_ms >= 1234);
    let p0_thinking = if let p0: PlyRecord = resumed.plies.at(0) {
        if let d0: DialogStep = p0.dialog.at(0) {
            d0.thinking ?? ""
        } else {
            ""
        }
    } else {
        ""
    };
    assert.equal(p0_thinking, "Preserved checkpoint trace.")
}
