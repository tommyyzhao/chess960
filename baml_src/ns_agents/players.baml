// LLM dialog protocol, unified OpenAI-compatible client builder, and deterministic Random PRNG.
// Every DialogAction variant carries an explicit literal `action` discriminator
// so the JSON schema and parser distinguish all three actions unambiguously.

const DEFAULT_GATEWAY_URL = "https://openrouter.ai/api/v1";
const GATEWAY_TIMEOUT_SECS = 180;
const GATEWAY_MAX_TOKENS = 32768;
const GATEWAY_TEMPERATURE = 0.0;
const GATEWAY_MAX_ATTEMPTS = 3;

class GetCurrentBoard {
    /// Always "get_current_board" to inspect the current board diagram and Shredder-FEN
    action: "get_current_board",
}

class GetLegalMoves {
    /// Always "get_legal_moves" to receive every legal move in Chess960 UCI notation
    action: "get_legal_moves",
}

class MakeMove {
    /// Always "make_move" to commit a move
    action: "make_move",
    /// Legal move in Chess960 UCI notation (castling = king captures its own rook, e.g. e1h1)
    uci: string,
}

type DialogAction = GetCurrentBoard | GetLegalMoves | MakeMove;

class DirectMove {
    /// Legal move in Chess960 UCI notation (castling = king captures its own rook, e.g. e1h1)
    uci: string,
}

class DirectMoveWithPlan {
    /// Brief 1-2 sentence candidate-move and tactical check before committing uci
    plan: string,
    /// Legal move in Chess960 UCI notation (castling = king captures its own rook, e.g. e1h1)
    uci: string,
}

// Strip benchmark-only harness modifiers like "(cot)" or "+cot" before sending
// the model slug to the upstream API, while keeping the canonical model name
// intact for independent Elo ratings.
function api_model_slug(canonical: string) -> string throws never {
    if (canonical.ends_with("(cot)")) {
        return canonical.replace("(cot)", "");
    }
    if (canonical.includes("+cot)")) {
        return canonical.replace("+cot)", ")");
    }
    canonical
}

function model_uses_cot(canonical: string) -> bool throws never {
    canonical.ends_with("(cot)") || canonical.includes("+cot)")
}

// OpenAI reasoning endpoints (o1/o3/o4/gpt-6-luna/gpt-6.2) reject an explicit
// `temperature` parameter with HTTP 400; omit it there and record `null` on GameLog.
function supports_explicit_temperature(model: string) -> bool throws never {
    let m = model.to_lower_case();
    if (
        m.includes("gpt-6-luna")
            || m.includes("gpt-6.2")
            || m.includes("/o1")
            || m.includes("/o3")
            || m.includes("/o4")
    ) {
        return false;
    }
    true
}

function effective_temperature(model: string, requested: float? = GATEWAY_TEMPERATURE) -> float?
    throws never
{
    if (supports_explicit_temperature(model)) {
        requested
    } else {
        null
    }
}

function safe_env(name: string) -> string? throws never {
    baml.env.get(name) catch_all (_) {
        _ => null,
    }
}

function stream_enabled() -> bool throws never {
    if let v: string = safe_env("CHESS960_STREAM") {
        let s = v.trim().to_lower_case();
        return s == "1" || s == "true" || s == "yes";
    }
    false
}

function capture_thinking_enabled() -> bool throws never {
    if let v: string = safe_env("CHESS960_CAPTURE_THINKING") {
        let s = v.trim().to_lower_case();
        return !(s == "0" || s == "false" || s == "no");
    }
    true
}

function archive_dir() -> string? throws never {
    if let v: string = safe_env("CHESS960_ARCHIVE_DIR") {
        let s = v.trim();
        if (s.length() > 0) {
            return s;
        }
    }
    null
}

// Single source of truth for OpenAI-compatible LLM clients.
// Overrides: CHESS960_GATEWAY_URL, CHESS960_GATEWAY_KEY, CHESS960_STREAM.
// Model argument is the endpoint's model slug, optionally including a thinking/
// reasoning-level suffix so each effort level is rated independently.
function gateway_client(model: string, temperature: float? = GATEWAY_TEMPERATURE) -> ai.Client
    throws baml.errors.InvalidArgument
{
    let base_url = safe_env("CHESS960_GATEWAY_URL") ?? DEFAULT_GATEWAY_URL;
    let api_key = safe_env("CHESS960_GATEWAY_KEY");
    if (!api_key) {
        throw baml.errors.InvalidArgument {
            message: "CHESS960_GATEWAY_KEY is not set; export your API key before running LLM games",
        };
    }
    let eff_temp = effective_temperature(model, requested = temperature);
    let timeout_secs = if let raw: string = safe_env("CHESS960_GATEWAY_TIMEOUT_SECS") {
        let parsed = baml.json.decode<int>(raw) catch_all (_) {
            _ => GATEWAY_TIMEOUT_SECS,
        };
        if (parsed >= 30) {
            parsed
        } else {
            GATEWAY_TIMEOUT_SECS
        }
    } else {
        GATEWAY_TIMEOUT_SECS
    };
    let req_body: json? = if (stream_enabled()) {
        if (capture_thinking_enabled()) {
            { "include_reasoning": true }
        } else {
            null
        }
    } else {
        if (capture_thinking_enabled()) {
            { "stream": false, "include_reasoning": true }
        } else {
            { "stream": false }
        }
    };
    let inner = openai.GenericClient.new(
        model = api_model_slug(model),
        base_url = base_url,
        api_key = api_key,
        request_body = req_body,
        timeout = baml.time.Duration.from_seconds(timeout_secs),
        temperature = eff_temp,
        max_tokens = GATEWAY_MAX_TOKENS,
    );
    ai.clients.Retry.new(inner = inner, max_attempts = GATEWAY_MAX_ATTEMPTS)
}

client DefaultLlm = ai.clients.Retry.new(
    inner = openai.GenericClient.new(
        model = "anthropic/claude-haiku-4.5",
        base_url = env.CHESS960_GATEWAY_URL,
        api_key = env.CHESS960_GATEWAY_KEY,
        request_body = { "stream": false },
        timeout = baml.time.Duration.from_seconds(GATEWAY_TIMEOUT_SECS),
        temperature = GATEWAY_TEMPERATURE,
        max_tokens = GATEWAY_MAX_TOKENS,
    ),
    max_attempts = GATEWAY_MAX_ATTEMPTS,
);

function DialogTurn(transcript: string) -> DialogAction {
    client: DefaultLlm
    prompt: `
        ${role("system")}
        You are playing a game of Chess960 (Fischer Random chess).
        Rules are standard chess except the starting back-rank arrangement varies and castling lands the king on g/c-file and rook on f/d-file as in standard chess.
        Moves use Chess960 UCI notation: a castling move is written as the king capturing its own rook (for example, e1h1 for kingside castling when the king is on e1 and the kingside rook is on h1 — NOT e1g1).

        You interact through exactly three actions, returning ONE JSON action per reply:
        - {"action": "get_current_board"} — view the current board diagram and Shredder-FEN
        - {"action": "get_legal_moves"} — list all legal moves in Chess960 UCI notation
        - {"action": "make_move", "uci": "<move>"} — commit your chosen legal move

        Choose exactly one action now based on the dialog so far.

        ${ctx.output_format()}
        ${cache()}

        ${role("user")}
        ${transcript}
    `
}

// Protocol v3 (zero-tool direct move): bordered 2D Unicode board + Shredder-FEN
// + move history + legal moves are always in context from turn 1.
function ChooseMove(board_prompt: string) -> DirectMove {
    client: DefaultLlm
    prompt: `
        ${role("system")}
        You are playing Chess960 (Fischer Random chess) at your highest possible strength.
        Rules are standard chess except the starting back-rank arrangement varies and castling lands the king on g/c-file and rook on f/d-file as in standard chess.
        Moves use Chess960 UCI notation (e.g. e2e4, g7g8q for promotion; castling is written as the king capturing its own rook, e.g. e1h1 — NOT e1g1).

        Choose the single strongest legal move from the provided board and legal moves list.

        ${ctx.output_format()}
        ${cache()}

        ${role("user")}
        ${board_prompt}
    `
}

function ChooseMoveRetry(
    board_prompt: string,
    prev_attempt: string,
    retry_feedback: string,
) -> DirectMove {
    client: DefaultLlm
    prompt: `
        ${role("system")}
        You are playing Chess960 (Fischer Random chess) at your highest possible strength.
        Rules are standard chess except the starting back-rank arrangement varies and castling lands the king on g/c-file and rook on f/d-file as in standard chess.
        Moves use Chess960 UCI notation (e.g. e2e4, g7g8q for promotion; castling is written as the king capturing its own rook, e.g. e1h1 — NOT e1g1).

        Choose the single strongest legal move from the provided board and legal moves list.

        ${ctx.output_format()}
        ${cache()}

        ${role("user")}
        ${board_prompt}

        ${role("assistant")}
        ${prev_attempt}

        ${role("user")}
        ${retry_feedback}
    `
}

function ChooseMoveWithPlan(board_prompt: string) -> DirectMoveWithPlan {
    client: DefaultLlm
    prompt: `
        ${role("system")}
        You are playing Chess960 (Fischer Random chess) at your highest possible strength.
        Rules are standard chess except the starting back-rank arrangement varies and castling lands the king on g/c-file and rook on f/d-file as in standard chess.
        Moves use Chess960 UCI notation (e.g. e2e4, g7g8q for promotion; castling is written as the king capturing its own rook, e.g. e1h1 — NOT e1g1).

        Write a brief 1-2 sentence candidate check in "plan", then commit the single strongest legal move from the legal moves list in "uci".

        ${ctx.output_format()}
        ${cache()}

        ${role("user")}
        ${board_prompt}
    `
}

function ChooseMoveWithPlanRetry(
    board_prompt: string,
    prev_attempt: string,
    retry_feedback: string,
) -> DirectMoveWithPlan {
    client: DefaultLlm
    prompt: `
        ${role("system")}
        You are playing Chess960 (Fischer Random chess) at your highest possible strength.
        Rules are standard chess except the starting back-rank arrangement varies and castling lands the king on g/c-file and rook on f/d-file as in standard chess.
        Moves use Chess960 UCI notation (e.g. e2e4, g7g8q for promotion; castling is written as the king capturing its own rook, e.g. e1h1 — NOT e1g1).

        Write a brief 1-2 sentence candidate check in "plan", then commit the single strongest legal move from the legal moves list in "uci".

        ${ctx.output_format()}
        ${cache()}

        ${role("user")}
        ${board_prompt}

        ${role("assistant")}
        ${prev_attempt}

        ${role("user")}
        ${retry_feedback}
    `
}

// Deterministic uniform-ish PRNG for the Random baseline.
// Uses upper bits of a 31-bit LCG (avoiding the low-bit alternating-parity trap)
// and stays safe for arbitrary signed seeds without overflowing 64-bit int.
function random_uci(moves: string[], seed: int) -> string throws baml.errors.InvalidArgument {
    let n = moves.length();
    if (n == 0) {
        throw baml.errors.InvalidArgument {
            message: "random_uci called with no legal moves",
        };
    }
    let s = seed.abs() % 2147483647;
    let x1 = (s * 1103515245 + 12345) % 2147483648;
    let x2 = (x1 * 1103515245 + 12345) % 2147483648;
    let hi = (x2 / 65536).abs();
    let idx = hi % n;
    moves.at(idx) ?? moves.at(0) ?? ""
}

test "random_uci is deterministic, handles negative/large seeds, and does not alternate parity" {
    let moves = [
        "a2a3",
        "a2a4",
        "b2b3",
        "b2b4",
        "c2c3",
        "c2c4",
        "d2d3",
        "d2d4",
        "e2e3",
        "e2e4",
        "f2f3",
        "f2f4",
        "g2g3",
        "g2g4",
        "h2h3",
        "h2h4",
        "b1a3",
        "b1c3",
        "g1f3",
        "g1h3",
    ];
    assert.equal(random_uci(moves, 42), random_uci(moves, 42));
    assert.is_true(moves.includes(random_uci(moves, -999)));
    assert.is_true(moves.includes(random_uci(moves, 999999999)));
    // Check that consecutive seeds hit both even and odd indices (not locked to one parity).
    let evens = 0;
    let odds = 0;
    let i = 0;
    while (i < 40) {
        let pick = random_uci(moves, i * 100000);
        let idx = moves.find_index((m) -> { m == pick }) ?? -1;
        assert.is_true(idx >= 0);
        if (idx % 2 == 0) {
            evens += 1;
        } else {
            odds += 1;
        }
        i += 1;
    }
    assert.is_true(evens > 5 && odds > 5)
}

test "dialog prompt and parser distinguish all three actions cleanly" {
    let p = DialogTurn@spec("transcript").prompt().to_string();
    assert.is_true(p.includes("get_current_board"));
    assert.is_true(p.includes("get_legal_moves"));
    assert.is_true(p.includes("make_move"));

    let a_board = DialogTurn@spec("t").parse(`{"action": "get_current_board"}`);
    assert.is_true(a_board is GetCurrentBoard);

    let a_legal = DialogTurn@spec("t").parse(`{"action": "get_legal_moves"}`);
    assert.is_true(a_legal is GetLegalMoves);

    let a_move = DialogTurn@spec("t").parse(`{"action": "make_move", "uci": "e1h1"}`);
    assert.is_true(a_move is MakeMove);
    match (a_move) {
        MakeMove { uci: let u } => assert.equal(u, "e1h1"),
        _ => assert.is_true(false),
    }
}
