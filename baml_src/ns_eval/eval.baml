// Evaluation: truly stratified Chess960 paired suite, 1D MLE & joint Anchored
// Bradley-Terry MLE Elo with Fisher 95% CI, calibrated anchor loading, and
// per-model summaries (#518 control vs Chess960 delta, castling, tokens).

const RANDOM_ELO = 250.0;
const CALIBRATION_DIR = "results/calibration";
const CALIBRATION_ANCHORS_PATH = "results/calibration/anchors.json";

// Fallback Stockfish-19 skill-level anchors (Level 0..20) used only when an
// anchor is not present in results/calibration/anchors.json.
const ENGINE_LEVEL_ELO: float[] = [
    1320.0,
    1420.0,
    1520.0,
    1620.0,
    1720.0,
    1820.0,
    1920.0,
    2020.0,
    2120.0,
    2220.0,
    2320.0,
    2420.0,
    2520.0,
    2620.0,
    2720.0,
    2820.0,
    2920.0,
    3020.0,
    3120.0,
    3220.0,
    3320.0,
];

class EloBlock {
    opponent_name: string,
    opponent_elo: float,
    wins: int,
    draws: int,
    losses: int,
}

class EloEstimate {
    elo: float?,
    ci_low: float?,
    ci_high: float?,
    games: int,
}

class CalibratedAnchor {
    name: string,
    elo: float,
    ci_low: float?,
    ci_high: float?,
    games: int,
    is_reference: bool,
}

class CalibrationReport {
    generated_at_utc: string,
    reference_anchor: string,
    reference_elo: float,
    total_games: int,
    positions: int[],
    anchors: CalibratedAnchor[],
}

class ModelSummary {
    name: string,
    base_model: string,
    thinking_level: string,
    kind: root.game.PlayerKind,
    games: int,
    wins: int,
    draws: int,
    losses: int,
    completion_rate: float,
    avg_plies: float,
    total_mistakes: int,
    mistakes_per_game: float,
    total_dialog_turns: int,
    turns_per_ply: float,
    castling_attempts: int,
    castling_successes: int,
    castling_std_uci_errors: int,
    castling_san_errors: int,
    castling_illegal_errors: int,
    castling_rate: float?,
    avg_tokens_per_game: float,
    total_input_tokens: int,
    total_output_tokens: int,
    total_reasoning_tokens: int,
    avg_cost_usd_per_game: float?,
    total_cost_usd: float?,
    chess960_games: int,
    chess960_score_pct: float?,
    control_518_games: int,
    control_518_score_pct: float?,
    random_games: int,
    random_score_pct: float?,
    engine_games: int,
    engine_score_pct: float?,
    llm_games: int,
    llm_score_pct: float?,
    elo: float?,
    elo_ci_low: float?,
    elo_ci_high: float?,
}

// Clean Chess960 DialogTurn opening prompt baseline (~420 tokens) and threshold
// above which per-turn system-prompt overhead is stripped when estimating
// normalized benchmark tokens and public API cost per game.
const CLEAN_OPENING_PROMPT_TOKENS = 420;
const INJECTED_OVERHEAD_THRESHOLD = 1000;

function normalized_input_tokens(g: root.game.GameLog, side: root.game.Side) -> int throws never {
    let raw_in = match (side) {
        "white" => g.white_input_tokens,
        "black" => g.black_input_tokens,
    };
    let turns = match (side) {
        "white" => g.white_dialog_turns,
        "black" => g.black_dialog_turns,
    };
    if (raw_in <= 0 || turns <= 0) {
        return raw_in;
    }
    let min_turn_in = 0;
    for (let pl in g.plies) {
        if (pl.side == side) {
            for (let step in pl.dialog) {
                if (
                    step.input_tokens > 0 && (min_turn_in == 0 || step.input_tokens < min_turn_in)
                ) {
                    min_turn_in = step.input_tokens;
                }
            }
        }
    }
    if (min_turn_in == 0) {
        min_turn_in = raw_in / turns;
    }
    if (min_turn_in <= INJECTED_OVERHEAD_THRESHOLD) {
        return raw_in;
    }
    let overhead_per_turn = min_turn_in - CLEAN_OPENING_PROMPT_TOKENS;
    let adjusted = raw_in - turns * overhead_per_turn;
    let floor = turns * CLEAN_OPENING_PROMPT_TOKENS;
    if (adjusted > floor) {
        adjusted
    } else {
        floor
    }
}

// Approximate public API pricing (USD per 1M input / output tokens) for
// cost-efficiency analysis. Returns null when a model family is unpriced.
function model_price_per_million(base_model: string) -> (float, float)? throws never {
    let m = base_model.to_lower_case();
    if (m.includes("mistral-large")) {
        return (2.0, 6.0);
    }
    if (m.includes("mistral-medium")) {
        return (0.4, 2.0);
    }
    if (m.includes("glm-5-3-flash") || m.includes("glm-5.3-flash")) {
        return (0.15, 0.60);
    }
    if (m.includes("glm-5-3") || m.includes("glm-5.3")) {
        return (0.60, 2.20);
    }
    if (m.includes("deepseek") && m.includes("flash")) {
        return (0.20, 0.80);
    }
    if (m.includes("deepseek")) {
        return (0.28, 1.10);
    }
    if (m.includes("amazon-ergo")) {
        return (0.30, 1.20);
    }
    if (m.includes("minimax") && m.includes("flash")) {
        return (0.15, 0.60);
    }
    if (m.includes("muse-ember")) {
        return (0.20, 0.80);
    }
    if (m.includes("muse-spark")) {
        return (0.50, 2.00);
    }
    if (m.includes("haiku")) {
        return (0.80, 4.00);
    }
    if (m.includes("sonnet")) {
        return (3.00, 15.00);
    }
    if (m.includes("opus")) {
        return (15.00, 75.00);
    }
    null
}

function estimate_cost_usd(base_model: string, input_tokens: int, output_tokens: int) -> float?
    throws never
{
    if let rates: (float, float) = model_price_per_million(base_model) {
        let (let in_rate, let out_rate) = rates;
        return input_tokens * 1.0 * in_rate / 1000000.0
            + output_tokens * 1.0 * out_rate / 1000000.0;
    }
    null
}

// Parse canonical model slug into (base_model, thinking_level).
// Thinking level is ALWAYS preserved as part of the model's canonical name so
// e.g. "mistral/mistral-large-4(low)" and "mistral/mistral-large-4(high)"
// receive independent Elo ratings, CIs, and dataset files.
function split_model_thinking(name: string, kind: root.game.PlayerKind) -> (string, string)
    throws never
{
    if (kind != "llm") {
        return (name, "anchor");
    }
    if (name.ends_with(")") && name.includes("(")) {
        let parts = name.split("(");
        if (parts.length() >= 2) {
            let last = parts.at(parts.length() - 1) ?? "";
            let level = last.slice(0, last.length() - 1).trim();
            let base = parts.slice(0, parts.length() - 1).join("(");
            if (level.length() > 0 && base.length() > 0) {
                return (base, level);
            }
        }
    }
    if (name.ends_with("-thinking")) {
        return (name.slice(0, name.length() - 9), "thinking");
    }
    (name, "none")
}

function parse_prefix_int(name: string, prefix: string) -> int? {
    if (!name.starts_with(prefix)) {
        return null;
    }
    let rest = name.slice(prefix.length(), name.length());
    let head = rest.split("-").at(0) ?? "";
    baml.Int.parse(head) catch (e) {
        baml.errors.ParseError => null,
    }
}

// Default (uncalibrated) anchor Elo lookup. Returns null for non-anchor players (LLMs).
function default_anchor_elo(name: string) -> float? {
    if (name == "Random") {
        return RANDOM_ELO;
    }
    if let target: int = parse_prefix_int(name, "Stockfish-Elo") {
        return target * 1.0;
    }
    if let target: int = parse_prefix_int(name, "FSF-Elo") {
        return target * 1.0;
    }
    if let lvl: int = parse_prefix_int(name, "Stockfish-L") {
        return ENGINE_LEVEL_ELO.at(lvl);
    }
    if let lvl: int = parse_prefix_int(name, "Stockfish-") {
        return ENGINE_LEVEL_ELO.at(lvl);
    }
    null
}

// Load empirically calibrated Chess960 anchor Elos from results/calibration/anchors.json.
function load_calibrated_anchors() -> map<string, float> throws never {
    let out: map<string, float> = {};
    let exists = baml.fs.exists(CALIBRATION_ANCHORS_PATH) catch (e) {
        baml.errors.Io => false,
    };
    if (!exists) {
        return out;
    }
    let text = baml.fs.read(CALIBRATION_ANCHORS_PATH) catch (e) {
        baml.errors.Io => return out,
        baml.errors.ParseError => return out,
    };
    let report = baml.json.decode<CalibrationReport>(text) catch (e) {
        baml.json.ParseError => return out,
        baml.json.DecodeError => return out,
    };
    for (let a in report.anchors) {
        out.set(a.name, a.elo);
    }
    out
}

function anchor_elo(name: string, calibrated: map<string, float>? = null) -> float? {
    if let cal: map<string, float> = calibrated {
        if let v: float = cal.get(name) {
            return v;
        }
    }
    default_anchor_elo(name)
}

function expected_score(rating: float, opponent: float) -> float {
    1.0 / (1.0 + (10.0).pow(0.0 - (rating - opponent) / 400.0))
}

function estimate_elo(blocks: EloBlock[]) -> EloEstimate {
    let active = blocks.filter((b) -> { b.wins + b.draws + b.losses > 0 });
    let games = active.reduce((a, b) -> { a + b.wins + b.draws + b.losses }, 0);
    if (games == 0) {
        return EloEstimate {
            elo: null,
            ci_low: null,
            ci_high: null,
            games: 0,
        };
    }
    let total_wins = active.reduce((a, b) -> { a + b.wins }, 0);
    let total_draws = active.reduce((a, b) -> { a + b.draws }, 0);
    let score = (total_wins * 1.0 + 0.5 * total_draws * 1.0) / (games * 1.0);
    if (score <= 0.0 || score >= 1.0) {
        return EloEstimate {
            elo: null,
            ci_low: null,
            ci_high: null,
            games: games,
        };
    }

    let rating = active.reduce(
        (acc, b) -> {
            let n = (b.wins + b.draws + b.losses) * 1.0;
            acc + b.opponent_elo * n
        },
        0.0,
    ) / (games * 1.0);
    let k = (10.0).ln() / 400.0;
    let iter = 0;
    while (iter < 100) {
        iter += 1;
        let grad = 0.0;
        let info = 0.0;
        for (let b in active) {
            let n = (b.wins + b.draws + b.losses) * 1.0;
            let actual = (b.wins * 1.0 + 0.5 * b.draws * 1.0) / n;
            let e = expected_score(rating, b.opponent_elo);
            grad += n * (actual - e) * k;
            info += n * e * (1.0 - e) * k * k;
        }
        if (info <= 0.0) {
            break;
        }
        let step = grad / info;
        rating += step;
        if (rating > 4000.0) {
            rating = 4000.0;
        }
        if (rating < -1000.0) {
            rating = -1000.0;
        }
        if (step.abs() < 0.01) {
            break;
        }
    }

    let info = active.reduce(
        (acc, b) -> {
            let n = (b.wins + b.draws + b.losses) * 1.0;
            let e = expected_score(rating, b.opponent_elo);
            acc + n * e * (1.0 - e) * k * k
        },
        0.0,
    );
    let se = if (info > 0.0) { 1.0 / info.sqrt() } else { 0.0 };
    EloEstimate {
        elo: rating,
        ci_low: rating - 1.96 * se,
        ci_high: rating + 1.96 * se,
        games: games,
    }
}

// --- Joint Anchored Bradley-Terry MLE ---
// Combines BOTH LLM-vs-Anchor and LLM-vs-LLM head-to-head games onto one
// unified Chess960 Elo scale. Also powers engine-ladder calibration by pinning
// a single CCRL reference anchor and solving all other rungs empirically.

class _PairRecord {
    opponent: string,
    games: int,
    points: float,
}

function build_adjacency(logs: root.game.GameLog[]) -> map<string, map<string, _PairRecord>> {
    let adj: map<string, map<string, _PairRecord>> = {};
    for (let g in logs) {
        if (g.white_name == g.black_name) {
            continue;
        }
        let w_pts = match (g.winner) {
            "white" => 1.0,
            "black" => 0.0,
            "draw" => 0.5,
        };
        let b_pts = 1.0 - w_pts;

        let wm = adj.get(g.white_name) ?? {};
        let wr = wm.get(g.black_name)
            ?? _PairRecord {
                opponent: g.black_name,
                games: 0,
                points: 0.0,
            };
        wr.games += 1;
        wr.points += w_pts;
        wm.set(g.black_name, wr);
        adj.set(g.white_name, wm);

        let bm = adj.get(g.black_name) ?? {};
        let br = bm.get(g.white_name)
            ?? _PairRecord {
                opponent: g.white_name,
                games: 0,
                points: 0.0,
            };
        br.games += 1;
        br.points += b_pts;
        bm.set(g.white_name, br);
        adj.set(g.black_name, bm);
    }
    adj
}

// Ford (1957) necessary & sufficient condition for a finite, unique Bradley-Terry
// MLE: every unanchored player `u` must have BOTH (a) a non-zero-score path FROM
// a fixed anchor (so r_u is bounded above) AND (b) a non-zero-score path TO a
// fixed anchor (so r_u is bounded below). Iteratively pruning players that fail
// either direction eliminates both individual shutouts and disconnected cut sets.
function ratable_players(
    adj: map<string, map<string, _PairRecord>>,
    fixed_anchors: map<string, float>,
) -> string[] {
    let active: map<string, bool> = {};
    for (let name in adj.keys()) {
        if (fixed_anchors.get(name) == null) {
            active.set(name, true);
        }
    }

    let changed = true;
    while (changed) {
        changed = false;
        // Forward BFS along edges where `cur` scored > 0 against `opp` (upper-bounds opp).
        let can_lose_to_anchor: map<string, bool> = {};
        let q_up: string[] = [];
        // Reverse BFS along edges where `opp` scored > 0 against `cur` (lower-bounds opp).
        let can_beat_anchor: map<string, bool> = {};
        let q_dn: string[] = [];
        for (let a in fixed_anchors.keys()) {
            if (adj.get(a) != null) {
                can_lose_to_anchor.set(a, true);
                q_up.push(a);
                can_beat_anchor.set(a, true);
                q_dn.push(a);
            }
        }
        let h1 = 0;
        while (h1 < q_up.length()) {
            let cur = q_up.at(h1) ?? "";
            h1 += 1;
            if let m: map<string, _PairRecord> = adj.get(cur) {
                for (let rec in m.values()) {
                    let valid = fixed_anchors.get(rec.opponent) != null
                        || (active.get(rec.opponent) ?? false);
                    if (
                        valid
                            && rec.points > 0.0
                            && !(can_lose_to_anchor.get(rec.opponent) ?? false)
                    ) {
                        can_lose_to_anchor.set(rec.opponent, true);
                        q_up.push(rec.opponent);
                    }
                }
            }
        }
        let h2 = 0;
        while (h2 < q_dn.length()) {
            let cur = q_dn.at(h2) ?? "";
            h2 += 1;
            if let m: map<string, _PairRecord> = adj.get(cur) {
                for (let rec in m.values()) {
                    let valid = fixed_anchors.get(rec.opponent) != null
                        || (active.get(rec.opponent) ?? false);
                    let opp_scored = rec.points < rec.games * 1.0;
                    if (valid && opp_scored && !(can_beat_anchor.get(rec.opponent) ?? false)) {
                        can_beat_anchor.set(rec.opponent, true);
                        q_dn.push(rec.opponent);
                    }
                }
            }
        }
        for (let u in active.keys()) {
            if (!(active.get(u) ?? false)) {
                continue;
            }
            if (!(can_lose_to_anchor.get(u) ?? false) || !(can_beat_anchor.get(u) ?? false)) {
                active.set(u, false);
                changed = true;
            }
        }
    }

    let out = active.keys().filter((u) -> { active.get(u) ?? false });
    out.sort_by_key((n) -> { n });
    out
}

function fit_bradley_terry(
    logs: root.game.GameLog[],
    fixed_anchors: map<string, float>,
) -> map<string, EloEstimate> {
    let adj = build_adjacency(logs);
    let ratable = ratable_players(adj, fixed_anchors);
    let ratings: map<string, float> = {};
    for (let a in fixed_anchors.keys()) {
        if let v: float = fixed_anchors.get(a) {
            ratings.set(a, v);
        }
    }
    for (let u in ratable) {
        ratings.set(u, 1000.0);
    }

    let k = (10.0).ln() / 400.0;
    let sweep = 0;
    while (sweep < 200 && ratable.length() > 0) {
        sweep += 1;
        let max_delta = 0.0;
        for (let u in ratable) {
            let r_u = ratings.get(u) ?? 1000.0;
            let grad = 0.0;
            let info = 0.0;
            if let m: map<string, _PairRecord> = adj.get(u) {
                for (let rec in m.values()) {
                    if let r_o: float = ratings.get(rec.opponent) {
                        let n = rec.games * 1.0;
                        let e = expected_score(r_u, r_o);
                        grad += (rec.points - n * e) * k;
                        info += n * e * (1.0 - e) * k * k;
                    }
                }
            }
            if (info > 0.0) {
                let raw_step = grad / info;
                // Dampen large initial Newton steps for smooth global convergence.
                let step = if (raw_step > 400.0) {
                    400.0
                } else if (raw_step < -400.0) {
                    -400.0
                } else {
                    raw_step
                };
                let next_r = r_u + step;
                let clamped = if (next_r > 4000.0) {
                    4000.0
                } else if (next_r < -1000.0) {
                    -1000.0
                } else {
                    next_r
                };
                ratings.set(u, clamped);
                if (step.abs() > max_delta) {
                    max_delta = step.abs();
                }
            }
        }
        if (max_delta < 0.01) {
            break;
        }
    }

    let estimates: map<string, EloEstimate> = {};
    for (let u in ratable) {
        let r_u = ratings.get(u) ?? 1000.0;
        let info = 0.0;
        let g_count = 0;
        if let m: map<string, _PairRecord> = adj.get(u) {
            for (let rec in m.values()) {
                if let r_o: float = ratings.get(rec.opponent) {
                    let n = rec.games * 1.0;
                    let e = expected_score(r_u, r_o);
                    info += n * e * (1.0 - e) * k * k;
                    g_count += rec.games;
                }
            }
        }
        let se = if (info > 0.0) { 1.0 / info.sqrt() } else { 0.0 };
        estimates.set(u, EloEstimate {
            elo: r_u,
            ci_low: r_u - 1.96 * se,
            ci_high: r_u + 1.96 * se,
            games: g_count,
        });
    }
    estimates
}

// Resolve fixed anchor map for all non-LLM players appearing in `logs`,
// preferring calibrated values from results/calibration/anchors.json.
function resolve_fixed_anchors(logs: root.game.GameLog[]) -> map<string, float> throws never {
    let calibrated = load_calibrated_anchors();
    let fixed: map<string, float> = {};
    for (let g in logs) {
        if (g.white_kind != "llm") {
            if let v: float = anchor_elo(g.white_name, calibrated = calibrated) {
                fixed.set(g.white_name, v);
            }
        }
        if (g.black_kind != "llm") {
            if let v: float = anchor_elo(g.black_name, calibrated = calibrated) {
                fixed.set(g.black_name, v);
            }
        }
    }
    fixed
}

// Jointly solve Chess960 Elo ratings for all LLMs across both LLM-vs-Anchor
// and LLM-vs-LLM head-to-head games.
function fit_all_llm_elos(logs: root.game.GameLog[]) -> map<string, EloEstimate> throws never {
    let fixed = resolve_fixed_anchors(logs);
    fit_bradley_terry(logs, fixed)
}

// Stratified 40-position Chess960 suite + #518 standard-chess control (41 total).
// Scharnagl numbering is mixed-radix:
//   id = krn * 96 + queen * 16 + dark_bishop * 4 + light_bishop
// Sampling 4 positions per each of the 10 knight/RKR buckets with rotated bishop
// and queen coordinates guarantees uniform coverage of all 4 light-bishop files
// (10x each), all 4 dark-bishop files (10x each), all 10 KRN patterns (4x each),
// and all 6 queen placements (6-7x each).
function suite_positions() -> int[] {
    let positions: int[] = [];
    let krn = 0;
    while (krn < 10) {
        let j = 0;
        while (j < 4) {
            let lb = (krn + j) % 4;
            let db = (krn * 3 + j) % 4;
            let q = (krn * 2 + j) % 6;
            positions.push(krn * 96 + q * 16 + db * 4 + lb);
            j += 1;
        }
        krn += 1;
    }
    if (!positions.includes(518)) {
        positions.push(518);
    }
    positions
}

function parse_positions_csv(csv: string) -> int[]
    throws baml.errors.InvalidArgument | baml.errors.ParseError
{
    let trimmed = csv.trim();
    if (!trimmed) {
        return suite_positions();
    }
    let out: int[] = [];
    for (let raw in trimmed.split(",")) {
        let tok = raw.trim();
        if (!tok) {
            continue;
        }
        let id = baml.Int.parse(tok);
        if (id < 0 || id > 959) {
            throw baml.errors.InvalidArgument {
                message: `Chess960 position id out of range (0..959): ${id}`,
            };
        }
        if (!out.includes(id)) {
            out.push(id);
        }
    }
    if (out.length() == 0) {
        throw baml.errors.InvalidArgument {
            message: "positions_csv contained no valid position IDs",
        };
    }
    out
}

class _Perspective {
    log: root.game.GameLog,
    side: root.game.Side,
    opponent_name: string,
    opponent_kind: root.game.PlayerKind,
}

function perspectives_for(name: string, logs: root.game.GameLog[]) -> _Perspective[] {
    let out: _Perspective[] = [];
    for (let g in logs) {
        if (g.white_name == name) {
            out.push(_Perspective {
                log: g,
                side: "white",
                opponent_name: g.black_name,
                opponent_kind: g.black_kind,
            });
        }
        if (g.black_name == name) {
            out.push(_Perspective {
                log: g,
                side: "black",
                opponent_name: g.white_name,
                opponent_kind: g.white_kind,
            });
        }
    }
    out
}

function score_for(p: _Perspective) -> float {
    if (p.log.winner == "draw") {
        0.5
    } else if (p.log.winner == p.side) {
        1.0
    } else {
        0.0
    }
}

function pct_or_null(points: float, count: int) -> float? {
    if (count > 0) {
        points * 100.0 / (count * 1.0)
    } else {
        null
    }
}

class _SummaryAcc {
    wins: int,
    draws: int,
    losses: int,
    completed: int,
    total_plies: int,
    own_plies: int,
    mistakes: int,
    turns: int,
    castle_att: int,
    castle_ok: int,
    castle_std_uci: int,
    castle_san: int,
    castle_illegal: int,
    in_tok: int,
    out_tok: int,
    rsn_tok: int,
    c960_games: int,
    c960_pts: float,
    c518_games: int,
    c518_pts: float,
    rnd_games: int,
    rnd_pts: float,
    eng_games: int,
    eng_pts: float,
    llm_games: int,
    llm_pts: float,

    function empty() -> Self {
        _SummaryAcc {
            wins: 0,
            draws: 0,
            losses: 0,
            completed: 0,
            total_plies: 0,
            own_plies: 0,
            mistakes: 0,
            turns: 0,
            castle_att: 0,
            castle_ok: 0,
            castle_std_uci: 0,
            castle_san: 0,
            castle_illegal: 0,
            in_tok: 0,
            out_tok: 0,
            rsn_tok: 0,
            c960_games: 0,
            c960_pts: 0.0,
            c518_games: 0,
            c518_pts: 0.0,
            rnd_games: 0,
            rnd_pts: 0.0,
            eng_games: 0,
            eng_pts: 0.0,
            llm_games: 0,
            llm_pts: 0.0,
        }
    }

    function add(self, p: _Perspective) -> void {
        let g = p.log;
        let pts = score_for(p);
        self.total_plies += g.plies_played;
        match (p.side) {
            "white" => {
                self.own_plies += (g.plies_played + 1) / 2;
                self.mistakes += g.white_mistakes;
                self.turns += g.white_dialog_turns;
                self.castle_att += g.white_castling_attempts;
                self.castle_ok += g.white_castling_successes;
                self.in_tok += normalized_input_tokens(g, "white");
                self.out_tok += g.white_output_tokens;
                self.rsn_tok += g.white_reasoning_tokens;
            },
            "black" => {
                self.own_plies += g.plies_played / 2;
                self.mistakes += g.black_mistakes;
                self.turns += g.black_dialog_turns;
                self.castle_att += g.black_castling_attempts;
                self.castle_ok += g.black_castling_successes;
                self.in_tok += normalized_input_tokens(g, "black");
                self.out_tok += g.black_output_tokens;
                self.rsn_tok += g.black_reasoning_tokens;
            },
        }
        for (let rec in g.plies) {
            if (rec.side == p.side) {
                for (let cd in rec.castling_mistakes) {
                    match (cd) {
                        "standard_uci_castling" => {
                            self.castle_std_uci += 1;
                        },
                        "san_castling" => {
                            self.castle_san += 1;
                        },
                        "illegal_castling" => {
                            self.castle_illegal += 1;
                        },
                    }
                }
            }
        }
        if (pts == 1.0) {
            self.wins += 1;
        } else if (pts == 0.5) {
            self.draws += 1;
        } else {
            self.losses += 1;
        }
        let self_forfeited = if let fb: root.game.Side = g.forfeited_by {
            fb == p.side
        } else {
            false
        };
        if (!self_forfeited) {
            self.completed += 1;
        }
        if (g.position_id == 518) {
            self.c518_games += 1;
            self.c518_pts += pts;
        } else {
            self.c960_games += 1;
            self.c960_pts += pts;
        }
        match (p.opponent_kind) {
            "random" => {
                self.rnd_games += 1;
                self.rnd_pts += pts;
            },
            "engine" => {
                self.eng_games += 1;
                self.eng_pts += pts;
            },
            "llm" => {
                self.llm_games += 1;
                self.llm_pts += pts;
            },
        }
    }
}

function summarize(
    name: string,
    kind: root.game.PlayerKind,
    logs: root.game.GameLog[],
    elo_override: EloEstimate? = null,
) -> ModelSummary {
    let entries = perspectives_for(name, logs);
    let games = entries.length();
    let acc = _SummaryAcc.empty();
    for (let p in entries) {
        acc.add(p);
    }

    let elo = if let ov: EloEstimate = elo_override {
        ov
    } else if (kind == "llm") {
        let solved = fit_all_llm_elos(logs);
        solved.get(name)
            ?? EloEstimate {
                elo: null,
                ci_low: null,
                ci_high: null,
                games: 0,
            }
    } else {
        EloEstimate {
            elo: anchor_elo(name, calibrated = load_calibrated_anchors()),
            ci_low: null,
            ci_high: null,
            games: games,
        }
    };
    let denom = if (games > 0) { games * 1.0 } else { 1.0 };
    let total_tokens = acc.in_tok + acc.out_tok;
    let (let base_model, let thinking_level) = split_model_thinking(name, kind);
    let total_cost = if (kind == "llm" && total_tokens > 0) {
        estimate_cost_usd(base_model, acc.in_tok, acc.out_tok)
    } else {
        null
    };
    let avg_cost = if let tc: float = total_cost {
        if (games > 0) {
            tc / denom
        } else {
            null
        }
    } else {
        null
    };

    ModelSummary {
        name: name,
        base_model: base_model,
        thinking_level: thinking_level,
        kind: kind,
        games: games,
        wins: acc.wins,
        draws: acc.draws,
        losses: acc.losses,
        completion_rate: if (games > 0) {
            acc.completed * 100.0 / denom
        } else {
            0.0
        },
        avg_plies: if (games > 0) {
            acc.total_plies * 1.0 / denom
        } else {
            0.0
        },
        total_mistakes: acc.mistakes,
        mistakes_per_game: if (games > 0) {
            acc.mistakes * 1.0 / denom
        } else {
            0.0
        },
        total_dialog_turns: acc.turns,
        turns_per_ply: if (acc.own_plies > 0) {
            acc.turns * 1.0 / (acc.own_plies * 1.0)
        } else {
            0.0
        },
        castling_attempts: acc.castle_att,
        castling_successes: acc.castle_ok,
        castling_std_uci_errors: acc.castle_std_uci,
        castling_san_errors: acc.castle_san,
        castling_illegal_errors: acc.castle_illegal,
        castling_rate: pct_or_null(acc.castle_ok * 1.0, acc.castle_att),
        avg_tokens_per_game: if (games > 0) {
            total_tokens * 1.0 / denom
        } else {
            0.0
        },
        total_input_tokens: acc.in_tok,
        total_output_tokens: acc.out_tok,
        total_reasoning_tokens: acc.rsn_tok,
        avg_cost_usd_per_game: avg_cost,
        total_cost_usd: total_cost,
        chess960_games: acc.c960_games,
        chess960_score_pct: pct_or_null(acc.c960_pts, acc.c960_games),
        control_518_games: acc.c518_games,
        control_518_score_pct: pct_or_null(acc.c518_pts, acc.c518_games),
        random_games: acc.rnd_games,
        random_score_pct: pct_or_null(acc.rnd_pts, acc.rnd_games),
        engine_games: acc.eng_games,
        engine_score_pct: pct_or_null(acc.eng_pts, acc.eng_games),
        llm_games: acc.llm_games,
        llm_score_pct: pct_or_null(acc.llm_pts, acc.llm_games),
        elo: elo.elo,
        elo_ci_low: elo.ci_low,
        elo_ci_high: elo.ci_high,
    }
}

test "elo of even score vs 1000 opponent is near 1000" {
    let est = estimate_elo([
        EloBlock {
            opponent_name: "Anchor",
            opponent_elo: 1000.0,
            wins: 5,
            draws: 0,
            losses: 5,
        },
    ]);
    assert.approx_equal(est.elo ?? 0.0, 1000.0, 0.5)
}

test "elo ignores empty blocks without NaN corruption" {
    let est = estimate_elo([
        EloBlock {
            opponent_name: "Random",
            opponent_elo: 250.0,
            wins: 0,
            draws: 0,
            losses: 0,
        },
        EloBlock {
            opponent_name: "Stockfish-L0-100ms",
            opponent_elo: 1320.0,
            wins: 1,
            draws: 0,
            losses: 1,
        },
    ]);
    assert.approx_equal(est.elo ?? 0.0, 1320.0, 0.5);
    assert.equal(est.games, 2)
}

test "elo rises with wins and leaves shutouts null" {
    let high = estimate_elo([
        EloBlock {
            opponent_name: "Anchor",
            opponent_elo: 1000.0,
            wins: 9,
            draws: 0,
            losses: 1,
        },
    ]);
    assert.is_true((high.elo ?? 0.0) > 1350.0);
    let shutout = estimate_elo([
        EloBlock {
            opponent_name: "Anchor",
            opponent_elo: 1000.0,
            wins: 10,
            draws: 0,
            losses: 0,
        },
    ]);
    assert.is_true(shutout.elo == null)
}

test "anchor_elo resolves Stockfish, Fairy-Stockfish, and Random, returning null for LLMs" {
    assert.equal(anchor_elo("Random"), RANDOM_ELO);
    assert.equal(anchor_elo("FSF-Elo600-100ms"), 600.0);
    assert.equal(anchor_elo("Stockfish-L0-100ms"), 1320.0);
    assert.equal(anchor_elo("Stockfish-Elo1600-100ms"), 1600.0);
    assert.equal(anchor_elo("muse/muse-spark-1.3(low)"), null)
}

test "stratified suite covers all 41 positions and all bishop/KRN buckets evenly" {
    let s = suite_positions();
    assert.equal(s.length(), 41);
    assert.is_true(s.includes(518));
    let c960 = s.slice(0, 40);
    let lb_counts: map<int, int> = {};
    let db_counts: map<int, int> = {};
    for (let id in c960) {
        let lb = id % 4;
        let db = id / 4 % 4;
        lb_counts.set(lb, (lb_counts.get(lb) ?? 0) + 1);
        db_counts.set(db, (db_counts.get(db) ?? 0) + 1);
    }
    assert.equal(lb_counts.get(0) ?? 0, 10);
    assert.equal(lb_counts.get(1) ?? 0, 10);
    assert.equal(lb_counts.get(2) ?? 0, 10);
    assert.equal(lb_counts.get(3) ?? 0, 10);
    assert.equal(db_counts.get(0) ?? 0, 10);
    assert.equal(db_counts.get(1) ?? 0, 10);
    assert.equal(db_counts.get(2) ?? 0, 10);
    assert.equal(db_counts.get(3) ?? 0, 10)
}

function _mock_log(
    pos: int,
    white_name: string,
    white_kind: root.game.PlayerKind,
    black_name: string,
    black_kind: root.game.PlayerKind,
    winner: root.game.Winner,
    reason: root.game.TerminationReason,
    forfeited_by: root.game.Side?,
) -> root.game.GameLog {
    root.game.GameLog {
        schema_version: 2,
        timestamp_utc: "2026-12-03T00:00:00Z",
        position_id: pos,
        start_fen: "",
        final_fen: "",
        white_name: white_name,
        black_name: black_name,
        white_kind: white_kind,
        black_kind: black_kind,
        winner: winner,
        reason: reason,
        forfeited_by: forfeited_by,
        plies: [],
        plies_played: 20,
        white_dialog_turns: 12,
        black_dialog_turns: 10,
        white_mistakes: 1,
        black_mistakes: 0,
        white_castling_attempts: 1,
        white_castling_successes: 1,
        black_castling_attempts: 0,
        black_castling_successes: 0,
        white_input_tokens: 1000,
        white_output_tokens: 200,
        white_reasoning_tokens: 100,
        black_input_tokens: 0,
        black_output_tokens: 0,
        black_reasoning_tokens: 0,
        duration_ms: 500,
        pgn: "",
        python_chess_version: "1.11.2",
        stockfish_name: "Stockfish 19",
    }
}

test "anchored Bradley-Terry jointly rates LLM-vs-Anchor and LLM-vs-LLM games" {
    let logs = [
        // model-a splits 1-1 against a 1000 anchor -> anchored near 1000.
        _mock_log(
            0,
            "model-a",
            "llm",
            "FSF-Elo1000-100ms",
            "engine",
            "white",
            "checkmate",
            null,
        ),
        _mock_log(
            0,
            "FSF-Elo1000-100ms",
            "engine",
            "model-a",
            "llm",
            "white",
            "checkmate",
            null,
        ),
        // model-b NEVER played an anchor directly, only went 3-1 vs model-a -> rated ~1190 via model-a!
        _mock_log(
            24,
            "model-b",
            "llm",
            "model-a",
            "llm",
            "white",
            "checkmate",
            null,
        ),
        _mock_log(
            24,
            "model-a",
            "llm",
            "model-b",
            "llm",
            "black",
            "checkmate",
            null,
        ),
        _mock_log(
            48,
            "model-b",
            "llm",
            "model-a",
            "llm",
            "white",
            "checkmate",
            null,
        ),
        _mock_log(
            48,
            "model-a",
            "llm",
            "model-b",
            "llm",
            "white",
            "checkmate",
            null,
        ),
    ];
    let fixed: map<string, float> = { "FSF-Elo1000-100ms": 1000.0 };
    let solved = fit_bradley_terry(logs, fixed);
    let ea = solved.get("model-a")?.elo ?? 0.0;
    let eb = solved.get("model-b")?.elo ?? 0.0;
    assert.approx_equal(ea, 1000.0, 2.0);
    assert.is_true(eb > ea + 150.0 && eb < ea + 230.0)
}

test "summarize splits 960 vs 518, ignores opponent forfeits, and handles self-play" {
    let logs = [
        _mock_log(
            518,
            "model-a",
            "llm",
            "Stockfish-L0-100ms",
            "engine",
            "white",
            "engine_error",
            "black",
        ),
        _mock_log(
            0,
            "Random",
            "random",
            "model-a",
            "llm",
            "white",
            "checkmate",
            null,
        ),
    ];
    let s = summarize("model-a", "llm", logs);
    assert.equal(s.games, 2);
    assert.equal(s.wins, 1);
    assert.equal(s.losses, 1);
    assert.approx_equal(s.completion_rate, 100.0, 0.01);
    assert.approx_equal(s.control_518_score_pct ?? -1.0, 100.0, 0.01);
    assert.approx_equal(s.chess960_score_pct ?? -1.0, 0.0, 0.01);
    assert.is_true(s.elo != null);

    let self_logs = [
        _mock_log(
            0,
            "Random",
            "random",
            "Random",
            "random",
            "white",
            "checkmate",
            null,
        ),
    ];
    let rs = summarize("Random", "random", self_logs);
    assert.equal(rs.games, 2);
    assert.equal(rs.wins, 1);
    assert.equal(rs.losses, 1)
}

test "distinct thinking levels receive distinct Elo ratings and parsed badges" {
    let (let b1, let t1) = split_model_thinking("mistral/mistral-large-4(low)", "llm");
    let (let b2, let t2) = split_model_thinking("mistral/mistral-large-4(max)", "llm");
    let (let b3, let t3) = split_model_thinking("kr/amazon-ergo-thinking", "llm");
    assert.equal(b1, "mistral/mistral-large-4");
    assert.equal(t1, "low");
    assert.equal(b2, "mistral/mistral-large-4");
    assert.equal(t2, "max");
    assert.equal(b3, "kr/amazon-ergo");
    assert.equal(t3, "thinking");

    let logs = [
        _mock_log(
            0,
            "mistral/mistral-large-4(low)",
            "llm",
            "FSF-Elo900-100ms",
            "engine",
            "white",
            "checkmate",
            null,
        ),
        _mock_log(
            0,
            "FSF-Elo900-100ms",
            "engine",
            "mistral/mistral-large-4(low)",
            "llm",
            "white",
            "checkmate",
            null,
        ),
        _mock_log(
            0,
            "mistral/mistral-large-4(max)",
            "llm",
            "mistral/mistral-large-4(low)",
            "llm",
            "white",
            "checkmate",
            null,
        ),
        _mock_log(
            518,
            "mistral/mistral-large-4(low)",
            "llm",
            "mistral/mistral-large-4(max)",
            "llm",
            "black",
            "checkmate",
            null,
        ),
        _mock_log(
            97,
            "mistral/mistral-large-4(max)",
            "llm",
            "FSF-Elo900-100ms",
            "engine",
            "white",
            "checkmate",
            null,
        ),
        _mock_log(
            97,
            "FSF-Elo900-100ms",
            "engine",
            "mistral/mistral-large-4(max)",
            "llm",
            "white",
            "checkmate",
            null,
        ),
    ];
    let fixed: map<string, float> = { "FSF-Elo900-100ms": 760.0 };
    let solved = fit_bradley_terry(logs, fixed);
    let r_low = solved.get("mistral/mistral-large-4(low)")?.elo ?? 0.0;
    let r_max = solved.get("mistral/mistral-large-4(max)")?.elo ?? 0.0;
    assert.is_true(r_max > r_low + 80.0)
}

test "normalized_input_tokens strips injected prompt overhead without altering clean logs" {
    let clean = root.game.GameLog {
        schema_version: 2,
        timestamp_utc: "2026-01-01T00:00:00Z",
        position_id: 0,
        start_fen: "",
        final_fen: "",
        white_name: "muse/muse-ember-1.0(low)",
        black_name: "Random",
        white_kind: "llm",
        black_kind: "random",
        winner: "white",
        reason: "checkmate",
        forfeited_by: null,
        plies: [],
        plies_played: 10,
        white_dialog_turns: 10,
        black_dialog_turns: 5,
        white_mistakes: 0,
        black_mistakes: 0,
        white_castling_attempts: 0,
        white_castling_successes: 0,
        black_castling_attempts: 0,
        black_castling_successes: 0,
        white_input_tokens: 6500,
        white_output_tokens: 2000,
        white_reasoning_tokens: 0,
        black_input_tokens: 0,
        black_output_tokens: 0,
        black_reasoning_tokens: 0,
        duration_ms: 1000,
        pgn: "",
        python_chess_version: "1.11.2",
        stockfish_name: "test",
    };
    assert.equal(normalized_input_tokens(clean, "white"), 6500);

    let bloated = root.game.GameLog {
        schema_version: 2,
        timestamp_utc: "2026-01-01T00:00:00Z",
        position_id: 0,
        start_fen: "",
        final_fen: "",
        white_name: "mistral/mistral-medium-3.5",
        black_name: "Random",
        white_kind: "llm",
        black_kind: "random",
        winner: "white",
        reason: "checkmate",
        forfeited_by: null,
        plies: [
            root.game.PlyRecord {
                ply: 0,
                side: "white",
                uci: "e2e4",
                san: "e4",
                fen_after: "",
                is_castling: false,
                dialog_turns: 2,
                mistakes: 0,
                get_board_count: 1,
                get_legal_count: 0,
                castling_mistakes: [],
                input_tokens: 4950,
                output_tokens: 40,
                reasoning_tokens: 0,
                latency_ms: 500,
                dialog: [
                    root.game.DialogStep {
                        turn: 1,
                        action: "get_current_board",
                        uci: null,
                        accepted: true,
                        castling_diagnostic: null,
                        input_tokens: 2420,
                        output_tokens: 15,
                        reasoning_tokens: 0,
                        latency_ms: 200,
                    },
                    root.game.DialogStep {
                        turn: 2,
                        action: "make_move",
                        uci: "e2e4",
                        accepted: true,
                        castling_diagnostic: null,
                        input_tokens: 2530,
                        output_tokens: 25,
                        reasoning_tokens: 0,
                        latency_ms: 300,
                    },
                ],
            },
        ],
        plies_played: 10,
        white_dialog_turns: 10,
        black_dialog_turns: 5,
        white_mistakes: 0,
        black_mistakes: 0,
        white_castling_attempts: 0,
        white_castling_successes: 0,
        black_castling_attempts: 0,
        black_castling_successes: 0,
        white_input_tokens: 26500,
        white_output_tokens: 1000,
        white_reasoning_tokens: 0,
        black_input_tokens: 0,
        black_output_tokens: 0,
        black_reasoning_tokens: 0,
        duration_ms: 1000,
        pgn: "",
        python_chess_version: "1.11.2",
        stockfish_name: "test",
    };
    // min turn input is 2420 -> overhead = 2000/turn -> 26500 - 10 * 2000 = 6500
    assert.equal(normalized_input_tokens(bloated, "white"), 6500);
    let cost = estimate_cost_usd("mistral/mistral-medium-3.5", 6500, 1000) ?? -1.0;
    assert.approx_equal(cost, 0.0046, 0.0001)
}
