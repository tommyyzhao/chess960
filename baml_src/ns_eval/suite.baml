// Resumable, bounded-concurrency Chess960 suite & multi-model arena runner.
// Plays paired starting positions as both colors against Random (durability),
// calibrated Fairy-Stockfish / Stockfish-960 rungs (Elo anchors), and other
// LLMs head-to-head, saving each game atomically to results/games/.

const RESULTS_DIR = "results";
const GAMES_DIR = "results/games";
const GAMES_V3_DIR = "results/games_v3";
const FACTORIAL_DIR = "results/factorial";

// Produce a safe, flat, collision-resistant filename component for arbitrary
// model slugs (which may contain "/", ":", "(", ")", spaces, or "..").
function sanitize_name(name: string) -> string throws never {
    let encoded = name
        .replace("/", "__")
        .replace(":", "--")
        .replace("..", "_")
        .replace(" ", "_");
    let re = baml.regex.new(`[^A-Za-z0-9._-]+`) catch (e) {
        baml.regex.Error => return encoded,
    };
    re.split(encoded).join("_")
}

function game_file_name(position_id: int, white_name: string, black_name: string) -> string
    throws never
{
    `game_${position_id}_${sanitize_name(white_name)}_vs_${sanitize_name(black_name)}.json`
}

function game_file_path(
    position_id: int,
    white_name: string,
    black_name: string,
    games_dir: string = GAMES_DIR,
) -> string throws never {
    `${games_dir}/${game_file_name(position_id, white_name, black_name)}`
}

function try_load_cached(
    path: string,
    expected_schema: int = root.game.GAME_LOG_SCHEMA_VERSION,
) -> root.game.GameLog? throws never {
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
    let decoded = baml.json.decode<root.game.GameLog>(text) catch (e) {
        baml.json.ParseError => null,
        baml.json.DecodeError => null,
    };
    if let g: root.game.GameLog = decoded {
        if (g.schema_version == expected_schema) {
            return g;
        }
    }
    null
}

class TurnTrace {
    turn: int,
    thinking: string,
    thinking_kind: root.game.ThinkingKind,
    reasoning_tokens: int,
}

class PlyTrace {
    ply: int,
    side: root.game.Side,
    model: string,
    turns: TurnTrace[],
}

class GameTraceSidecar {
    file: string,
    position_id: int,
    white_name: string,
    black_name: string,
    plies: PlyTrace[],
}

function build_sanitized_trace(file_name: string, g: root.game.GameLog) -> GameTraceSidecar?
    throws never
{
    let ply_traces: PlyTrace[] = [];
    for (let p in g.plies) {
        let t_list: TurnTrace[] = [];
        for (let d in p.dialog) {
            if let th: string = d.thinking {
                if (th.trim().length() > 0) {
                    t_list.push(TurnTrace {
                        turn: d.turn,
                        thinking: th,
                        thinking_kind: d.thinking_kind ?? "summary",
                        reasoning_tokens: d.reasoning_tokens,
                    });
                }
            }
        }
        if (t_list.length() > 0) {
            ply_traces.push(PlyTrace {
                ply: p.ply,
                side: p.side,
                model: if (p.side == "white") {
                    g.white_name
                } else {
                    g.black_name
                },
                turns: t_list,
            });
        }
    }
    if (ply_traces.length() == 0) {
        return null;
    }
    GameTraceSidecar {
        file: file_name,
        position_id: g.position_id,
        white_name: g.white_name,
        black_name: g.black_name,
        plies: ply_traces,
    }
}

function strip_thinking_from_log(g: root.game.GameLog) -> root.game.GameLog throws never {
    let clean_plies = g.plies.map((p) -> {
        let clean_dialog = p.dialog.map((d) -> {
            root.game.DialogStep {
                ...d,
                thinking: null,
            }
        });
        root.game.PlyRecord {
            ...p,
            dialog: clean_dialog,
        }
    });
    root.game.GameLog {
        ...g,
        plies: clean_plies,
    }
}

// Play one game and save its JSON log atomically under games_dir, reusing
// an existing matching-schema game log unless `force = true`.
// Full thinking traces are archived to CHESS960_ARCHIVE_DIR (when set), sanitized
// display traces are written to leaderboard/traces/ for lazy Replay Viewer loading,
// and bulk public logs under results/games_v3/ keep thinking text stripped.
function play_and_save(
    position_id: int,
    white: root.game.Player,
    black: root.game.Player,
    force: bool = false,
    games_dir: string = GAMES_DIR,
    schema_version: int = root.game.GAME_LOG_SCHEMA_VERSION,
) -> root.game.GameLog throws root.game.GameError {
    let fname = game_file_name(position_id, white.name(), black.name());
    let path = `${games_dir}/${fname}`;
    let ckpt_path = `${games_dir}/.checkpoints/${fname}`;
    if (!force) {
        if let cached: root.game.GameLog = try_load_cached(path, expected_schema = schema_version) {
            log.info(`resume hit: ${path}`);
            return cached;
        }
    } else {
        let has_old_ckpt = baml.fs.exists(ckpt_path) catch (e) {
            baml.errors.Io => false,
        };
        if (has_old_ckpt) {
            baml.fs.remove(ckpt_path) catch (e) {
                baml.errors.Io => {},
            };
        }
    }
    let game_log = root.game.play_game(
        position_id,
        white,
        black,
        schema_version = schema_version,
        checkpoint_path = ckpt_path,
    );
    if let arch: string = root.agents.archive_dir() {
        let arch_dir = `${arch}/games_v3`;
        baml.fs.mkdir(arch_dir, baml.fs.MkdirOptions { recursive: true });
        baml.fs.write_atomic(
            `${arch_dir}/${fname}`,
            baml.json.stringify(game_log).to_utf8(),
        );
    }
    if let sidecar: GameTraceSidecar = build_sanitized_trace(fname, game_log) {
        let traces_dir = "leaderboard/traces";
        baml.fs.mkdir(traces_dir, baml.fs.MkdirOptions { recursive: true });
        baml.fs.write_atomic(
            `${traces_dir}/${fname}`,
            baml.json.stringify(sidecar).to_utf8(),
        );
    }
    let public_log = strip_thinking_from_log(game_log);
    baml.fs.mkdir(games_dir, baml.fs.MkdirOptions { recursive: true });
    baml.fs.write_atomic(path, baml.json.stringify(public_log).to_utf8());
    let has_ckpt = baml.fs.exists(ckpt_path) catch (e) {
        baml.errors.Io => false,
    };
    if (has_ckpt) {
        baml.fs.remove(ckpt_path) catch (e) {
            baml.errors.Io => {},
        };
    }
    public_log
}

class _MatchTask {
    position_id: int,
    white: root.game.Player,
    black: root.game.Player,
}

class _TaskOk {
    game_log: root.game.GameLog,
}

class _TaskErr {
    detail: string,
}

type _TaskOutcome = _TaskOk | _TaskErr;

function run_one_task(
    t: _MatchTask,
    force: bool,
    games_dir: string = GAMES_DIR,
    schema_version: int = root.game.GAME_LOG_SCHEMA_VERSION,
) -> _TaskOutcome throws never {
    let res = play_and_save(
        t.position_id,
        t.white,
        t.black,
        force = force,
        games_dir = games_dir,
        schema_version = schema_version,
    ) catch_all (e) {
        _ => {
            return _TaskErr {
                detail: `pos=${t.position_id} ${t.white.name()} vs ${t.black.name()}: ${e}`,
            };
        },
    };
    _TaskOk { game_log: res }
}

function execute_tasks(
    tasks: _MatchTask[],
    concurrency: int,
    force: bool,
    games_dir: string = GAMES_DIR,
    schema_version: int = root.game.GAME_LOG_SCHEMA_VERSION,
) -> root.game.GameLog[] throws baml.errors.InvalidArgument {
    if (concurrency < 1) {
        throw baml.errors.InvalidArgument {
            message: `concurrency must be >= 1, got ${concurrency}`,
        };
    }
    let sem = baml.sync.Semaphore.new(concurrency);
    let outcomes: _TaskOutcome[] = await baml.future.all(tasks.map((t) -> {
        spawn with sem {
            run_one_task(
                t,
                force,
                games_dir = games_dir,
                schema_version = schema_version,
            )
        }
    }));
    let logs: root.game.GameLog[] = [];
    let failed = 0;
    for (let outcome in outcomes) {
        match (outcome) {
            _TaskOk { game_log: let g } => {
                logs.push(g);
            },
            _TaskErr { detail: let msg } => {
                failed += 1;
                log.error(`match failed (not saved): ${msg}`);
            },
        }
    }
    if (failed > 0) {
        log.warn(
            `${failed} of ${tasks.length()} matches failed; re-run to resume remaining games`,
        );
    }
    logs
}

// Paired evaluation for one model vs Random + one Fairy-Stockfish or Stockfish rung.
function run_llm_suite(
    model: string,
    positions_csv: string = "",
    engine: root.game.EngineKind = "fairy-stockfish",
    engine_level: int = 0,
    engine_movetime_ms: int = 100,
    uci_elo: int? = 900,
    concurrency: int = 4,
    force: bool = false,
) -> ModelSummary throws baml.errors.InvalidArgument | baml.errors.ParseError {
    let positions = parse_positions_csv(positions_csv);
    let llm_client = root.agents.gateway_client(model);
    let llm: root.game.Player = root.game.LlmPlayer.v2(model, llm_client);
    let eng: root.game.Player = root.game.EnginePlayer.new(
        engine_level,
        movetime_ms = engine_movetime_ms,
        uci_elo = uci_elo,
        engine = engine,
    );

    let tasks: _MatchTask[] = [];
    for (let pos in positions) {
        tasks.push(_MatchTask {
            position_id: pos,
            white: llm,
            black: root.game.RandomPlayer { seed: pos },
        });
        tasks.push(_MatchTask {
            position_id: pos,
            white: root.game.RandomPlayer { seed: pos + 5000 },
            black: llm,
        });
        tasks.push(_MatchTask {
            position_id: pos,
            white: llm,
            black: eng,
        });
        tasks.push(_MatchTask {
            position_id: pos,
            white: eng,
            black: llm,
        });
    }

    let logs = execute_tasks(tasks, concurrency, force);
    summarize(model, "llm", logs)
}

// Paired LLM-vs-LLM head-to-head match (both colors on each position).
function run_head_to_head(
    model_a: string,
    model_b: string,
    positions_csv: string = "518,0,959",
    concurrency: int = 4,
    force: bool = false,
) -> string throws baml.errors.InvalidArgument | baml.errors.ParseError {
    let positions = parse_positions_csv(positions_csv);
    let pa: root.game.Player = root.game.LlmPlayer.v2(model_a, root.agents.gateway_client(model_a));
    let pb: root.game.Player = root.game.LlmPlayer.v2(model_b, root.agents.gateway_client(model_b));
    let tasks: _MatchTask[] = [];
    for (let pos in positions) {
        tasks.push(_MatchTask {
            position_id: pos,
            white: pa,
            black: pb,
        });
        tasks.push(_MatchTask {
            position_id: pos,
            white: pb,
            black: pa,
        });
    }
    let logs = execute_tasks(tasks, concurrency, force);
    `completed ${logs.length()}/${tasks.length()} head-to-head games between ${model_a} and ${model_b}`
}

// Multi-model Chess960 Arena sweep:
// Defaults to sparse anchoring (FSF-900 only, no Random) + full round-robin
// LLM-vs-LLM head-to-head so most tokens go to LLM-vs-LLM games.
// For larger rosters, prefer `run_swiss` (peer-matched LLM-vs-LLM + sparse anchor top-up).
function run_arena(
    models_csv: string,
    positions_csv: string = "518,0,97,194",
    anchor_elos_csv: string = "900",
    concurrency: int = 4,
    include_random: bool = false,
    include_h2h: bool = true,
    force: bool = false,
) -> string throws baml.errors.InvalidArgument | baml.errors.ParseError {
    let positions = parse_positions_csv(positions_csv);
    let model_names = models_csv
        .split(",")
        .map((s) -> { s.trim() })
        .filter((s) -> { s.length() > 0 });
    if (model_names.length() == 0) {
        throw baml.errors.InvalidArgument {
            message: "models_csv must list at least one model slug",
        };
    }

    let anchor_elos: int[] = [];
    if (anchor_elos_csv.trim().length() > 0) {
        for (let raw in anchor_elos_csv.split(",")) {
            let tok = raw.trim();
            if (tok.length() > 0) {
                anchor_elos.push(baml.Int.parse(tok));
            }
        }
    }

    let llm_players: root.game.Player[] = model_names.map((m) -> {
        root.game.LlmPlayer.v2(m, root.agents.gateway_client(m))
    });

    let tasks: _MatchTask[] = [];
    // 1. Interleave across models (position -> anchor -> model) so concurrent
    // slots spread load across providers instead of hammering one model slug.
    for (let pos in positions) {
        if (include_random) {
            for (let llm in llm_players) {
                tasks.push(_MatchTask {
                    position_id: pos,
                    white: llm,
                    black: root.game.RandomPlayer { seed: pos },
                });
                tasks.push(_MatchTask {
                    position_id: pos,
                    white: root.game.RandomPlayer { seed: pos + 5000 },
                    black: llm,
                });
            }
        }
        for (let target_elo in anchor_elos) {
            let eng: root.game.Player = root.game.EnginePlayer.fairy(target_elo, movetime_ms = 100);
            for (let llm in llm_players) {
                tasks.push(_MatchTask {
                    position_id: pos,
                    white: llm,
                    black: eng,
                });
                tasks.push(_MatchTask {
                    position_id: pos,
                    white: eng,
                    black: llm,
                });
            }
        }
    }

    // 2. Round-robin LLM-vs-LLM head-to-head (paired colors).
    if (include_h2h && llm_players.length() >= 2) {
        let i = 0;
        while (i < llm_players.length()) {
            let j = i + 1;
            while (j < llm_players.length()) {
                let pa = llm_players.at(i);
                let pb = llm_players.at(j);
                if let a: root.game.Player = pa {
                    if let b: root.game.Player = pb {
                        for (let pos in positions) {
                            tasks.push(_MatchTask {
                                position_id: pos,
                                white: a,
                                black: b,
                            });
                            tasks.push(_MatchTask {
                                position_id: pos,
                                white: b,
                                black: a,
                            });
                        }
                    }
                }
                j += 1;
            }
            i += 1;
        }
    }

    let logs = execute_tasks(tasks, concurrency, force);
    `arena finished: ${logs.length()}/${tasks.length()} games completed across ${model_names.length()} models and ${positions.length()} positions`
}

// --- Swiss LLM-vs-LLM-First Scheduler with Sparse Bot Anchoring ---

function _pair_key(a: string, b: string) -> string throws never {
    if (a < b) {
        `${a}::${b}`
    } else {
        `${b}::${a}`
    }
}

// Greedy Swiss pairing over Elo-sorted models: pairs adjacent peers that have
// not met in `played_pairs` yet, falling back to the nearest unpaired peer.
function swiss_pair_round(
    ranked_models: string[],
    played_pairs: map<string, bool>,
) -> (string, string)[] throws never {
    let used: map<string, bool> = {};
    let pairs: (string, string)[] = [];
    let i = 0;
    while (i < ranked_models.length()) {
        let a = ranked_models.at(i) ?? "";
        if (used.get(a) ?? false) {
            i += 1;
            continue;
        }
        // First pass: closest unpaired opponent not yet played.
        let picked: string? = null;
        let j = i + 1;
        while (j < ranked_models.length()) {
            let cand = ranked_models.at(j) ?? "";
            if (!(used.get(cand) ?? false) && !(played_pairs.get(_pair_key(a, cand)) ?? false)) {
                picked = cand;
                break;
            }
            j += 1;
        }
        // Fallback: closest unpaired opponent even if rematch.
        if (picked == null) {
            let k = i + 1;
            while (k < ranked_models.length()) {
                let cand = ranked_models.at(k) ?? "";
                if (!(used.get(cand) ?? false)) {
                    picked = cand;
                    break;
                }
                k += 1;
            }
        }
        if let b: string = picked {
            used.set(a, true);
            used.set(b, true);
            played_pairs.set(_pair_key(a, b), true);
            pairs.push((a, b));
        }
        i += 1;
    }
    pairs
}

// Pick the calibrated Fairy-Stockfish UCI_Elo rung closest to `target_elo`.
function nearest_fsf_uci_elo(
    target_elo: float,
    calibrated: map<string, float>,
    nodes: int? = null,
) -> int throws never {
    let rungs: int[] = if (nodes != null) {
        [600, 700, 800, 850, 900, 1050, 1200, 1500]
    } else {
        [600, 800, 900, 1200, 1500]
    };
    let budget = if let n: int = nodes { `${n}n` } else { "100ms" };
    let best_uci = 800;
    let best_dist = 999999.0;
    for (let uci in rungs) {
        let name = `FSF-Elo${uci}-${budget}`;
        let rating = anchor_elo(name, calibrated = calibrated) ?? (uci * 1.0);
        let dist = (rating - target_elo).abs();
        if (dist < best_dist) {
            best_dist = dist;
            best_uci = uci;
        }
    }
    best_uci
}

function load_existing_arena_logs(
    games_dir: string = GAMES_DIR,
    expected_schema: int = root.game.GAME_LOG_SCHEMA_VERSION,
) -> root.game.GameLog[] throws never {
    let exists = baml.fs.exists(games_dir) catch (e) {
        baml.errors.Io => false,
    };
    if (!exists) {
        return [];
    }
    let entries = baml.fs.read_dir(games_dir) catch (e) {
        baml.errors.Io => return [],
    };
    let logs: root.game.GameLog[] = [];
    for (let entry in entries) {
        if (!entry.name.ends_with(".json")) {
            continue;
        }
        if let g: root.game.GameLog = try_load_cached(
            `${games_dir}/${entry.name}`,
            expected_schema = expected_schema,
        ) {
            logs.push(g);
        }
    }
    logs
}

// LLM-vs-LLM-first Swiss tournament with sparse calibrated bot anchoring.
// Set `protocol = "v3"` (default on `run_swiss_v3`) to run the zero-tool
// bordered-Unicode-board harness into results/games_v3/ (schema_version = 3)
// without mixing into the published v2 dataset in results/games/.
function run_swiss(
    models_csv: string,
    rounds: int = 3,
    positions_csv: string = "",
    min_anchor_games: int = 2,
    concurrency: int = 4,
    force: bool = false,
    protocol: string = "v2",
    anchor_nodes: int? = null,
) -> string throws baml.errors.InvalidArgument | baml.errors.ParseError {
    if (rounds < 1) {
        throw baml.errors.InvalidArgument {
            message: `rounds must be >= 1, got ${rounds}`,
        };
    }
    let use_v3 = protocol == "v3";
    let target_dir = if (use_v3) { GAMES_V3_DIR } else { GAMES_DIR };
    let target_schema = if (use_v3) {
        root.game.PROTOCOL_V3_SCHEMA_VERSION
    } else {
        root.game.GAME_LOG_SCHEMA_VERSION
    };
    let positions = parse_positions_csv(positions_csv);
    let model_names = models_csv
        .split(",")
        .map((s) -> { s.trim() })
        .filter((s) -> { s.length() > 0 });
    if (model_names.length() < 2) {
        throw baml.errors.InvalidArgument {
            message: "run_swiss requires at least 2 models in models_csv",
        };
    }

    let existing =
        load_existing_arena_logs(games_dir = target_dir, expected_schema = target_schema);
    let calibrated = load_calibrated_anchors();
    let current_elos = fit_all_llm_elos(existing);

    // Count existing anchor games per model so already-anchored models spend 0 tokens on bots.
    let anchor_counts: map<string, int> = {};
    for (let g in existing) {
        if (g.white_kind == "llm" && g.black_kind != "llm") {
            anchor_counts.set(g.white_name, (anchor_counts.get(g.white_name) ?? 0) + 1);
        }
        if (g.black_kind == "llm" && g.white_kind != "llm") {
            anchor_counts.set(g.black_name, (anchor_counts.get(g.black_name) ?? 0) + 1);
        }
    }

    let players_by_name: map<string, root.game.Player> = {};
    for (let m in model_names) {
        let p: root.game.Player = if (use_v3) {
            root.game.LlmPlayer.v3(m, root.agents.gateway_client(m))
        } else {
            root.game.LlmPlayer.v2(m, root.agents.gateway_client(m))
        };
        players_by_name.set(m, p);
    }

    let tasks: _MatchTask[] = [];
    // Use Chess960 positions only (exclude #518 control) and always schedule
    // paired W+B anchor games rotated across positions (never all on pos[0]).
    let c960_positions = positions.filter((p) -> { p != 518 });
    let anchor_pool = if (c960_positions.length() > 0) {
        c960_positions
    } else {
        positions
    };
    let anchor_mt = if (anchor_nodes != null) { 0 } else { 100 };

    // 1. Sparse paired W+B bot anchor top-up (only for models below `min_anchor_games`).
    let m_idx = 0;
    for (let m in model_names) {
        let have = anchor_counts.get(m) ?? 0;
        let pair_idx = 0;
        while (have < min_anchor_games) {
            let est_elo = current_elos.get(m)?.elo ?? 500.0;
            let uci_elo = nearest_fsf_uci_elo(est_elo, calibrated, nodes = anchor_nodes);
            let eng: root.game.Player = root.game.EnginePlayer.fairy(
                uci_elo,
                movetime_ms = anchor_mt,
                nodes = anchor_nodes,
            );
            let pos = anchor_pool.at((m_idx + pair_idx) % anchor_pool.length()) ?? 0;
            if let llm: root.game.Player = players_by_name.get(m) {
                tasks.push(_MatchTask {
                    position_id: pos,
                    white: llm,
                    black: eng,
                });
                tasks.push(_MatchTask {
                    position_id: pos,
                    white: eng,
                    black: llm,
                });
            }
            have += 2;
            pair_idx += 1;
        }
        m_idx += 1;
    }
    let anchor_tasks = tasks.length();

    // 2. Swiss LLM-vs-LLM rounds ordered by current Anchored Bradley-Terry Elo.
    let ranked = model_names.map((m) -> { m });
    ranked.sort_by_key((m) -> {
        let r = current_elos.get(m)?.elo ?? 300.0;
        0.0 - r
    });
    let played_pairs: map<string, bool> = {};
    let r = 0;
    while (r < rounds) {
        let pos = positions.at(r % positions.length()) ?? 0;
        let round_pairs = swiss_pair_round(ranked, played_pairs);
        for (let pair in round_pairs) {
            let (let a_name, let b_name) = pair;
            if let pa: root.game.Player = players_by_name.get(a_name) {
                if let pb: root.game.Player = players_by_name.get(b_name) {
                    tasks.push(_MatchTask {
                        position_id: pos,
                        white: pa,
                        black: pb,
                    });
                    tasks.push(_MatchTask {
                        position_id: pos,
                        white: pb,
                        black: pa,
                    });
                }
            }
        }
        r += 1;
    }

    let llm_tasks = tasks.length() - anchor_tasks;
    let logs = execute_tasks(
        tasks,
        concurrency,
        force,
        games_dir = target_dir,
        schema_version = target_schema,
    );
    `swiss (${protocol}) finished: ${logs.length()}/${tasks.length()} games completed (${llm_tasks} LLM-vs-LLM, ${anchor_tasks} sparse anchor top-up across ${rounds} rounds) in ${target_dir}/`
}

// Convenience entrypoint for Protocol v3 (zero-tool bordered Unicode board + legal moves).
// Uses fixed-node deterministic anchors (`anchor_nodes = 10000`) by default.
function run_swiss_v3(
    models_csv: string,
    rounds: int = 3,
    positions_csv: string = "0,194,291,388",
    min_anchor_games: int = 2,
    concurrency: int = 4,
    force: bool = false,
    anchor_nodes: int? = DEFAULT_ANCHOR_NODES,
) -> string throws baml.errors.InvalidArgument | baml.errors.ParseError {
    run_swiss(
        models_csv,
        rounds = rounds,
        positions_csv = positions_csv,
        min_anchor_games = min_anchor_games,
        concurrency = concurrency,
        force = force,
        protocol = "v3",
        anchor_nodes = anchor_nodes,
    )
}

// Targeted fixed-node anchor bracketing & #518 Standard Chess control runner
// for Protocol v3 (writes resumable schema_version=3 logs into results/games_v3/).
// Pass `positions_csv = "518"` for paired standard-chess control blocks, or
// Chess960 starts (e.g. "388,600") to bracket top/mid models tightly.
function run_anchor_bracket_v3(
    models_csv: string,
    anchor_elos_csv: string = "900,1200",
    positions_csv: string = "388,600",
    anchor_nodes: int? = DEFAULT_ANCHOR_NODES,
    use_stockfish: bool = false,
    use_maia: bool = false,
    use_patricia: bool = false,
    use_martuni: bool = false,
    concurrency: int = 5,
    force: bool = false,
) -> string throws baml.errors.InvalidArgument | baml.errors.ParseError {
    let positions = parse_positions_csv(positions_csv);
    let model_names = models_csv
        .split(",")
        .map((s) -> { s.trim() })
        .filter((s) -> { s.length() > 0 });
    let anchor_elos: int[] = [];
    for (let raw in anchor_elos_csv.split(",")) {
        let tok = raw.trim();
        if (tok.length() > 0) {
            anchor_elos.push(baml.Int.parse(tok));
        }
    }
    if (model_names.length() == 0 || anchor_elos.length() == 0) {
        throw baml.errors.InvalidArgument {
            message: "run_anchor_bracket_v3 requires non-empty models_csv and anchor_elos_csv",
        };
    }
    let mt = if (anchor_nodes != null) { 0 } else { 100 };
    let tasks: _MatchTask[] = [];
    for (let pos in positions) {
        for (let uci_elo in anchor_elos) {
            let eng: root.game.Player = if (use_patricia) {
                root.game.EnginePlayer.patricia(uci_elo, movetime_ms = 50)
            } else if (use_martuni) {
                root.game.EnginePlayer.martuni(movetime_ms = uci_elo)
            } else if (use_maia) {
                root.game.EnginePlayer.maia(uci_elo, nodes = 1)
            } else if (use_stockfish) {
                root.game.EnginePlayer.stockfish_elo(
                    uci_elo,
                    movetime_ms = mt,
                    nodes = anchor_nodes,
                )
            } else {
                root.game.EnginePlayer.fairy(uci_elo, movetime_ms = mt, nodes = anchor_nodes)
            };
            for (let m in model_names) {
                let llm: root.game.Player =
                    root.game.LlmPlayer.v3(m, root.agents.gateway_client(m));
                tasks.push(_MatchTask {
                    position_id: pos,
                    white: llm,
                    black: eng,
                });
                tasks.push(_MatchTask {
                    position_id: pos,
                    white: eng,
                    black: llm,
                });
            }
        }
    }
    let logs = execute_tasks(
        tasks,
        concurrency,
        force,
        games_dir = GAMES_V3_DIR,
        schema_version = root.game.PROTOCOL_V3_SCHEMA_VERSION,
    );
    `anchor bracket (v3) finished: ${logs.length()}/${tasks.length()} games completed in ${GAMES_V3_DIR}/`
}

// Pre-registered within-model factorial runner: evaluates the EXACT same models,
// Chess960 positions, colors, and fixed-node anchors across protocols
// (`v2_3tool`, `v3_direct`, `v3_direct_cot`), writing each protocol to its own
// resumable subdirectory under `results/factorial/<protocol>/`.
function run_factorial(
    models_csv: string,
    protocols_csv: string = "v2_3tool,v3_direct,v3_direct_cot",
    positions_csv: string = "0,240,600,840",
    anchor_elos_csv: string = "850",
    anchor_nodes: int? = DEFAULT_ANCHOR_NODES,
    concurrency: int = 4,
    force: bool = false,
) -> string throws baml.errors.InvalidArgument | baml.errors.ParseError {
    let positions = parse_positions_csv(positions_csv);
    let model_names = models_csv
        .split(",")
        .map((s) -> { s.trim() })
        .filter((s) -> { s.length() > 0 });
    let proto_names = protocols_csv
        .split(",")
        .map((s) -> { s.trim() })
        .filter((s) -> { s.length() > 0 });
    let anchor_elos: int[] = [];
    for (let raw in anchor_elos_csv.split(",")) {
        let tok = raw.trim();
        if (tok.length() > 0) {
            anchor_elos.push(baml.Int.parse(tok));
        }
    }
    if (model_names.length() == 0 || proto_names.length() == 0 || anchor_elos.length() == 0) {
        throw baml.errors.InvalidArgument {
            message: "run_factorial requires non-empty models_csv, protocols_csv, and anchor_elos_csv",
        };
    }

    let anchor_mt = if (anchor_nodes != null) { 0 } else { 100 };
    let total_done = 0;
    let total_planned = 0;

    for (let p_raw in proto_names) {
        let proto: root.game.LlmProtocol = if (p_raw == "v2_3tool") {
            "v2_3tool"
        } else if (p_raw == "v3_direct") {
            "v3_direct"
        } else if (p_raw == "v3_direct_cot") {
            "v3_direct_cot"
        } else {
            throw baml.errors.InvalidArgument {
                message: `unknown factorial protocol: ${p_raw}`,
            };
        };
        let schema = if (proto == "v2_3tool") {
            root.game.GAME_LOG_SCHEMA_VERSION
        } else {
            root.game.PROTOCOL_V3_SCHEMA_VERSION
        };
        let out_dir = `${FACTORIAL_DIR}/${p_raw}`;

        let tasks: _MatchTask[] = [];
        for (let pos in positions) {
            for (let uci_elo in anchor_elos) {
                let eng: root.game.Player = root.game.EnginePlayer.fairy(
                    uci_elo,
                    movetime_ms = anchor_mt,
                    nodes = anchor_nodes,
                );
                for (let m in model_names) {
                    let llm: root.game.Player =
                        root.game.LlmPlayer.with_protocol(m, root.agents.gateway_client(m), proto);
                    tasks.push(_MatchTask {
                        position_id: pos,
                        white: llm,
                        black: eng,
                    });
                    tasks.push(_MatchTask {
                        position_id: pos,
                        white: eng,
                        black: llm,
                    });
                }
            }
        }
        total_planned += tasks.length();
        let logs = execute_tasks(
            tasks,
            concurrency,
            force,
            games_dir = out_dir,
            schema_version = schema,
        );
        total_done += logs.length();
    }

    `factorial finished: ${total_done}/${total_planned} games across ${model_names.length()} models x ${proto_names.length()} protocols in ${FACTORIAL_DIR}/`
}

// Summarize all Protocol v3 games in results/games_v3/ using the calibrated Chess960 anchor ladder.
function summarize_v3() -> ModelSummary[] throws never {
    let logs = load_existing_arena_logs(
        games_dir = GAMES_V3_DIR,
        expected_schema = root.game.PROTOCOL_V3_SCHEMA_VERSION,
    );
    let elos = fit_all_llm_elos(logs);
    let elos_nf = fit_all_llm_elos(logs, exclude_forfeits = true);
    let seen: map<string, bool> = {};
    let names: string[] = [];
    for (let g in logs) {
        if (g.white_kind == "llm" && !(seen.get(g.white_name) ?? false)) {
            seen.set(g.white_name, true);
            names.push(g.white_name);
        }
        if (g.black_kind == "llm" && !(seen.get(g.black_name) ?? false)) {
            seen.set(g.black_name, true);
            names.push(g.black_name);
        }
    }
    names.sort_by_key((n) -> {
        let e = elos.get(n)?.elo ?? -9999.0;
        0.0 - e
    });
    names.map((n) -> {
        summarize(
            n,
            "llm",
            logs,
            elo_override = elos.get(n),
            elo_no_forfeits_override = elos_nf.get(n)?.elo,
        )
    })
}

test "swiss_pair_round avoids rematches across consecutive rounds" {
    let models = ["m1", "m2", "m3", "m4"];
    let played: map<string, bool> = {};
    let r1 = swiss_pair_round(models, played);
    let r2 = swiss_pair_round(models, played);
    assert.equal(r1.length(), 2);
    assert.equal(r2.length(), 2);
    // Round 1 pairs (m1,m2) and (m3,m4); Round 2 avoids rematches -> (m1,m3) and (m2,m4).
    assert.equal(r1.at(0)?.0 ?? "", "m1");
    assert.equal(r1.at(0)?.1 ?? "", "m2");
    assert.equal(r2.at(0)?.0 ?? "", "m1");
    assert.equal(r2.at(0)?.1 ?? "", "m3")
}

test "sanitize_name handles slashes, colons, parens, and avoids simple collisions" {
    assert.equal(
        sanitize_name("muse/muse-spark-1.3(low)"),
        "muse__muse-spark-1.3_low_",
    );
    assert.equal(sanitize_name("ollama/qwen3:32b"), "ollama__qwen3--32b");
    assert.is_true(sanitize_name("a/b") != sanitize_name("a_b"))
}
