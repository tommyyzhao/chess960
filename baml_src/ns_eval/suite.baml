// Resumable, bounded-concurrency Chess960 suite & multi-model arena runner.
// Plays paired starting positions as both colors against Random (durability),
// calibrated Fairy-Stockfish / Stockfish-960 rungs (Elo anchors), and other
// LLMs head-to-head, saving each game atomically to results/games/.

const RESULTS_DIR = "results";
const GAMES_DIR = "results/games";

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

function game_file_path(position_id: int, white_name: string, black_name: string) -> string
    throws never
{
    `${GAMES_DIR}/${game_file_name(position_id, white_name, black_name)}`
}

function try_load_cached(path: string) -> root.game.GameLog? throws never {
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
        if (g.schema_version == root.game.GAME_LOG_SCHEMA_VERSION) {
            return g;
        }
    }
    null
}

// Play one game and save its JSON log atomically under results/games/, reusing
// an existing v2 game log unless `force = true`.
function play_and_save(
    position_id: int,
    white: root.game.Player,
    black: root.game.Player,
    force: bool = false,
) -> root.game.GameLog throws root.game.GameError {
    let path = game_file_path(position_id, white.name(), black.name());
    if (!force) {
        if let cached: root.game.GameLog = try_load_cached(path) {
            log.info(`resume hit: ${path}`);
            return cached;
        }
    }
    let game_log = root.game.play_game(position_id, white, black);
    baml.fs.mkdir(GAMES_DIR, baml.fs.MkdirOptions { recursive: true });
    baml.fs.write_atomic(path, baml.json.stringify(game_log).to_utf8());
    game_log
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

function run_one_task(t: _MatchTask, force: bool) -> _TaskOutcome throws never {
    let res = play_and_save(t.position_id, t.white, t.black, force = force) catch_all (e) {
        _ => {
            return _TaskErr {
                detail: `pos=${t.position_id} ${t.white.name()} vs ${t.black.name()}: ${e}`,
            };
        },
    };
    _TaskOk { game_log: res }
}

function execute_tasks(tasks: _MatchTask[], concurrency: int, force: bool) -> root.game.GameLog[]
    throws baml.errors.InvalidArgument
{
    if (concurrency < 1) {
        throw baml.errors.InvalidArgument {
            message: `concurrency must be >= 1, got ${concurrency}`,
        };
    }
    let sem = baml.sync.Semaphore.new(concurrency);
    let outcomes: _TaskOutcome[] = await baml.future.all(tasks.map((t) -> {
        spawn with sem {
            run_one_task(t, force)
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
    let llm: root.game.Player = root.game.LlmPlayer {
        model_name: model,
        client: llm_client,
    };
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
    let pa: root.game.Player = root.game.LlmPlayer {
        model_name: model_a,
        client: root.agents.gateway_client(model_a),
    };
    let pb: root.game.Player = root.game.LlmPlayer {
        model_name: model_b,
        client: root.agents.gateway_client(model_b),
    };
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
        root.game.LlmPlayer {
            model_name: m,
            client: root.agents.gateway_client(m),
        }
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
function nearest_fsf_uci_elo(target_elo: float, calibrated: map<string, float>) -> int
    throws never
{
    let rungs: int[] = [600, 800, 900, 1200, 1500];
    let best_uci = 800;
    let best_dist = 999999.0;
    for (let uci in rungs) {
        let name = `FSF-Elo${uci}-100ms`;
        let rating = anchor_elo(name, calibrated = calibrated) ?? (uci * 1.0);
        let dist = (rating - target_elo).abs();
        if (dist < best_dist) {
            best_dist = dist;
            best_uci = uci;
        }
    }
    best_uci
}

function load_existing_arena_logs() -> root.game.GameLog[] throws never {
    let exists = baml.fs.exists(GAMES_DIR) catch (e) {
        baml.errors.Io => false,
    };
    if (!exists) {
        return [];
    }
    let entries = baml.fs.read_dir(GAMES_DIR) catch (e) {
        baml.errors.Io => return [],
    };
    let logs: root.game.GameLog[] = [];
    for (let entry in entries) {
        if (!entry.name.ends_with(".json")) {
            continue;
        }
        if let g: root.game.GameLog = try_load_cached(`${GAMES_DIR}/${entry.name}`) {
            logs.push(g);
        }
    }
    logs
}

// LLM-vs-LLM-first Swiss tournament with sparse calibrated bot anchoring.
// - Each model gets at most `min_anchor_games` (default 2 = 1 paired W+B match)
//   against the calibrated Fairy-Stockfish rung nearest its current Elo, and
//   0 additional bot games once already anchored.
// - All remaining games are paired White+Black Swiss peer matches between LLMs,
//   so ~80-100% of tokens directly rate two LLMs per game.
function run_swiss(
    models_csv: string,
    rounds: int = 3,
    positions_csv: string = "",
    min_anchor_games: int = 2,
    concurrency: int = 4,
    force: bool = false,
) -> string throws baml.errors.InvalidArgument | baml.errors.ParseError {
    if (rounds < 1) {
        throw baml.errors.InvalidArgument {
            message: `rounds must be >= 1, got ${rounds}`,
        };
    }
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

    let existing = load_existing_arena_logs();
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
        players_by_name.set(m, root.game.LlmPlayer {
            model_name: m,
            client: root.agents.gateway_client(m),
        });
    }

    let tasks: _MatchTask[] = [];
    let anchor_pos = positions.at(0) ?? 0;

    // 1. Sparse bot anchor top-up (only for models below `min_anchor_games`).
    for (let m in model_names) {
        let have = anchor_counts.get(m) ?? 0;
        if (have < min_anchor_games) {
            let est_elo = current_elos.get(m)?.elo ?? 305.0;
            let uci_elo = nearest_fsf_uci_elo(est_elo, calibrated);
            let eng: root.game.Player = root.game.EnginePlayer.fairy(uci_elo, movetime_ms = 100);
            if let llm: root.game.Player = players_by_name.get(m) {
                tasks.push(_MatchTask {
                    position_id: anchor_pos,
                    white: llm,
                    black: eng,
                });
                if (have + 1 < min_anchor_games) {
                    tasks.push(_MatchTask {
                        position_id: anchor_pos,
                        white: eng,
                        black: llm,
                    });
                }
            }
        }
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
    let logs = execute_tasks(tasks, concurrency, force);
    `swiss finished: ${logs.length()}/${tasks.length()} games completed (${llm_tasks} LLM-vs-LLM, ${anchor_tasks} sparse anchor top-up across ${rounds} rounds)`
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
