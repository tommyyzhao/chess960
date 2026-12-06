// Dataset & Leaderboard export:
// Reads canonical v2 games from results/games/*.json and emits:
//   - results/games.jsonl      (deterministic NDJSON for DuckDB / pandas / HF Datasets)
//   - results/manifest.json    (dataset provenance & index)
//   - results/positions.json   (the 41-position stratified Chess960 suite)
//   - leaderboard/data.json    (dashboard payload)
//   - leaderboard/data.js      (window.LEADERBOARD_DATA for offline/file:// use)

const LEADERBOARD_DIR = "leaderboard";

class SuitePositionInfo {
    position_id: int,
    back_rank: string,
    start_fen: string,
    is_control: bool,
    games_played: int,
}

class GameEntry {
    file: string,
    game: root.game.GameLog,
}

class FlatPlyRow {
    game_file: string,
    position_id: int,
    ply: int,
    side: root.game.Side,
    player_name: string,
    player_kind: root.game.PlayerKind,
    opponent_name: string,
    uci: string,
    san: string,
    is_castling: bool,
    dialog_turns: int,
    mistakes: int,
    get_board_count: int,
    get_legal_count: int,
    castling_mistakes: root.game.CastlingDiagnostic[],
    input_tokens: int,
    output_tokens: int,
    reasoning_tokens: int,
    latency_ms: int,
}

class DatasetManifest {
    dataset: string,
    schema_version: int,
    generated_at_utc: string,
    total_games: int,
    suite_size: int,
    positions_covered: int,
    models: string[],
    anchors: string[],
    files: string[],
}

class LeaderboardPayload {
    generated_at_utc: string,
    schema_version: int,
    total_games: int,
    suite_size: int,
    positions_covered: int,
    suite_positions: SuitePositionInfo[],
    models: root.eval.ModelSummary[],
    anchors: root.eval.ModelSummary[],
    games: GameEntry[],
}

function load_game_entries() -> GameEntry[] throws baml.errors.Io {
    let dir = root.eval.GAMES_DIR;
    if (!baml.fs.exists(dir)) {
        return [];
    }
    let names = baml.fs
        .read_dir(dir)
        .filter((e) -> { e.name.ends_with(".json") })
        .map((e) -> { e.name });
    names.sort_by_key((n) -> { n });

    let entries: GameEntry[] = [];
    for (let name in names) {
        let path = `${dir}/${name}`;
        let text = baml.fs.read(path) catch (e) {
            baml.errors.ParseError => {
                log.warn(`skipping non-UTF8 log ${path}`);
                continue;
            },
        };
        let decoded = baml.json.decode<root.game.GameLog>(text) catch (e) {
            baml.json.ParseError => {
                log.warn(`skipping malformed JSON log ${path}`);
                null
            },
            baml.json.DecodeError => {
                log.warn(`skipping legacy/incompatible log ${path}`);
                null
            },
        };
        if let g: root.game.GameLog = decoded {
            entries.push(GameEntry {
                file: name,
                game: g,
            });
        }
    }
    entries
}

function group_by_player(
    logs: root.game.GameLog[],
) -> (
    map<string, root.game.PlayerKind>,
    map<string, root.game.GameLog[]>,
) {
    let kinds: map<string, root.game.PlayerKind> = {};
    let grouped: map<string, root.game.GameLog[]> = {};
    for (let g in logs) {
        kinds.set(g.white_name, g.white_kind);
        kinds.set(g.black_name, g.black_kind);
        let w_list = grouped.get(g.white_name) ?? [];
        w_list.push(g);
        grouped.set(g.white_name, w_list);
        if (g.black_name != g.white_name) {
            let b_list = grouped.get(g.black_name) ?? [];
            b_list.push(g);
            grouped.set(g.black_name, b_list);
        }
    }
    (kinds, grouped)
}

function build_suite_info(logs: root.game.GameLog[]) -> SuitePositionInfo[]
    throws root.game.BridgeError
        | baml.errors.Io
        | baml.errors.InvalidArgument
        | baml.json.ParseError
        | baml.json.DecodeError
        | baml.json.SerializationError
{
    let counts: map<int, int> = {};
    for (let g in logs) {
        counts.set(g.position_id, (counts.get(g.position_id) ?? 0) + 1);
    }
    let bridge = root.game.ChessBridge.open();
    defer { bridge.close() }
    root.eval.suite_positions().map((id) -> {
        let s = bridge.start_position(id);
        SuitePositionInfo {
            position_id: id,
            back_rank: s.back_rank,
            start_fen: s.fen,
            is_control: id == 518,
            games_played: counts.get(id) ?? 0,
        }
    })
}

function rebuild_payload(
    entries: GameEntry[],
    suite_info: SuitePositionInfo[] = [],
) -> LeaderboardPayload {
    let logs = entries.map((e) -> { e.game });
    let (let kinds, let grouped) = group_by_player(logs);
    let llm_elos = root.eval.fit_all_llm_elos(logs);
    let llm_elos_nf = root.eval.fit_all_llm_elos(logs, exclude_forfeits = true);
    let models: root.eval.ModelSummary[] = [];
    let anchors: root.eval.ModelSummary[] = [];

    let names = grouped.keys();
    names.sort_by_key((n) -> { n });
    for (let name in names) {
        let kind = kinds.get(name) ?? "llm";
        let player_logs = grouped.get(name) ?? [];
        let ov = if (kind == "llm") {
            llm_elos.get(name)
        } else {
            null
        };
        let ov_nf = if (kind == "llm") {
            llm_elos_nf.get(name)?.elo
        } else {
            null
        };
        let summary = root.eval.summarize(
            name,
            kind,
            player_logs,
            elo_override = ov,
            elo_no_forfeits_override = ov_nf,
        );
        if (kind == "llm") {
            models.push(summary);
        } else {
            anchors.push(summary);
        }
    }

    let covered_ids: int[] = [];
    for (let g in logs) {
        if (!covered_ids.includes(g.position_id)) {
            covered_ids.push(g.position_id);
        }
    }

    LeaderboardPayload {
        generated_at_utc: baml.time.Instant.now().to_string(),
        schema_version: root.game.GAME_LOG_SCHEMA_VERSION,
        total_games: logs.length(),
        suite_size: root.eval.suite_positions().length(),
        positions_covered: covered_ids.length(),
        suite_positions: suite_info,
        models: models,
        anchors: anchors,
        games: entries,
    }
}

function build_live_payload() -> LeaderboardPayload
    throws root.game.BridgeError
        | baml.errors.Io
        | baml.errors.InvalidArgument
        | baml.json.ParseError
        | baml.json.DecodeError
        | baml.json.SerializationError
{
    let entries = load_game_entries();
    let logs = entries.map((e) -> { e.game });
    let suite_info = build_suite_info(logs);
    rebuild_payload(entries, suite_info = suite_info)
}

function export_leaderboard() -> string
    throws root.game.BridgeError
        | baml.errors.Io
        | baml.errors.InvalidArgument
        | baml.json.ParseError
        | baml.json.DecodeError
        | baml.json.SerializationError
{
    let payload = build_live_payload();
    let json_text = baml.json.stringify(payload);

    // 1. Static dashboard data (works on localhost, GitHub Pages, and file://).
    baml.fs.mkdir(LEADERBOARD_DIR, baml.fs.MkdirOptions { recursive: true });
    baml.fs.write_atomic(`${LEADERBOARD_DIR}/data.json`, json_text.to_utf8());
    baml.fs.write_atomic(
        `${LEADERBOARD_DIR}/data.js`,
        `window.LEADERBOARD_DATA = ${json_text};\n`.to_utf8(),
    );

    // 2. Derived scientific dataset artifacts in results/.
    baml.fs.mkdir(root.eval.RESULTS_DIR, baml.fs.MkdirOptions {
        recursive: true,
    });
    let ndjson_lines = payload.games.map((e) -> { baml.json.stringify(e.game) });
    let ndjson_text = if (ndjson_lines.length() > 0) {
        `${ndjson_lines.join("\n")}\n`
    } else {
        ""
    };
    baml.fs.write_atomic(
        `${root.eval.RESULTS_DIR}/games.jsonl`,
        ndjson_text.to_utf8(),
    );

    let ply_lines: string[] = [];
    for (let entry in payload.games) {
        let g = entry.game;
        for (let p in g.plies) {
            let is_w = p.side == "white";
            ply_lines.push(baml.json.stringify(FlatPlyRow {
                game_file: entry.file,
                position_id: g.position_id,
                ply: p.ply,
                side: p.side,
                player_name: if (is_w) { g.white_name } else { g.black_name },
                player_kind: if (is_w) { g.white_kind } else { g.black_kind },
                opponent_name: if (is_w) { g.black_name } else { g.white_name },
                uci: p.uci,
                san: p.san,
                is_castling: p.is_castling,
                dialog_turns: p.dialog_turns,
                mistakes: p.mistakes,
                get_board_count: p.get_board_count,
                get_legal_count: p.get_legal_count,
                castling_mistakes: p.castling_mistakes,
                input_tokens: p.input_tokens,
                output_tokens: p.output_tokens,
                reasoning_tokens: p.reasoning_tokens,
                latency_ms: p.latency_ms,
            }));
        }
    }
    let plies_ndjson = if (ply_lines.length() > 0) {
        `${ply_lines.join("\n")}\n`
    } else {
        ""
    };
    baml.fs.write_atomic(
        `${root.eval.RESULTS_DIR}/plies.jsonl`,
        plies_ndjson.to_utf8(),
    );

    let manifest = DatasetManifest {
        dataset: "chess960-llm-leaderboard",
        schema_version: payload.schema_version,
        generated_at_utc: payload.generated_at_utc,
        total_games: payload.total_games,
        suite_size: payload.suite_size,
        positions_covered: payload.positions_covered,
        models: payload.models.map((m) -> { m.name }),
        anchors: payload.anchors.map((a) -> { a.name }),
        files: payload.games.map((e) -> { `games/${e.file}` }),
    };
    baml.fs.write_atomic(
        `${root.eval.RESULTS_DIR}/manifest.json`,
        baml.json.stringify(manifest, indent = 2).to_utf8(),
    );
    baml.fs.write_atomic(
        `${root.eval.RESULTS_DIR}/positions.json`,
        baml.json
            .stringify(payload.suite_positions, indent = 2)
            .to_utf8(),
    );

    `exported ${payload.models.length()} LLM model(s), ${payload.anchors.length()} anchor(s), ${payload.total_games} game(s), and ${ply_lines.length()} plies to leaderboard/ and results/`
}

// Scientific dataset integrity audit: replays every canonical game in
// results/games/*.json through ChessBridge to prove 100% Chess960 move legality
// and matching final_fen across the entire published dataset.
function verify_dataset() -> string
    throws root.game.BridgeError
        | baml.errors.Io
        | baml.errors.InvalidArgument
        | baml.json.ParseError
        | baml.json.DecodeError
        | baml.json.SerializationError
{
    let entries = load_game_entries();
    let bridge = root.game.ChessBridge.open();
    defer { bridge.close() }
    let total_plies = 0;
    let issues: string[] = [];
    for (let entry in entries) {
        let g = entry.game;
        let moves = g.plies.map((p) -> { p.uci });
        total_plies += moves.length();
        let st = bridge.position_status(g.start_fen, moves = moves) catch (e) {
            root.game.BridgeError => {
                issues.push(`${entry.file}: replay failed (${e})`);
                continue;
            },
        };
        if (st.fen != g.final_fen) {
            issues.push(`${entry.file}: final_fen mismatch`);
        }
        if (g.pgn.length() == 0) {
            issues.push(`${entry.file}: empty PGN`);
        }
    }
    if (issues.length() > 0) {
        throw baml.errors.InvalidArgument {
            message: `dataset audit failed (${issues.length()} issue(s)): ${issues.join("; ")}`,
        };
    }
    `dataset verified: ${entries.length()} games, ${total_plies} legal Chess960 plies replayed, 0 issues`
}

test "rebuild_payload separates LLM models from anchor bots cleanly" {
    let entries = [
        GameEntry {
            file: "game_518_a.json",
            game: root.eval._mock_log(
                518,
                "muse/test(low)",
                "llm",
                "Random",
                "random",
                "white",
                "checkmate",
                null,
            ),
        },
        GameEntry {
            file: "game_0_b.json",
            game: root.eval._mock_log(
                0,
                "Stockfish-L0-100ms",
                "engine",
                "muse/test(low)",
                "llm",
                "white",
                "checkmate",
                null,
            ),
        },
        GameEntry {
            file: "game_97_c.json",
            game: root.eval._mock_log(
                97,
                "muse/test(low)",
                "llm",
                "Random",
                "random",
                "white",
                "checkmate",
                null,
            ),
        },
    ];
    let p = rebuild_payload(entries);
    assert.equal(p.total_games, 3);
    assert.equal(p.positions_covered, 3);
    assert.equal(p.models.length(), 1);
    assert.equal(p.anchors.length(), 2);
    assert.equal(p.models.at(0)?.name ?? "", "muse/test(low)");
    assert.is_true(p.models.at(0)?.elo != null)
}
