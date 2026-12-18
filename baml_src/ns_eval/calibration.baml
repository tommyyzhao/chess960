// Chess960 Anchor Ladder Calibration (zero API cost, pure local engine games).
// Plays Fairy-Stockfish (UCI_Elo 600..1500) + Random + Stockfish 19 (UCI_Elo
// 1320, 1600) in overlapping ladder matchups across Chess960 positions, then
// solves empirical Chess960 Elos via Anchored Bradley-Terry pinned to Stockfish
// 19's CCRL-calibrated UCI_Elo=1320 reference anchor.
//
// Run via:
//   baml run eval.run_calibration -- --positions_csv "518,0,97,194,291,388,485,582,679,776,873,959"

const CALIBRATION_GAMES_DIR = "results/calibration/games";
const REFERENCE_ANCHOR_NAME = "Stockfish-Elo1320-100ms";
const REFERENCE_ANCHOR_ELO = 1320.0;
const DEFAULT_ANCHOR_NODES = 10000;

function calibration_reference_name(nodes: int? = null) -> string throws never {
    if let n: int = nodes {
        `Stockfish-Elo1320-${n}n`
    } else {
        REFERENCE_ANCHOR_NAME
    }
}

function calibration_games_dir(nodes: int? = null) -> string throws never {
    if let n: int = nodes {
        `${CALIBRATION_DIR}/games_${n}n`
    } else {
        CALIBRATION_GAMES_DIR
    }
}

function calibration_anchors_path(nodes: int? = null) -> string throws never {
    if let n: int = nodes {
        `${CALIBRATION_DIR}/anchors_${n}n.json`
    } else {
        CALIBRATION_ANCHORS_PATH
    }
}

function calibration_players(nodes: int? = null) -> root.game.Player[] {
    let mt = if (nodes != null) { 0 } else { 100 };
    if (nodes != null) {
        return [
            root.game.RandomPlayer { seed: 101 },
            root.game.EnginePlayer.fairy(600, movetime_ms = mt, nodes = nodes),
            root.game.EnginePlayer.fairy(700, movetime_ms = mt, nodes = nodes),
            root.game.EnginePlayer.fairy(800, movetime_ms = mt, nodes = nodes),
            root.game.EnginePlayer.fairy(850, movetime_ms = mt, nodes = nodes),
            root.game.EnginePlayer.fairy(900, movetime_ms = mt, nodes = nodes),
            root.game.EnginePlayer.fairy(1050, movetime_ms = mt, nodes = nodes),
            root.game.EnginePlayer.fairy(1200, movetime_ms = mt, nodes = nodes),
            root.game.EnginePlayer.fairy(1500, movetime_ms = mt, nodes = nodes),
            root.game.EnginePlayer.stockfish_elo(1320, movetime_ms = mt, nodes = nodes),
            root.game.EnginePlayer.stockfish_elo(1600, movetime_ms = mt, nodes = nodes),
            root.game.EnginePlayer.maia(1100, nodes = 1),
            root.game.EnginePlayer.maia(1500, nodes = 1),
            root.game.EnginePlayer.maia(1900, nodes = 1),
            root.game.EnginePlayer.patricia(1, movetime_ms = 50),
            root.game.EnginePlayer.patricia(6, movetime_ms = 50),
            root.game.EnginePlayer.martuni(movetime_ms = 50),
            root.game.EnginePlayer.patricia(11, movetime_ms = 50),
            // Rungs above SF-1600 so top LLMs are bracketed, not extrapolated.
            root.game.EnginePlayer.stockfish_elo(1900, movetime_ms = mt, nodes = nodes),
            root.game.EnginePlayer.stockfish_elo(2200, movetime_ms = mt, nodes = nodes),
        ];
    }
    [
        root.game.RandomPlayer { seed: 101 },
        root.game.EnginePlayer.fairy(600, movetime_ms = mt, nodes = nodes),
        root.game.EnginePlayer.fairy(700, movetime_ms = mt, nodes = nodes),
        root.game.EnginePlayer.fairy(800, movetime_ms = mt, nodes = nodes),
        root.game.EnginePlayer.fairy(900, movetime_ms = mt, nodes = nodes),
        root.game.EnginePlayer.fairy(1200, movetime_ms = mt, nodes = nodes),
        root.game.EnginePlayer.fairy(1500, movetime_ms = mt, nodes = nodes),
        root.game.EnginePlayer.stockfish_elo(1320, movetime_ms = mt, nodes = nodes),
        root.game.EnginePlayer.stockfish_elo(1600, movetime_ms = mt, nodes = nodes),
    ]
}

function calibration_game_path(
    pos: int,
    white_name: string,
    black_name: string,
    games_dir: string = CALIBRATION_GAMES_DIR,
) -> string throws never {
    `${games_dir}/${game_file_name(pos, white_name, black_name)}`
}

function play_or_load_calibration(
    pos: int,
    white: root.game.Player,
    black: root.game.Player,
    force: bool = false,
    games_dir: string = CALIBRATION_GAMES_DIR,
) -> root.game.GameLog throws root.game.GameError {
    let path = calibration_game_path(pos, white.name(), black.name(), games_dir = games_dir);
    if (!force) {
        if let cached: root.game.GameLog = try_load_cached(path) {
            return cached;
        }
    }
    let game_log = root.game.play_game(pos, white, black);
    baml.fs.mkdir(games_dir, baml.fs.MkdirOptions { recursive: true });
    baml.fs.write_atomic(path, baml.json.stringify(game_log).to_utf8());
    game_log
}

function run_cal_task(
    t: _MatchTask,
    force: bool,
    games_dir: string = CALIBRATION_GAMES_DIR,
) -> _TaskOutcome throws never {
    let res = play_or_load_calibration(
        t.position_id,
        t.white,
        t.black,
        force = force,
        games_dir = games_dir,
    ) catch_all (e) {
        _ => {
            return _TaskErr {
                detail: `cal pos=${t.position_id} ${t.white.name()} vs ${t.black.name()}: ${e}`,
            };
        },
    };
    _TaskOk { game_log: res }
}

// Run overlapping ladder calibration games and write results/calibration/anchors[_<N>n].json.
// Pass `nodes` (e.g. DEFAULT_ANCHOR_NODES = 10000) for hardware-independent fixed-node anchors.
function run_calibration(
    positions_csv: string = "0,97,194,291,388,485,582,679,776,873,959",
    concurrency: int = 6,
    force: bool = false,
    nodes: int? = null,
) -> CalibrationReport
    throws baml.errors.InvalidArgument
        | baml.errors.ParseError
        | baml.errors.Io
        | baml.json.SerializationError
{
    let positions = parse_positions_csv(positions_csv);
    let ladder = calibration_players(nodes = nodes);
    let ref_name = calibration_reference_name(nodes = nodes);
    let games_dir = calibration_games_dir(nodes = nodes);
    let anchors_path = calibration_anchors_path(nodes = nodes);
    // Overlapping pairs (distance 1 and 2 along the ladder) guarantee dense,
    // non-shutout links across all anchor rungs.
    let pair_indices: (int, int)[] = if (nodes != null) {
        [
            (0, 1), // Random vs FSF-600
            (1, 2), // FSF-600 vs FSF-700
            (2, 3), // FSF-700 vs FSF-800
            (3, 4), // FSF-800 vs FSF-850
            (4, 5), // FSF-850 vs FSF-900
            (3, 5), // FSF-800 vs FSF-900
            (5, 6), // FSF-900 vs FSF-1050
            (6, 7), // FSF-1050 vs FSF-1200
            (5, 7), // FSF-900 vs FSF-1200
            (7, 8), // FSF-1200 vs FSF-1500
            (7, 9), // FSF-1200 vs SF-1320 (ref pin)
            (8, 9), // FSF-1500 vs SF-1320
            (8, 10), // FSF-1500 vs SF-1600
            (9, 10), // SF-1320 vs SF-1600
            (5, 11), // FSF-900 vs Maia-1100
            (7, 11), // FSF-1200 vs Maia-1100
            (7, 12), // FSF-1200 vs Maia-1500
            (8, 12), // FSF-1500 vs Maia-1500
            (8, 13), // FSF-1500 vs Maia-1900
            (9, 13), // SF-1320 vs Maia-1900
            (11, 12), // Maia-1100 vs Maia-1500
            (12, 13), // Maia-1500 vs Maia-1900
            (5, 14), // FSF-900 vs Patricia-L1
            (7, 14), // FSF-1200 vs Patricia-L1
            (7, 15), // FSF-1200 vs Patricia-L6
            (8, 15), // FSF-1500 vs Patricia-L6
            (14, 15), // Patricia-L1 vs Patricia-L6
            (8, 16), // FSF-1500 vs Martuni-50ms
            (9, 16), // SF-1320 vs Martuni-50ms
            (10, 16), // SF-1600 vs Martuni-50ms
            (9, 17), // SF-1320 vs Patricia-L11
            (10, 17), // SF-1600 vs Patricia-L11
            (16, 17), // Martuni-50ms vs Patricia-L11
            (10, 18), // SF-1600 vs SF-1900
            (16, 18), // Martuni-50ms vs SF-1900
            (17, 18), // Patricia-L11 vs SF-1900
            (10, 19), // SF-1600 vs SF-2200
            (16, 19), // Martuni-50ms vs SF-2200
            (18, 19), // SF-1900 vs SF-2200
        ]
    } else {
        [
            (0, 1), // Random vs FSF-600
            (1, 2), // FSF-600 vs FSF-700
            (2, 3), // FSF-700 vs FSF-800
            (3, 4), // FSF-800 vs FSF-900
            (1, 4), // FSF-600 vs FSF-900 (cached)
            (4, 5), // FSF-900 vs FSF-1200 (cached)
            (5, 7), // FSF-1200 vs SF-1320 (cached, ref pin)
            (5, 6), // FSF-1200 vs FSF-1500 (cached)
            (6, 7), // FSF-1500 vs SF-1320 (cached)
            (6, 8), // FSF-1500 vs SF-1600 (cached)
            (7, 8), // SF-1320 vs SF-1600 (cached)
        ]
    };

    let tasks: _MatchTask[] = [];
    for (let pos in positions) {
        for (let pair in pair_indices) {
            let (let i, let j) = pair;
            let pa = ladder.at(i) ?? root.game.RandomPlayer { seed: pos };
            let pb = ladder.at(j) ?? root.game.RandomPlayer { seed: pos + 1 };
            // Swap Random seed per position so calibration games are diverse.
            let a: root.game.Player = if (pa.kind() == "random") {
                root.game.RandomPlayer { seed: pos + 100 }
            } else {
                pa
            };
            let b: root.game.Player = if (pb.kind() == "random") {
                root.game.RandomPlayer { seed: pos + 200 }
            } else {
                pb
            };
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

    let sem = baml.sync.Semaphore.new(concurrency);
    let outcomes: _TaskOutcome[] = await baml.future.all(tasks.map((t) -> {
        spawn with sem {
            run_cal_task(t, force, games_dir = games_dir)
        }
    }));

    let logs: root.game.GameLog[] = [];
    for (let o in outcomes) {
        match (o) {
            _TaskOk { game_log: let g } => {
                logs.push(g);
            },
            _TaskErr { detail: let msg } => {
                log.error(msg);
            },
        }
    }

    let fixed: map<string, float> = {};
    fixed.set(ref_name, REFERENCE_ANCHOR_ELO);
    let solved = fit_bradley_terry(logs, fixed);

    let anchors: CalibratedAnchor[] = [];
    for (let p in ladder) {
        let name = p.name();
        if (name == ref_name) {
            let g_cnt = perspectives_for(name, logs).length();
            anchors.push(CalibratedAnchor {
                name: name,
                elo: REFERENCE_ANCHOR_ELO,
                ci_low: null,
                ci_high: null,
                games: g_cnt,
                is_reference: true,
            });
        } else if let est: EloEstimate = solved.get(name) {
            if let r: float = est.elo {
                anchors.push(CalibratedAnchor {
                    name: name,
                    elo: r,
                    ci_low: est.ci_low,
                    ci_high: est.ci_high,
                    games: est.games,
                    is_reference: false,
                });
            }
        } else if let fallback: float = default_anchor_elo(name) {
            // If a rung (e.g. Random vs FSF-600) was a 0-N shutout, preserve its
            // documented lower-bound default clearly with null CIs.
            anchors.push(CalibratedAnchor {
                name: name,
                elo: fallback,
                ci_low: null,
                ci_high: null,
                games: perspectives_for(name, logs).length(),
                is_reference: false,
            });
        }
    }
    anchors.sort_by_key((a) -> { a.elo });

    let report = CalibrationReport {
        generated_at_utc: baml.time.Instant.now().to_string(),
        reference_anchor: ref_name,
        reference_elo: REFERENCE_ANCHOR_ELO,
        total_games: logs.length(),
        positions: positions,
        anchors: anchors,
    };
    baml.fs.mkdir(CALIBRATION_DIR, baml.fs.MkdirOptions { recursive: true });
    baml.fs.write_atomic(
        anchors_path,
        baml.json.stringify(report, indent = 2).to_utf8(),
    );
    report
}
