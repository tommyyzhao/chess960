class Trial {
    position: int,
    side: root.game.Side,
    engine_elo: int,
    nodes: int,
    stop_ply: int,
}

// Isolated research output. Neither censored openings nor development games enter the dashboard.
function play_trial(index: int, route: "cc/claude-haiku-5-5" | "cx/gpt-6-luna") -> string
    throws root.game.GameError
{
    let port = baml.json.decode<int>(root.agents.safe_env("TRIAL_GUARD_PORT") ?? "0");
    if (port < 1024 || port > 65535) {
        throw baml.errors.InvalidArgument {
            message: "invalid local trial guard port",
        };
    }
    let plan = baml.json.decode<Trial[]>(baml.fs.read("research/output/trial-plan.json"));
    if (index < 0 || index >= plan.length()) {
        throw baml.errors.InvalidArgument {
            message: "invalid trial index",
        };
    }
    let trial = plan.at(index)
        ?? throw baml.errors.InvalidArgument {
            message: "missing trial",
        };
    let dir = `research/work/trials/${root.eval.sanitize_name(route)}`;
    baml.fs.mkdir(dir, baml.fs.MkdirOptions { recursive: true });
    let key = `${dir}/${index}_${trial.position}_${trial.side}_${trial.engine_elo}_${trial.nodes}_${trial.stop_ply}`;
    let path = `${key}.json`;
    if (baml.fs.exists(path)) {
        return path;
    }
    let client_guard = openai.GenericClient.new(
        model = route,
        base_url = `http://127.0.0.1:${port}/v1`,
        api_key = env.TRIAL_TOKEN,
        max_tokens = 512,
        temperature = root.agents.effective_temperature(route),
        request_body = { "stream": false, "reasoning_effort": "none" },
        timeout = baml.time.Duration.from_seconds(100),
    );
    let model: root.game.Player = root.game.LlmPlayer.v3(route, client_guard);
    let engine: root.game.Player =
        root.game.EnginePlayer.fairy(trial.engine_elo, movetime_ms = 0, nodes = trial.nodes);
    let result = root.game.play_window(
        trial.position,
        if (trial.side == "white") {
            model
        } else {
            engine
        },
        if (trial.side == "black") {
            model
        } else {
            engine
        },
        trial.stop_ply,
        checkpoint_path = `${key}.partial`,
    );
    baml.fs.write_atomic(path, baml.json.stringify(result).to_utf8());
    path
}

test "early stop produces an opening with no outcome" {
    let result = root.game.play_window(
        194,
        root.game.RandomPlayer { seed: 1 },
        root.game.RandomPlayer { seed: 2 },
        4,
    );
    match (result) {
        let x: root.game.CensoredOpening => assert.equal(x.plies.length(), 4),
        let g: root.game.GameLog => assert.is_true(false),
    }
}
