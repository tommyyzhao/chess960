// Small, isolated arena. All model traffic goes through the metered loopback proxy.
type Endpoint = "cc/claude-opus-5-6" | "cc/claude-sonnet-5-6" | "cc/claude-opus-5-5" | "cc/claude-sonnet-5-5" | "cc/claude-haiku-5-5" | "cc/claude-fable-5-2";

type Participant = Endpoint | "sf1320" | "sf1600" | "sf1900" | "fsf1200" | "fsf900";

class Fixture {
    position: int,
    white: Participant,
    black: Participant,
}

function arena_player(id: Participant, port: int) -> root.game.Player throws never {
    match (id) {
        "sf1320" => root.game.EnginePlayer.stockfish_elo(1320, movetime_ms = 0, nodes = 10000),
        "sf1600" => root.game.EnginePlayer.stockfish_elo(1600, movetime_ms = 0, nodes = 10000),
        "sf1900" => root.game.EnginePlayer.stockfish_elo(1900, movetime_ms = 0, nodes = 10000),
        "fsf1200" => root.game.EnginePlayer.fairy(1200, movetime_ms = 0, nodes = 10000),
        "fsf900" => root.game.EnginePlayer.fairy(900, movetime_ms = 0, nodes = 10000),
        // Same settings for every model: low effort (lowest level all four routes
        // accept), provider-default temperature, and the leaderboard's 32,768-token
        // output ceiling so no model is cut off mid-reply.
        let route: Endpoint => {
            let guarded = openai.GenericClient.new(
                model = route,
                base_url = `http://127.0.0.1:${port}/v1`,
                api_key = env.TRIAL_TOKEN,
                max_tokens = root.agents.GATEWAY_MAX_TOKENS,
                request_body = { "stream": false, "reasoning_effort": "low" },
                timeout = baml.time.Duration.from_seconds(900),
            );
            root.game.LlmPlayer.v3(`${route}(low)`, guarded)
        },
    }
}

function play_fixture(index: int) -> string throws root.game.GameError {
    let port = baml.json.decode<int>(root.agents.safe_env("TRIAL_GUARD_PORT") ?? "0");
    if (port < 1024 || port > 65535 || index < 0) {
        throw baml.errors.InvalidArgument {
            message: "invalid local arena arguments",
        };
    }
    let key = `research/work/arena-v3/${index}`;
    let f = baml.json.decode<Fixture>(baml.fs.read(`${key}.fixture`));
    if (f.position == 518 || f.white == f.black || baml.fs.exists(`${key}.json`)) {
        throw baml.errors.InvalidArgument {
            message: "duplicate or invalid fixture",
        };
    }
    let result = root.game.play_game(
        f.position,
        arena_player(f.white, port),
        arena_player(f.black, port),
        schema_version = 3,
        checkpoint_path = `${key}.partial`,
    );
    result.max_tokens = root.agents.GATEWAY_MAX_TOKENS;
    result.temperature = null;
    let path = `${key}.json`;
    baml.fs.write_atomic(path, baml.json.stringify(result).to_utf8());
    path
}

function arena_ratings() -> string
    throws baml.errors.Io
        | baml.errors.ParseError
        | baml.json.ParseError
        | baml.json.DecodeError
        | baml.json.SerializationError
{
    let logs =
        baml.json.decode<root.game.GameLog[]>(baml.fs.read("research/work/matches/completed.json"));
    baml.json.stringify(root.eval.fit_all_llm_elos(logs))
}
