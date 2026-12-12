// Pure-BAML localhost HTTP server for the Chess960 dashboard and scientific dataset.
// Run via: baml run leaderboard.serve -- --bind "127.0.0.1:8765"

function _resp(status: int, content_type: string, body: string) -> baml.http.Response throws never {
    baml.http.Response.new(
        status,
        { "content-type": content_type, "cache-control": "no-store" },
        body.to_utf8(),
    )
}

function _serve_file(path: string, content_type: string) -> baml.http.Response throws never {
    let text = baml.fs.read(path) catch_all (_) {
        _ => return _resp(404, "text/plain; charset=utf-8", `Not found: ${path}`),
    };
    _resp(200, content_type, text)
}

function _serve_live_payload(as_js: bool) -> baml.http.Response throws never {
    let payload = build_live_payload() catch_all (_) {
        _ => return _resp(
            500,
            "application/json",
            `{"error": "failed to build payload"}`,
        ),
    };
    let text = baml.json.stringify(payload) catch_all (_) {
        _ => return _resp(
            500,
            "application/json",
            `{"error": "failed to serialize payload"}`,
        ),
    };
    if (as_js) {
        _resp(
            200,
            "application/javascript; charset=utf-8",
            `window.LEADERBOARD_DATA = ${text};\n`,
        )
    } else {
        _resp(200, "application/json; charset=utf-8", text)
    }
}

function _serve_game_file(fname: string) -> baml.http.Response throws never {
    if (!fname || fname.includes("/") || fname.includes("..") || !fname.ends_with(".json")) {
        return _resp(
            400,
            "application/json",
            `{"error": "invalid game filename"}`,
        );
    }
    _serve_file(
        `${root.eval.GAMES_DIR}/${fname}`,
        "application/json; charset=utf-8",
    )
}

function _handle_request(req: baml.http.ServerRequest) -> baml.http.Response throws never {
    let path = req.url.split("?").at(0) ?? req.url;
    match (path) {
        "/" | "/index.html" =>
            _serve_file(`${LEADERBOARD_DIR}/index.html`, "text/html; charset=utf-8"),
        "/data.json" | "/api/data.json" => _serve_live_payload(false),
        "/data.js" => _serve_live_payload(true),
        "/traces_index.json" => _serve_file(
            `${LEADERBOARD_DIR}/traces_index.json`,
            "application/json; charset=utf-8",
        ),
        "/dataset/games.jsonl" => _serve_file(
            `${root.eval.RESULTS_DIR}/games.jsonl`,
            "application/x-ndjson; charset=utf-8",
        ),
        "/dataset/plies.jsonl" => _serve_file(
            `${root.eval.RESULTS_DIR}/plies.jsonl`,
            "application/x-ndjson; charset=utf-8",
        ),
        "/dataset/anchors.json" => _serve_file(
            root.eval.CALIBRATION_ANCHORS_PATH,
            "application/json; charset=utf-8",
        ),
        "/dataset/manifest.json" => _serve_file(
            `${root.eval.RESULTS_DIR}/manifest.json`,
            "application/json; charset=utf-8",
        ),
        "/dataset/positions.json" => _serve_file(
            `${root.eval.RESULTS_DIR}/positions.json`,
            "application/json; charset=utf-8",
        ),
        _ => if (path.starts_with("/api/games/")) {
            _serve_game_file(path.slice(11, path.length()))
        } else {
            _resp(404, "text/plain; charset=utf-8", `Not found: ${path}`)
        },
    }
}

function serve(bind: string = "127.0.0.1:8765") -> void
    throws root.game.BridgeError
        | baml.errors.Io
        | baml.errors.InvalidArgument
        | baml.json.ParseError
        | baml.json.DecodeError
        | baml.json.SerializationError
{
    let summary = export_leaderboard();
    log.info(summary);
    let server = baml.http.Server.bind(bind);
    log.info(
        `Chess960 minimalist dashboard listening at http://${server.addr()}/#leaderboard`,
    );
    server.serve((req) -> { _handle_request(req) });
}
