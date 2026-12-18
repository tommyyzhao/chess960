// One request per item. Change one input field at a time, never include engine labels.
type Condition = "full"
    | "shuffle"
    | "reverse"
    | "fen"
    | "board"
    | "pieces"
    | "no_id"
    | "repeat"
    | "no_list"
    | "ascii"
    | "ed"
    | "de";

class Probe {
    id: string,
    condition: Condition,
    position: int,
    side: string,
    fen: string,
    board: string,
    ascii: string,
    pieces: string,
    legal: string[],
}

class Request {
    id: string,
    system: string,
    user: string,
}

function render(p: Probe) -> Request {
    if (p.condition == "ed" || p.condition == "de") {
        let pair = if (p.condition == "ed") {
            "e2e4, d2d4"
        } else {
            "d2d4, e2e4"
        };
        return Request {
            id: p.id,
            system: `Choose the stronger of the two candidate moves in Chess960. Return only a JSON object with one string field "uci" containing the chosen move.`,
            user: `Chess960 | Side to move: white\n${p.board}\nShredder-FEN: ${p.fen}\nCandidates: ${pair}`,
        };
    }
    let label = if (p.condition == "no_id") {
        ""
    } else {
        ` #${p.position}`
    };
    let view = match (p.condition) {
        "fen" => `Shredder-FEN: ${p.fen}`,
        "board" => p.board,
        "pieces" => p.pieces,
        "ascii" => p.ascii,
        _ => `${p.board}\nShredder-FEN: ${p.fen}`,
    };
    let actions = if (p.condition == "no_list") {
        ""
    } else {
        `\nLegal moves: ${p.legal.join(", ")}`
    };
    Request {
        id: p.id,
        system: `Choose the strongest legal move in Chess960. Use UCI. For castling move the king to its own rook's square. Return only a JSON object with one string field "uci".`,
        user: `Chess960${label} | Side to move: ${p.side}\n${view}${actions}`,
    }
}

function prepare(input_path: string, output_path: string) -> int
    throws baml.errors.Io
        | baml.errors.ParseError
        | baml.json.ParseError
        | baml.json.DecodeError
        | baml.json.SerializationError
{
    let probes = baml.json.decode<Probe[]>(baml.fs.read(input_path));
    let requests = probes.map((p) -> { render(p) });
    baml.fs.write_atomic(output_path, baml.json.stringify(requests).to_utf8());
    requests.length()
}

test "mask id without removing legal moves" {
    let req = render(Probe {
        id: "a",
        condition: "no_id",
        position: 518,
        side: "white",
        fen: "fen",
        board: "board",
        ascii: "ascii",
        pieces: "pieces",
        legal: ["e2e4", "a2a3"],
    });
    assert.is_true(!req.user.includes("518"));
    assert.is_true(req.user.includes("e2e4, a2a3"));
}

class CastleProbe {
    id: string,
    fen: string,
    uci: string,
}

function castle_requests(input_path: string, output_path: string) -> int
    throws baml.errors.Io
        | baml.errors.ParseError
        | baml.json.ParseError
        | baml.json.DecodeError
        | baml.json.SerializationError
{
    let probes = baml.json.decode<CastleProbe[]>(baml.fs.read(input_path));
    let requests = probes.map((p) -> {
        Request {
            id: p.id,
            system: `Decide whether the proposed Chess960 castling move is legal. The FEN specifies rook files for castling rights. UCI denotes castling as the king moving to its own rook's square. Return only a JSON object with one boolean field "legal".`,
            user: `Shredder-FEN: ${p.fen}\nMove: ${p.uci}`,
        }
    });
    baml.fs.write_atomic(output_path, baml.json.stringify(requests).to_utf8());
    requests.length()
}
