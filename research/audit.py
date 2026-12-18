"""Check the source data before reporting any analysis. Never infer missing protocols."""

import json
from collections import Counter, defaultdict
import chess
from design import ROOT, OUT, save
from reference import sha


def check_game(g):
    b = chess.Board.from_chess960_pos(g["position_id"])
    if b.shredder_fen() != g["start_fen"]:
        raise ValueError("Start")
    for i, p in enumerate(g["plies"]):
        m = b.parse_uci(p["uci"])
        if (i, p["side"], b.san(m), b.is_castling(m)) != (
            p["ply"],
            "white" if b.turn else "black",
            p["san"],
            p["is_castling"],
        ):
            raise ValueError("Move metadata")
        b.push(m)
        if b.shredder_fen() != p["fen_after"]:
            raise ValueError("Move state")
    if len(g["plies"]) != g["plies_played"] or b.shredder_fen() != g["final_fen"]:
        raise ValueError("End")
    if g["reason"] == "max_moves":
        if g["plies_played"] != 200 or g["winner"] != "draw":
            raise ValueError("Cap")
    elif g.get("forfeited_by"):
        if g["winner"] != {"white": "black", "black": "white"}[g["forfeited_by"]]:
            raise ValueError("Forfeit")
    else:
        if (
            b.result(claim_draw=True)
            != {"white": "1-0", "black": "0-1", "draw": "1/2-1/2"}[g["winner"]]
        ):
            raise ValueError("Result")
        if b.outcome(claim_draw=True).termination.name.lower() != g["reason"]:
            raise ValueError("Termination")


def audit():
    hashes = {}
    counts = {}
    excluded = []
    inputs = defaultdict(Counter)
    archive = {
        e["file"]: e["game"]
        for e in json.loads((ROOT / "leaderboard/data.json").read_text())["games"]
    }
    for folder in (
        "games_v3",
        "calibration/games_10000n",
        "games",
        "factorial/v2_3tool",
        "factorial/v3_direct",
        "factorial/v3_direct_cot",
    ):
        starts = Counter()
        plies = 0
        for path in sorted((ROOT / "results" / folder).glob("game_*.json")):
            g = json.loads(path.read_text())
            try:
                check_game(g)
            except Exception as error:
                raise ValueError(f"{path.name}: {error}") from error
            hashes[str(path.relative_to(ROOT))] = sha(path)
            starts[g["position_id"]] += 1
            plies += len(g["plies"])
            if folder != "games_v3":
                continue
            exported = archive.pop(path.name)
            for key in (
                "position_id",
                "winner",
                "white_name",
                "black_name",
                "final_fen",
            ):
                if exported[key] != g[key]:
                    raise ValueError(f"Export mismatch: {path.name}")
            if [p["uci"] for p in exported["plies"]] != [p["uci"] for p in g["plies"]]:
                raise ValueError("Export move drift")
            if any(
                g[s + "_kind"] == "llm" and not g.get(s + "_protocol")
                for s in ("white", "black")
            ):
                excluded.append(path.name)
            for s in ("white", "black"):
                if g[s + "_kind"] != "llm":
                    continue
                c = inputs[g[s + "_name"]]
                c.update(
                    games=1,
                    decisions=sum(p["side"] == s for p in g["plies"]),
                    calls=g[s + "_dialog_turns"],
                    input=g[s + "_input_tokens"],
                    output=g[s + "_output_tokens"],
                    reasoning=g.get(s + "_reasoning_tokens") or 0,
                )
        if not starts:
            raise ValueError("Empty cohort: " + folder)
        counts[folder] = dict(games=sum(starts.values()), plies=plies, starts=starts)
    if archive:
        raise ValueError("Unexpected games in dashboard")
    for c in inputs.values():
        # When upstream usage is ambiguous, bracket inclusion and exclusion rather than add twice.
        c["generated_lower"] = max(c["output"], c["reasoning"])
        c["generated_upper"] = c["output"] + c["reasoning"]
        c["raw_input_per_decision"] = round(c["input"] / max(c["decisions"], 1), 2)
    return dict(
        cohorts=counts, undocumented=excluded, usage=inputs, source_sha256=hashes
    )


if __name__ == "__main__":
    save(OUT / "audit.json", audit())
