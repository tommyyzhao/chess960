#!/usr/bin/env python3
"""Sync Chess960 benchmark game logs and full thinking traces into a local
private archive and versioned Dolt SQL database.

Usage:
    python3 scripts/sync_archive.py --archive-dir /path/to/private-archives/chess960
    # or set CHESS960_ARCHIVE_DIR=/path/to/private-archives/chess960
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import subprocess
import tempfile
from pathlib import Path

DEFAULT_HYGIENE_REGEX = r"127\.0\.0\.1:|localhost:|/Users/|/home/|Bearer [A-Za-z0-9._-]{16,}|sk-[A-Za-z0-9._-]{16,}"

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS games (
    game_file VARCHAR(255) PRIMARY KEY,
    schema_version INT NOT NULL,
    timestamp_utc VARCHAR(64),
    position_id INT NOT NULL,
    white_name VARCHAR(160) NOT NULL,
    black_name VARCHAR(160) NOT NULL,
    white_kind VARCHAR(32) NOT NULL,
    black_kind VARCHAR(32) NOT NULL,
    winner VARCHAR(16) NOT NULL,
    reason VARCHAR(64) NOT NULL,
    forfeited_by VARCHAR(16),
    plies_played INT NOT NULL,
    duration_ms INT NOT NULL,
    white_input_tokens BIGINT NOT NULL,
    white_output_tokens BIGINT NOT NULL,
    white_reasoning_tokens BIGINT NOT NULL,
    black_input_tokens BIGINT NOT NULL,
    black_output_tokens BIGINT NOT NULL,
    black_reasoning_tokens BIGINT NOT NULL,
    start_fen VARCHAR(160) NOT NULL,
    final_fen VARCHAR(160) NOT NULL,
    pgn MEDIUMTEXT,
    has_thinking TINYINT(1) NOT NULL DEFAULT 0,
    INDEX idx_games_pos (position_id),
    INDEX idx_games_white (white_name),
    INDEX idx_games_black (black_name)
);

CREATE TABLE IF NOT EXISTS turns (
    game_file VARCHAR(255) NOT NULL,
    ply INT NOT NULL,
    turn INT NOT NULL,
    position_id INT NOT NULL,
    side VARCHAR(16) NOT NULL,
    model VARCHAR(160) NOT NULL,
    opponent VARCHAR(160) NOT NULL,
    uci TEXT,
    san VARCHAR(64),
    is_castling TINYINT(1) NOT NULL DEFAULT 0,
    action VARCHAR(32) NOT NULL,
    accepted TINYINT(1) NOT NULL DEFAULT 0,
    castling_diagnostic VARCHAR(64),
    input_tokens INT NOT NULL DEFAULT 0,
    output_tokens INT NOT NULL DEFAULT 0,
    reasoning_tokens INT NOT NULL DEFAULT 0,
    cached_input_tokens INT,
    latency_ms INT NOT NULL DEFAULT 0,
    resolved_model VARCHAR(160),
    finish_reason VARCHAR(64),
    move_plan TEXT,
    raw_output MEDIUMTEXT,
    thinking_kind VARCHAR(32),
    thinking LONGTEXT,
    PRIMARY KEY (game_file, ply, turn),
    INDEX idx_turns_model_kind (model, thinking_kind),
    INDEX idx_turns_pos_model (position_id, model)
);

CREATE TABLE IF NOT EXISTS thinking_turns (
    game_file VARCHAR(255) NOT NULL,
    ply INT NOT NULL,
    turn INT NOT NULL,
    position_id INT NOT NULL,
    side VARCHAR(16) NOT NULL,
    model VARCHAR(160) NOT NULL,
    opponent VARCHAR(160) NOT NULL,
    san VARCHAR(64),
    thinking_kind VARCHAR(32) NOT NULL,
    reasoning_tokens INT NOT NULL DEFAULT 0,
    thinking_len INT NOT NULL DEFAULT 0,
    thinking LONGTEXT NOT NULL,
    PRIMARY KEY (game_file, ply, turn),
    INDEX idx_tt_model (model),
    INDEX idx_tt_rtok (reasoning_tokens),
    INDEX idx_tt_len (thinking_len)
);
"""


def run_dolt(dolt_dir: Path, args: list[str], check: bool = True) -> subprocess.CompletedProcess:
    res = subprocess.run(
        ["dolt", *args],
        cwd=str(dolt_dir),
        capture_output=True,
        text=True,
        check=False,
    )
    if check and res.returncode != 0:
        raise RuntimeError(f"dolt {' '.join(args[:3])} failed ({res.returncode}): {res.stderr.strip() or res.stdout.strip()}")
    return res


def ensure_dolt_repo(dolt_dir: Path) -> None:
    dolt_dir.mkdir(parents=True, exist_ok=True)
    if not (dolt_dir / ".dolt").exists():
        run_dolt(dolt_dir, ["init", "--name", "chess960-archive", "--email", "archive@chess960.local"])
    for stmt in [s.strip() for s in SCHEMA_SQL.split(";") if s.strip()]:
        run_dolt(dolt_dir, ["sql", "-q", stmt + ";"])


def load_game_with_traces(public_path: Path, archive_games_dir: Path, public_traces_dir: Path) -> tuple[dict, bool]:
    # Prefer full archive copy (which retains full unstripped thinking text) if present.
    arch_path = archive_games_dir / public_path.name
    if arch_path.exists():
        g = json.loads(arch_path.read_text(encoding="utf-8"))
    else:
        g = json.loads(public_path.read_text(encoding="utf-8"))

    # Merge sanitized sidecar traces if present and game dialog lacks inline thinking.
    sidecar_path = public_traces_dir / public_path.name
    if sidecar_path.exists():
        sc = json.loads(sidecar_path.read_text(encoding="utf-8"))
        by_key: dict[tuple[int, int], tuple[str, str]] = {}
        for pl in sc.get("plies", []):
            for t in pl.get("turns", []):
                by_key[(pl["ply"], t["turn"])] = (t.get("thinking", ""), t.get("thinking_kind", "summary"))
        for pl in g.get("plies", []):
            for d in pl.get("dialog", []):
                key = (pl["ply"], d["turn"])
                if not d.get("thinking") and key in by_key:
                    d["thinking"], d["thinking_kind"] = by_key[key]

    has_thinking = any(
        bool((d.get("thinking") or "").strip())
        for pl in g.get("plies", [])
        for d in pl.get("dialog", [])
    )
    return g, has_thinking


def verify_dolt_hygiene(dolt_dir: Path, extra_pattern: str = "") -> None:
    """Fail closed before any remote push if private paths or secrets appear in Dolt tables."""
    pattern = DEFAULT_HYGIENE_REGEX
    if extra_pattern.strip():
        pattern = f"({pattern})|({extra_pattern.strip()})"
    esc = pattern.replace("'", "''")
    q = (
        "SELECT COUNT(*) AS hits FROM turns "
        f"WHERE thinking REGEXP '{esc}' OR raw_output REGEXP '{esc}' "
        f"OR move_plan REGEXP '{esc}' OR model REGEXP '{esc}';"
    )
    res = run_dolt(dolt_dir, ["sql", "-r", "json", "-q", q])
    rows = json.loads(res.stdout).get("rows", [])
    hits = int(rows[0].get("hits", 0)) if rows else 0
    if hits > 0:
        raise RuntimeError(f"Hygiene audit failed: {hits} disallowed match(es) found in Dolt turns table; aborting push.")


def sync(
    repo_root: Path,
    archive_dir: Path,
    commit: bool = True,
    push: bool = False,
    remote: str = "origin",
    branch: str = "main",
) -> None:
    public_games_dir = repo_root / "results" / "games_v3"
    public_traces_dir = repo_root / "leaderboard" / "traces"
    archive_games_dir = archive_dir / "games_v3"
    dolt_dir = archive_dir / "dolt"

    archive_games_dir.mkdir(parents=True, exist_ok=True)
    ensure_dolt_repo(dolt_dir)

    game_files = sorted(Path(p) for p in glob.glob(str(public_games_dir / "*.json")))
    if not game_files:
        print("No games found in", public_games_dir)
        return

    with tempfile.TemporaryDirectory() as td:
        games_csv = Path(td) / "games.csv"
        turns_csv = Path(td) / "turns.csv"
        thinking_csv = Path(td) / "thinking_turns.csv"

        game_cols = [
            "game_file", "schema_version", "timestamp_utc", "position_id",
            "white_name", "black_name", "white_kind", "black_kind",
            "winner", "reason", "forfeited_by", "plies_played", "duration_ms",
            "white_input_tokens", "white_output_tokens", "white_reasoning_tokens",
            "black_input_tokens", "black_output_tokens", "black_reasoning_tokens",
            "start_fen", "final_fen", "pgn", "has_thinking",
        ]
        turn_cols = [
            "game_file", "ply", "turn", "position_id", "side", "model", "opponent",
            "uci", "san", "is_castling", "action", "accepted", "castling_diagnostic",
            "input_tokens", "output_tokens", "reasoning_tokens", "cached_input_tokens",
            "latency_ms", "resolved_model", "finish_reason", "move_plan", "raw_output",
            "thinking_kind", "thinking",
        ]
        thinking_cols = [
            "game_file", "ply", "turn", "position_id", "side", "model", "opponent",
            "san", "thinking_kind", "reasoning_tokens", "thinking_len", "thinking",
        ]

        n_games = 0
        n_turns = 0
        n_thinking_games = 0
        n_thinking_turns = 0

        with (
            games_csv.open("w", newline="", encoding="utf-8") as gf,
            turns_csv.open("w", newline="", encoding="utf-8") as tf,
            thinking_csv.open("w", newline="", encoding="utf-8") as thf,
        ):
            gw = csv.writer(gf)
            tw = csv.writer(tf)
            thw = csv.writer(thf)
            gw.writerow(game_cols)
            tw.writerow(turn_cols)
            thw.writerow(thinking_cols)

            for p in game_files:
                g, has_th = load_game_with_traces(p, archive_games_dir, public_traces_dir)
                # Ensure full copy exists in private archive too
                arch_copy = archive_games_dir / p.name
                if not arch_copy.exists():
                    arch_copy.write_text(json.dumps(g), encoding="utf-8")

                n_games += 1
                if has_th:
                    n_thinking_games += 1

                gw.writerow([
                    p.name,
                    g.get("schema_version", 3),
                    g.get("timestamp_utc") or "",
                    g["position_id"],
                    g["white_name"],
                    g["black_name"],
                    g["white_kind"],
                    g["black_kind"],
                    g["winner"],
                    g["reason"],
                    g.get("forfeited_by") or "",
                    g.get("plies_played", len(g.get("plies", []))),
                    g.get("duration_ms", 0),
                    g.get("white_input_tokens", 0),
                    g.get("white_output_tokens", 0),
                    g.get("white_reasoning_tokens", 0),
                    g.get("black_input_tokens", 0),
                    g.get("black_output_tokens", 0),
                    g.get("black_reasoning_tokens", 0),
                    g["start_fen"],
                    g["final_fen"],
                    g.get("pgn") or "",
                    1 if has_th else 0,
                ])

                for pl in g.get("plies", []):
                    side = pl["side"]
                    model = g["white_name"] if side == "white" else g["black_name"]
                    opp = g["black_name"] if side == "white" else g["white_name"]
                    for d in pl.get("dialog", []):
                        th = d.get("thinking") or ""
                        if th.strip():
                            n_thinking_turns += 1
                            thw.writerow([
                                p.name,
                                pl["ply"],
                                d["turn"],
                                g["position_id"],
                                side,
                                model,
                                opp,
                                pl.get("san") or "",
                                d.get("thinking_kind") or "summary",
                                d.get("reasoning_tokens", 0),
                                len(th),
                                th,
                            ])
                        n_turns += 1
                        tw.writerow([
                            p.name,
                            pl["ply"],
                            d["turn"],
                            g["position_id"],
                            side,
                            model,
                            opp,
                            d.get("uci") or pl.get("uci") or "",
                            pl.get("san") or "",
                            1 if pl.get("is_castling") else 0,
                            d.get("action") or "",
                            1 if d.get("accepted") else 0,
                            d.get("castling_diagnostic") or "",
                            d.get("input_tokens", 0),
                            d.get("output_tokens", 0),
                            d.get("reasoning_tokens", 0),
                            "" if d.get("cached_input_tokens") is None else d["cached_input_tokens"],
                            d.get("latency_ms", 0),
                            d.get("resolved_model") or "",
                            d.get("finish_reason") or "",
                            d.get("plan") or "",
                            d.get("raw_output") or "",
                            d.get("thinking_kind") or "",
                            th,
                        ])

        # Upsert via dolt table import -u
        res_g = run_dolt(dolt_dir, ["table", "import", "-u", "games", str(games_csv)], check=False)
        if res_g.returncode != 0:
            raise RuntimeError(f"dolt import games failed: {res_g.stderr}\n{res_g.stdout}")
        res_t = run_dolt(dolt_dir, ["table", "import", "-u", "turns", str(turns_csv)], check=False)
        if res_t.returncode != 0:
            raise RuntimeError(f"dolt import turns failed: {res_t.stderr}\n{res_t.stdout}")
        if n_thinking_turns > 0:
            res_th = run_dolt(dolt_dir, ["table", "import", "-u", "thinking_turns", str(thinking_csv)], check=False)
            if res_th.returncode != 0:
                raise RuntimeError(f"dolt import thinking_turns failed: {res_th.stderr}\n{res_th.stdout}")

    if commit:
        diff_res = run_dolt(dolt_dir, ["diff", "--stat"], check=False)
        if diff_res.stdout.strip():
            run_dolt(dolt_dir, ["add", "."])
            cm = run_dolt(
                dolt_dir,
                ["commit", "-m", f"Sync {n_games} games ({n_thinking_games} with thinking, {n_turns} turns, {n_thinking_turns} thinking turns)"],
                check=False,
            )
            if cm.returncode != 0 and "no changes" not in (cm.stderr + cm.stdout).lower():
                raise RuntimeError(f"dolt commit failed ({cm.returncode}): {cm.stderr.strip() or cm.stdout.strip()}")

    print(
        f"Dolt archive synced at {dolt_dir}: {n_games} games ({n_thinking_games} with thinking), "
        f"{n_turns} LLM turns ({n_thinking_turns} with thinking traces)."
    )

    if push:
        verify_dolt_hygiene(dolt_dir, os.environ.get("CHESS960_HYGIENE_REGEX", ""))
        run_dolt(dolt_dir, ["push", remote, branch])
        print(f"Dolt archive hygiene-verified and pushed to {remote}/{branch}.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Sync Chess960 games & thinking traces to Dolt archive.")
    parser.add_argument(
        "--archive-dir",
        default=os.environ.get("CHESS960_ARCHIVE_DIR", ""),
        help="Private archive root directory (or set CHESS960_ARCHIVE_DIR).",
    )
    parser.add_argument("--no-commit", action="store_true", help="Skip dolt commit after import.")
    parser.add_argument("--push", action="store_true", help="Run hygiene audit and push to Dolt remote.")
    parser.add_argument("--remote", default="origin", help="Dolt remote name for --push (default: origin).")
    parser.add_argument("--branch", default="main", help="Dolt branch name for --push (default: main).")
    args = parser.parse_args()
    if not args.archive_dir:
        raise SystemExit("Pass --archive-dir or set CHESS960_ARCHIVE_DIR")
    sync(
        Path.cwd(),
        Path(os.path.expanduser(args.archive_dir)),
        commit=not args.no_commit,
        push=args.push,
        remote=args.remote,
        branch=args.branch,
    )


if __name__ == "__main__":
    main()
