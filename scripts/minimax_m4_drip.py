#!/usr/bin/env python3
"""Quota-aware, sequential (concurrency=1) drip runner for MiniMax-M4 Chess960 games.

Runs one game at a time against an ordered priority queue (minimal -> low ->
medium -> high across FSF-800/900, Patricia-L1, and cross-model H2H), stopping
cleanly on quota floor or HTTP 402 so every finished game is atomically saved
with its full thinking trace.

Designed to be invoked both manually and periodically (e.g. every 30m via
launchd/cron) so games accumulate patiently across 5-hour rolling windows.
"""
from __future__ import annotations

import argparse
import datetime as dt
import fcntl
import json
import os
import sqlite3
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

LOCK_PATH = Path("/tmp/chess960-minimax-m4-drip.lock")
MINIMAX_REMAINS_URL = "https://api.minimax.io/v1/api/openplatform/coding_plan/remains"

# Ordered priority batches: each item is (kind, args_dict).
# `run_anchor_bracket_v3` is resumable; calling it for a single (model, anchor, pos)
# runs only the 2 color-swapped games (1 at a time with concurrency=1).
QUEUE: list[tuple[str, dict[str, str]]] = [
    # 1. Core rating brackets: minimal & low first (lowest token burn, fastest Elo lock)
    ("anchor", {"models_csv": "minimax/MiniMax-M4(minimal)", "anchor_elos_csv": "800", "positions_csv": "0"}),
    ("anchor", {"models_csv": "minimax/MiniMax-M4(minimal)", "anchor_elos_csv": "900", "positions_csv": "0"}),
    ("anchor", {"models_csv": "minimax/MiniMax-M4(low)", "anchor_elos_csv": "800", "positions_csv": "0"}),
    ("anchor", {"models_csv": "minimax/MiniMax-M4(low)", "anchor_elos_csv": "900", "positions_csv": "0"}),
    ("anchor", {"models_csv": "minimax/MiniMax-M4(minimal)", "anchor_elos_csv": "800", "positions_csv": "194"}),
    ("anchor", {"models_csv": "minimax/MiniMax-M4(minimal)", "anchor_elos_csv": "900", "positions_csv": "194"}),
    ("anchor", {"models_csv": "minimax/MiniMax-M4(low)", "anchor_elos_csv": "800", "positions_csv": "194"}),
    ("anchor", {"models_csv": "minimax/MiniMax-M4(low)", "anchor_elos_csv": "900", "positions_csv": "194"}),
    # 2. Medium & high tiers
    ("anchor", {"models_csv": "minimax/MiniMax-M4(medium)", "anchor_elos_csv": "800", "positions_csv": "0"}),
    ("anchor", {"models_csv": "minimax/MiniMax-M4(medium)", "anchor_elos_csv": "900", "positions_csv": "0"}),
    ("anchor", {"models_csv": "minimax/MiniMax-M4(high)", "anchor_elos_csv": "800", "positions_csv": "0"}),
    ("anchor", {"models_csv": "minimax/MiniMax-M4(high)", "anchor_elos_csv": "900", "positions_csv": "0"}),
    ("anchor", {"models_csv": "minimax/MiniMax-M4(medium)", "anchor_elos_csv": "800", "positions_csv": "194"}),
    ("anchor", {"models_csv": "minimax/MiniMax-M4(medium)", "anchor_elos_csv": "900", "positions_csv": "194"}),
    ("anchor", {"models_csv": "minimax/MiniMax-M4(high)", "anchor_elos_csv": "800", "positions_csv": "194"}),
    ("anchor", {"models_csv": "minimax/MiniMax-M4(high)", "anchor_elos_csv": "900", "positions_csv": "194"}),
    # 3. Lichess Chess960-rated engine (Patricia-L1)
    ("patricia", {"models_csv": "minimax/MiniMax-M4(minimal)", "anchor_elos_csv": "1", "positions_csv": "0"}),
    ("patricia", {"models_csv": "minimax/MiniMax-M4(low)", "anchor_elos_csv": "1", "positions_csv": "0"}),
    ("patricia", {"models_csv": "minimax/MiniMax-M4(medium)", "anchor_elos_csv": "1", "positions_csv": "0"}),
    ("patricia", {"models_csv": "minimax/MiniMax-M4(high)", "anchor_elos_csv": "1", "positions_csv": "0"}),
    # 4. Within-family & cross-model H2H Swiss rounds
    ("swiss", {
        "models_csv": "minimax/MiniMax-M4(minimal),minimax/MiniMax-M4(low),minimax/MiniMax-M4(medium),minimax/MiniMax-M4(high)",
        "rounds": "1",
        "positions_csv": "388",
        "min_anchor_games": "0",
    }),
    ("swiss", {
        "models_csv": "minimax/MiniMax-M4(low),cc/claude-haiku-5-5(high),minimax/MiniMax-M4(medium),cc/claude-opus-5(medium)",
        "rounds": "1",
        "positions_csv": "600",
        "min_anchor_games": "0",
    }),
]


def log(msg: str) -> None:
    ts = time.strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


def load_api_key(key_env: str, sqlite_path: str) -> str:
    k = os.environ.get(key_env, "").strip()
    if k:
        return k
    if sqlite_path and os.path.exists(sqlite_path):
        con = sqlite3.connect(sqlite_path)
        try:
            row = con.execute("SELECT key FROM apiKeys WHERE isActive = 1 LIMIT 1").fetchone()
            if row and row[0]:
                return str(row[0])
        finally:
            con.close()
    raise RuntimeError("No gateway API key found in env or sqlite DB")


def load_minimax_provider_key(sqlite_path: str) -> str | None:
    env_key = os.environ.get("MINIMAX_API_KEY", "").strip()
    if env_key:
        return env_key
    if sqlite_path and os.path.exists(sqlite_path):
        con = sqlite3.connect(sqlite_path)
        try:
            row = con.execute(
                "SELECT data FROM providerConnections "
                "WHERE provider LIKE '%minimax%' AND isActive = 1 "
                "ORDER BY priority ASC LIMIT 1"
            ).fetchone()
            if row and row[0]:
                payload = json.loads(row[0])
                key = payload.get("apiKey") or payload.get("accessToken")
                if key:
                    return str(key)
        except Exception as e:
            log(f"WARN: failed to read minimax provider key from DB: {e}")
        finally:
            con.close()
    return None


def fetch_live_minimax_quota(sqlite_path: str) -> tuple[int | None, int | None, str | None, str]:
    """Query MiniMax's live coding_plan/remains API directly.

    Returns (remaining_5h_pct, remaining_7d_pct, reset_5h_utc, source).
    """
    key = load_minimax_provider_key(sqlite_path)
    if not key:
        return (None, None, None, "none")
    try:
        req = urllib.request.Request(
            MINIMAX_REMAINS_URL,
            headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=15) as resp:
            data = json.loads(resp.read().decode("utf-8", "replace"))
        for entry in data.get("model_remains", []):
            if entry.get("model_name") == "general":
                r5 = entry.get("current_interval_remaining_percent")
                r7 = entry.get("current_weekly_remaining_percent")
                end_ms = entry.get("end_time")
                reset_iso = None
                if isinstance(end_ms, (int, float)) and end_ms > 0:
                    reset_iso = dt.datetime.fromtimestamp(
                        end_ms / 1000.0, tz=dt.timezone.utc
                    ).strftime("%Y-%m-%dT%H:%M:%SZ")
                return (
                    int(r5) if r5 is not None else None,
                    int(r7) if r7 is not None else None,
                    reset_iso,
                    "live-api",
                )
    except Exception as e:
        log(f"WARN: live MiniMax quota query failed ({e}); falling back to quota.jsonl")
    return (None, None, None, "none")


def read_minimax_quota(
    quota_jsonl: str,
    gateway_db: str = "",
) -> tuple[int | None, int | None, str | None, str]:
    """Return (remaining_5h_pct, remaining_7d_pct, reset_5h_utc, source)."""
    r5, r7, reset5, src = fetch_live_minimax_quota(gateway_db)
    if r5 is not None or r7 is not None:
        return (r5, r7, reset5, src)
    if not quota_jsonl or not os.path.exists(quota_jsonl):
        return (None, None, None, "none")
    try:
        with open(quota_jsonl, "rb") as f:
            f.seek(0, os.SEEK_END)
            size = f.tell()
            f.seek(max(0, size - 65536))
            lines = f.read().decode("utf-8", "replace").splitlines()
        for ln in reversed(lines):
            ln = ln.strip()
            if not ln:
                continue
            row = json.loads(ln)
            for plan in row.get("plans", []):
                if plan.get("provider") == "minimax":
                    q = plan.get("quotas", {})
                    q5 = q.get("M-series (5h)") or {}
                    q7 = q.get("M-series (7d)") or {}
                    return (
                        q5.get("remainingPercentage"),
                        q7.get("remainingPercentage"),
                        q5.get("resetAt"),
                        "quota-jsonl",
                    )
    except Exception as e:
        log(f"WARN: failed to parse quota jsonl: {e}")
    return (None, None, None, "none")


def count_m4_games(repo_root: Path) -> int:
    return len(list((repo_root / "results" / "games_v3").glob("*MiniMax-M4*.json")))


def describe_m4_checkpoints(repo_root: Path) -> str:
    ckpt_dir = repo_root / "results" / "games_v3" / ".checkpoints"
    if not ckpt_dir.exists():
        return "none"
    parts: list[str] = []
    for p in sorted(ckpt_dir.glob("*MiniMax-M4*.json")):
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            ply = data.get("ply", "?")
            parts.append(f"{p.name}@ply{ply}")
        except Exception:
            parts.append(f"{p.name}@unreadable")
    return ", ".join(parts) if parts else "none"


def run_step(
    repo_root: Path,
    baml_bin: str,
    kind: str,
    params: dict[str, str],
    env: dict[str, str],
) -> tuple[bool, bool, str]:
    """Run one resumable BAML step. Returns (ok, hit_quota_402, output_tail)."""
    if kind in ("anchor", "patricia"):
        cmd = [
            baml_bin, "run", "eval.run_anchor_bracket_v3", "--",
            "--models_csv", params["models_csv"],
            "--anchor_elos_csv", params["anchor_elos_csv"],
            "--positions_csv", params["positions_csv"],
            "--concurrency", "1",
        ]
        if kind == "patricia":
            cmd.extend(["--use_patricia", "true"])
    elif kind == "swiss":
        cmd = [
            baml_bin, "run", "eval.run_swiss_v3", "--",
            "--models_csv", params["models_csv"],
            "--rounds", params["rounds"],
            "--positions_csv", params["positions_csv"],
            "--min_anchor_games", params["min_anchor_games"],
            "--concurrency", "1",
        ]
    else:
        raise ValueError(f"Unknown kind: {kind}")

    res = subprocess.run(cmd, cwd=str(repo_root), env=env, capture_output=True, text=True)
    combined = (res.stdout or "") + "\n" + (res.stderr or "")
    hit_402 = "insufficient_balance" in combined or "[402]" in combined or "usage limit" in combined.lower()
    tail = "\n".join(combined.strip().splitlines()[-8:])
    return (res.returncode == 0, hit_402, tail)


def main() -> None:
    parser = argparse.ArgumentParser(description="Patient quota-aware MiniMax-M4 Chess960 drip runner.")
    parser.add_argument("--repo-root", default=str(Path(__file__).resolve().parent.parent))
    parser.add_argument("--gateway-url", default=os.environ.get("CHESS960_GATEWAY_URL", ""))
    parser.add_argument("--gateway-db", default=os.environ.get("CHESS960_GATEWAY_DB", ""))
    parser.add_argument("--quota-jsonl", default=os.environ.get("CHESS960_QUOTA_JSONL", ""))
    parser.add_argument("--archive-dir", default=os.environ.get("CHESS960_ARCHIVE_DIR", ""))
    parser.add_argument("--baml-bin", default=os.environ.get("BAML_BIN", "baml"))
    parser.add_argument("--max-new-games", type=int, default=4, help="Stop after this many newly completed games per invocation.")
    parser.add_argument("--min-5h-pct", type=int, default=15, help="Skip run if 5h remaining quota is below this percentage.")
    parser.add_argument("--min-7d-pct", type=int, default=10, help="Skip run if 7d remaining quota is below this percentage.")
    parser.add_argument("--skip-export", action="store_true", help="Skip leaderboard export & Dolt sync after run.")
    args = parser.parse_args()

    # Non-blocking single-instance lock
    lock_fh = open(LOCK_PATH, "w")
    try:
        fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        log("Another minimax_m4_drip instance is already running; exiting cleanly.")
        return

    repo_root = Path(args.repo_root).resolve()
    gateway_db = os.path.expanduser(args.gateway_db) if args.gateway_db else ""
    quota_jsonl = os.path.expanduser(args.quota_jsonl) if args.quota_jsonl else ""
    r5, r7, reset5, qsrc = read_minimax_quota(quota_jsonl, gateway_db)
    log(
        f"Preflight ({qsrc}): MiniMax quota 5h={r5}% (reset {reset5}), 7d={r7}%; "
        f"M4 games={count_m4_games(repo_root)}; checkpoints=[{describe_m4_checkpoints(repo_root)}]"
    )
    if r5 is not None and r5 < args.min_5h_pct:
        log(f"5h quota {r5}% < floor {args.min_5h_pct}% — sleeping until next window ({reset5}).")
        return
    if r7 is not None and r7 < args.min_7d_pct:
        log(f"7d quota {r7}% < floor {args.min_7d_pct}% — preserving weekly quota.")
        return

    if not args.gateway_url:
        raise SystemExit("Pass --gateway-url or set CHESS960_GATEWAY_URL")
    api_key = load_api_key("CHESS960_GATEWAY_KEY", gateway_db)
    env = os.environ.copy()
    env["CHESS960_GATEWAY_URL"] = args.gateway_url
    env["CHESS960_GATEWAY_KEY"] = api_key
    env["CHESS960_STREAM"] = "0"
    env["CHESS960_GATEWAY_TIMEOUT_SECS"] = "240"
    env["CHESS960_CAPTURE_THINKING"] = "1"
    if args.archive_dir:
        env["CHESS960_ARCHIVE_DIR"] = os.path.expanduser(args.archive_dir)

    start_count = count_m4_games(repo_root)
    new_games = 0

    for idx, (kind, params) in enumerate(QUEUE):
        if new_games >= args.max_new_games:
            log(f"Reached --max-new-games={args.max_new_games}; pausing cleanly.")
            break
        r5, r7, reset5, _ = read_minimax_quota(quota_jsonl, gateway_db)
        if (r5 is not None and r5 < args.min_5h_pct) or (r7 is not None and r7 < args.min_7d_pct):
            log(f"Quota floor reached mid-run (5h={r5}%, 7d={r7}%); pausing cleanly.")
            break

        before = count_m4_games(repo_root)
        ok, hit_402, tail = run_step(repo_root, args.baml_bin, kind, params, env)
        after = count_m4_games(repo_root)
        delta = after - before
        new_games += delta

        if delta > 0:
            log(f"Step {idx+1}/{len(QUEUE)} ({params.get('models_csv')}): +{delta} game(s) saved (total M4={after})")
        if hit_402:
            log(
                f"Step {idx+1} hit MiniMax 402 quota limit; mid-game progress saved "
                f"(checkpoints=[{describe_m4_checkpoints(repo_root)}]). Pausing until next window.\n{tail}"
            )
            break
        if not ok:
            log(f"Step {idx+1} exited non-zero (continuing):\n{tail}")

    total_after = count_m4_games(repo_root)
    log(
        f"Run finished: +{total_after - start_count} new MiniMax-M4 game(s) "
        f"(total M4={total_after}; checkpoints=[{describe_m4_checkpoints(repo_root)}])."
    )

    if total_after > start_count and not args.skip_export:
        log("Exporting updated leaderboard...")
        exp = subprocess.run([args.baml_bin, "run", "leaderboard.export_leaderboard"], cwd=str(repo_root), env=env, capture_output=True, text=True)
        log(f"export_leaderboard rc={exp.returncode}: {(exp.stdout or exp.stderr).strip().splitlines()[-1] if (exp.stdout or exp.stderr) else ''}")
        if args.archive_dir:
            log("Syncing & pushing Dolt archive...")
            syn = subprocess.run(
                [sys.executable, str(repo_root / "scripts" / "sync_archive.py"), "--archive-dir", os.path.expanduser(args.archive_dir), "--push"],
                cwd=str(repo_root),
                capture_output=True,
                text=True,
            )
            log(f"sync_archive rc={syn.returncode}: {(syn.stdout or syn.stderr).strip()}")


if __name__ == "__main__":
    main()
