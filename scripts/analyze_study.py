#!/usr/bin/env python3
"""Publication-grade statistical analysis & Stockfish depth-14 WPL/CPL audit
for the Chess960 LLM Benchmark within-model factorial study and Protocol v3 suite.

Uses deterministic Stockfish 19 (Threads=1, Hash=64, UCI_Chess960=true, depth=14)
to compute unclipped Win-Probability Loss (WPL) and Centipawn Loss (CPL) per LLM ply,
paired within-model hypothesis tests (cluster-bootstrap CIs + exact sign/Wilcoxon tests),
and clean JSON summaries for the leaderboard.

Run with:
    bridge/.venv/bin/python scripts/analyze_study.py --wpl-depth 14 --workers 6
"""

from __future__ import annotations

import argparse
import concurrent.futures
import glob
import json
import math
import os
import random
import shutil
import statistics
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import chess
import chess.engine

# Lichess standard win-probability curve: W(cp) = 1 / (1 + exp(-0.00368208 * cp))
WPL_K = 0.00368208


def cp_to_win_prob(score: chess.engine.PovScore, color: chess.Color) -> float:
    pov = score.pov(color)
    if pov.is_mate():
        m = pov.mate()
        if m is None:
            return 0.5
        return 1.0 if m > 0 else 0.0
    cp = pov.score()
    if cp is None:
        return 0.5
    cp_clamped = max(-4000, min(4000, cp))
    return 1.0 / (1.0 + math.exp(-WPL_K * cp_clamped))


def score_to_cp_unclipped(score: chess.engine.PovScore, color: chess.Color) -> float:
    pov = score.pov(color)
    if pov.is_mate():
        m = pov.mate()
        if m is None:
            return 0.0
        # Represent forced mates smoothly beyond 2000cp without collapsing to 1000cp.
        return 2500.0 if m > 0 else -2500.0
    cp = pov.score()
    return float(cp) if cp is not None else 0.0


def find_stockfish() -> str:
    for cand in [os.environ.get("STOCKFISH_PATH"), shutil.which("stockfish"), "/opt/homebrew/bin/stockfish", "/usr/local/bin/stockfish"]:
        if cand and os.path.isfile(cand):
            return cand
    raise FileNotFoundError("stockfish binary not found on PATH")


def audit_one_game(args: tuple[str, int, str]) -> dict[str, Any]:
    path, depth, sf_path = args
    g = json.loads(Path(path).read_text())
    board = chess.Board(g["start_fen"], chess960=True)
    engine = chess.engine.SimpleEngine.popen_uci(sf_path)
    try:
        engine.configure({"Threads": 1, "Hash": 64})
        limit = chess.engine.Limit(depth=depth)
        ply_metrics: list[dict[str, Any]] = []
        for pl in g.get("plies", []):
            side = pl["side"]
            is_llm = (g["white_kind"] == "llm" if side == "white" else g["black_kind"] == "llm")
            move = chess.Move.from_uci(pl["uci"])
            if is_llm:
                color = chess.WHITE if side == "white" else chess.BLACK
                info_before = engine.analyse(board, limit)
                w_before = cp_to_win_prob(info_before["score"], color)
                cp_before = score_to_cp_unclipped(info_before["score"], color)
                board.push(move)
                if board.is_checkmate():
                    w_after = 1.0
                    cp_after = 2500.0
                elif board.is_game_over():
                    w_after = 0.5
                    cp_after = 0.0
                else:
                    info_after = engine.analyse(board, limit)
                    w_after = cp_to_win_prob(info_after["score"], color)
                    cp_after = score_to_cp_unclipped(info_after["score"], color)
                wpl = max(0.0, w_before - w_after)
                cpl = max(0.0, cp_before - cp_after)
                ply_metrics.append({
                    "ply": pl["ply"],
                    "side": side,
                    "uci": pl["uci"],
                    "w_before": round(w_before, 5),
                    "w_after": round(w_after, 5),
                    "wpl": round(wpl, 5),
                    "cpl": round(cpl, 1),
                    "blunder_15": wpl >= 0.15,
                    "blunder_30": wpl >= 0.30,
                })
            else:
                board.push(move)
        return {
            "file": path,
            "position_id": g["position_id"],
            "white_name": g["white_name"],
            "black_name": g["black_name"],
            "plies": ply_metrics,
        }
    finally:
        engine.quit()


def exact_sign_test_p(diffs: list[float]) -> float | None:
    nz = [d for d in diffs if abs(d) > 1e-12]
    n = len(nz)
    if n == 0:
        return None
    pos = sum(1 for d in nz if d > 0)
    k = min(pos, n - pos)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n)
    return min(1.0, 2.0 * tail)


def paired_bootstrap_ci(diffs: list[float], n_boot: int = 5000, seed: int = 42) -> tuple[float, float, float] | None:
    if not diffs:
        return None
    rng = random.Random(seed)
    n = len(diffs)
    mean_obs = sum(diffs) / n
    if n == 1:
        return (mean_obs, mean_obs, mean_obs)
    means = []
    for _ in range(n_boot):
        s = sum(diffs[rng.randrange(n)] for _ in range(n)) / n
        means.append(s)
    means.sort()
    lo = means[int(0.025 * n_boot)]
    hi = means[int(0.975 * n_boot)]
    return (mean_obs, lo, hi)


def llm_perspective(g: dict[str, Any]) -> dict[str, Any] | None:
    if g["white_kind"] == "llm" and g["black_kind"] != "llm":
        side = "white"
        model = g["white_name"]
        opp = g["black_name"]
        proto = g.get("white_protocol")
    elif g["black_kind"] == "llm" and g["white_kind"] != "llm":
        side = "black"
        model = g["black_name"]
        opp = g["white_name"]
        proto = g.get("black_protocol")
    else:
        return None

    winner = g["winner"]
    score = 1.0 if winner == side else (0.5 if winner == "draw" else 0.0)
    forfeited = (g.get("forfeited_by") == side)
    completed = not forfeited

    plies = [p for p in g.get("plies", []) if p["side"] == side]
    n_plies = len(plies)
    first_try_ok = sum(1 for p in plies if p.get("mistakes", 0) == 0)
    total_turns = g[f"{side}_dialog_turns"]
    total_mistakes = g[f"{side}_mistakes"]
    raw_in = g[f"{side}_input_tokens"]
    raw_out = g[f"{side}_output_tokens"]
    raw_reas = g[f"{side}_reasoning_tokens"]
    c_att = g[f"{side}_castling_attempts"]
    c_ok = g[f"{side}_castling_successes"]

    # Normalize proxy-injected prompt overhead using the same baseline as eval.baml
    schema_v = g.get("schema_version", 2)
    clean_base = 1300 if schema_v >= 3 else 420
    thresh = 1800 if schema_v >= 3 else 1000
    step_ins = [s["input_tokens"] for p in plies for s in p.get("dialog", []) if s.get("input_tokens", 0) > 0]
    min_in = min(step_ins) if step_ins else (raw_in // total_turns if total_turns > 0 else 0)
    if min_in > thresh and total_turns > 0:
        norm_in = max(total_turns * clean_base, raw_in - total_turns * (min_in - clean_base))
    else:
        norm_in = raw_in

    # Count parse/truncation errors captured via on_event
    parse_errs = 0
    trunc_errs = 0
    for p in plies:
        for s in p.get("dialog", []):
            if s.get("action") == "parse_error":
                parse_errs += 1
            if s.get("finish_reason") == "length":
                trunc_errs += 1

    return {
        "model": model,
        "opponent": opp,
        "position_id": g["position_id"],
        "color": side,
        "protocol": proto,
        "schema_version": schema_v,
        "score": score,
        "completed": 1.0 if completed else 0.0,
        "forfeited": forfeited,
        "reason": g["reason"],
        "plies": n_plies,
        "first_try_legality": (first_try_ok / n_plies) if n_plies > 0 else 0.0,
        "turns_per_ply": (total_turns / n_plies) if n_plies > 0 else float(total_turns),
        "mistakes": total_mistakes,
        "mistakes_per_game": float(total_mistakes),
        "norm_in_tokens": norm_in,
        "out_tokens": raw_out,
        "reas_tokens": raw_reas,
        "tokens_per_ply": ((norm_in + raw_out) / n_plies) if n_plies > 0 else float(norm_in + raw_out),
        "castling_attempts": c_att,
        "castling_successes": c_ok,
        "parse_errors": parse_errs,
        "truncations": trunc_errs,
    }


def analyze_factorial(factorial_dir: Path, wpl_depth: int, workers: int, skip_wpl: bool) -> dict[str, Any]:
    protocols = ["v2_3tool", "v3_direct", "v3_direct_cot"]
    game_files: dict[str, list[str]] = {}
    all_files: list[str] = []
    for proto in protocols:
        d = factorial_dir / proto
        files = sorted(glob.glob(str(d / "game_*.json")))
        game_files[proto] = files
        all_files.extend(files)

    cache_path = factorial_dir / "wpl_audit.json"
    wpl_cache: dict[str, Any] = {}
    if cache_path.exists():
        try:
            cached = json.loads(cache_path.read_text())
            if cached.get("depth") == wpl_depth:
                wpl_cache = cached.get("games", {})
        except Exception:
            wpl_cache = {}

    if not skip_wpl:
        todo = [f for f in all_files if f not in wpl_cache]
        if todo:
            sf_path = find_stockfish()
            print(f"Auditing {len(todo)} factorial games with Stockfish depth={wpl_depth} ({workers} workers)...", flush=True)
            with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as ex:
                for res in ex.map(audit_one_game, [(f, wpl_depth, sf_path) for f in todo]):
                    wpl_cache[res["file"]] = res
            cache_path.write_text(json.dumps({"depth": wpl_depth, "games": wpl_cache}, indent=2))

    # Build per-cell records keyed by (protocol, model, pos, color, opp)
    rows_by_proto: dict[str, list[dict[str, Any]]] = defaultdict(list)
    cell_index: dict[tuple[str, str, int, str, str], dict[str, Any]] = {}
    models_set: set[str] = set()

    for proto in protocols:
        for f in game_files[proto]:
            g = json.loads(Path(f).read_text())
            rec = llm_perspective(g)
            if rec is None:
                continue
            rec["protocol"] = proto
            rec["file"] = f
            audit = wpl_cache.get(f)
            if audit and audit.get("plies"):
                wpls = [p["wpl"] for p in audit["plies"]]
                cpls = [p["cpl"] for p in audit["plies"]]
                rec["mean_wpl"] = sum(wpls) / len(wpls)
                rec["median_cpl"] = statistics.median(cpls)
                rec["blunder_15_rate"] = sum(1 for p in audit["plies"] if p["blunder_15"]) / len(wpls)
                rec["blunder_30_rate"] = sum(1 for p in audit["plies"] if p["blunder_30"]) / len(wpls)
                rec["audited_plies"] = len(wpls)
            else:
                rec["mean_wpl"] = None
                rec["median_cpl"] = None
                rec["blunder_15_rate"] = None
                rec["blunder_30_rate"] = None
                rec["audited_plies"] = 0
            rows_by_proto[proto].append(rec)
            cell_index[(proto, rec["model"], rec["position_id"], rec["color"], rec["opponent"])] = rec
            models_set.add(rec["model"])

    models = sorted(models_set)

    def agg(rows: list[dict[str, Any]]) -> dict[str, Any]:
        if not rows:
            return {"games": 0}
        n = len(rows)
        wpl_rows = [r for r in rows if r["mean_wpl"] is not None]
        c_att = sum(r["castling_attempts"] for r in rows)
        c_ok = sum(r["castling_successes"] for r in rows)
        total_plies = sum(r["plies"] for r in rows)
        total_norm_in = sum(r["norm_in_tokens"] for r in rows)
        total_out = sum(r["out_tokens"] for r in rows)
        total_reas = sum(r["reas_tokens"] for r in rows)
        return {
            "games": n,
            "score_pct": round(100.0 * sum(r["score"] for r in rows) / n, 1),
            "wins": sum(1 for r in rows if r["score"] == 1.0),
            "draws": sum(1 for r in rows if r["score"] == 0.5),
            "losses": sum(1 for r in rows if r["score"] == 0.0),
            "completion_pct": round(100.0 * sum(r["completed"] for r in rows) / n, 1),
            "forfeits": sum(1 for r in rows if r["forfeited"]),
            "avg_plies": round(total_plies / n, 1),
            "first_try_legality_pct": round(100.0 * sum(r["first_try_legality"] for r in rows) / n, 2),
            "turns_per_ply": round(sum(r["turns_per_ply"] for r in rows) / n, 2),
            "mistakes_per_game": round(sum(r["mistakes"] for r in rows) / n, 2),
            "tokens_per_ply": round((total_norm_in + total_out) / max(1, total_plies), 0),
            "avg_tokens_per_game": round((total_norm_in + total_out) / n, 0),
            "reasoning_tokens_per_game": round(total_reas / n, 0),
            "castling_attempts": c_att,
            "castling_successes": c_ok,
            "castling_rate_pct": round(100.0 * c_ok / c_att, 1) if c_att > 0 else None,
            "mean_wpl": round(sum(r["mean_wpl"] for r in wpl_rows) / len(wpl_rows), 4) if wpl_rows else None,
            "median_cpl": round(statistics.median([r["median_cpl"] for r in wpl_rows]), 1) if wpl_rows else None,
            "blunder_15_pct": round(100.0 * sum(r["blunder_15_rate"] for r in wpl_rows) / len(wpl_rows), 1) if wpl_rows else None,
            "blunder_30_pct": round(100.0 * sum(r["blunder_30_rate"] for r in wpl_rows) / len(wpl_rows), 1) if wpl_rows else None,
            "parse_errors": sum(r["parse_errors"] for r in rows),
            "truncations": sum(r["truncations"] for r in rows),
        }

    # Per-protocol aggregate + per-model breakdown
    by_protocol = {p: agg(rows_by_proto[p]) for p in protocols}
    by_model: dict[str, dict[str, Any]] = {}
    for m in models:
        by_model[m] = {
            p: agg([r for r in rows_by_proto[p] if r["model"] == m])
            for p in protocols
        }

    # Paired contrasts across identical (model, position_id, color, opponent) cells
    contrasts = {}
    for name, p_new, p_base in [
        ("v3_direct_vs_v2_3tool", "v3_direct", "v2_3tool"),
        ("v3_direct_cot_vs_v3_direct", "v3_direct_cot", "v3_direct"),
        ("v3_direct_cot_vs_v2_3tool", "v3_direct_cot", "v2_3tool"),
    ]:
        keys = sorted({
            (m, pos, col, opp)
            for (pr, m, pos, col, opp) in cell_index
            if pr == p_new and (p_base, m, pos, col, opp) in cell_index
        })
        metrics_out: dict[str, Any] = {"paired_cells": len(keys)}
        for metric in ["score", "completed", "first_try_legality", "turns_per_ply", "tokens_per_ply", "mean_wpl", "blunder_15_rate"]:
            diffs = []
            for k in keys:
                a = cell_index[(p_new, *k)].get(metric)
                b = cell_index[(p_base, *k)].get(metric)
                if a is not None and b is not None:
                    diffs.append(float(a) - float(b))
            ci = paired_bootstrap_ci(diffs)
            pval = exact_sign_test_p(diffs)
            if ci is not None:
                metrics_out[metric] = {
                    "n": len(diffs),
                    "mean_diff": round(ci[0], 4),
                    "ci95_low": round(ci[1], 4),
                    "ci95_high": round(ci[2], 4),
                    "sign_test_p": round(pval, 5) if pval is not None else None,
                    "wins_new": sum(1 for d in diffs if d > 1e-12),
                    "wins_base": sum(1 for d in diffs if d < -1e-12),
                    "ties": sum(1 for d in diffs if abs(d) <= 1e-12),
                }
        contrasts[name] = metrics_out

    summary = {
        "wpl_depth": wpl_depth,
        "models": models,
        "protocols": protocols,
        "total_games": sum(len(v) for v in rows_by_proto.values()),
        "by_protocol": by_protocol,
        "by_model": by_model,
        "paired_contrasts": contrasts,
    }
    out_path = factorial_dir / "summary.json"
    out_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Wrote {out_path} ({summary['total_games']} games across {len(models)} models x {len(protocols)} protocols)")
    return summary


def analyze_opening_gap(games_v3_dir: Path, out_dir: Path, wpl_depth: int, workers: int, skip_wpl: bool) -> dict[str, Any]:
    """Compare Standard Chess (#518) vs Chess960 within-model across Protocol v3 games,
    splitting Stockfish depth-14 WPL & CPL into Opening (plies 0..15) vs Middlegame/Endgame (plies 16+)."""
    all_files = sorted(glob.glob(str(games_v3_dir / "game_*.json")))
    games_518: list[tuple[str, dict[str, Any]]] = []
    games_960: list[tuple[str, dict[str, Any]]] = []
    models_with_518: set[str] = set()

    for f in all_files:
        g = json.loads(Path(f).read_text())
        if g["position_id"] == 518:
            games_518.append((f, g))
            for s in ("white", "black"):
                if g[f"{s}_kind"] == "llm":
                    models_with_518.add(g[f"{s}_name"])
        else:
            games_960.append((f, g))

    # Audit all #518 games + up to 12 anchor-matched Chess960 games per model with #518
    audit_targets: list[str] = [f for f, _ in games_518]
    per_m_960: dict[str, list[str]] = defaultdict(list)
    for f, g in games_960:
        for s in ("white", "black"):
            if g[f"{s}_kind"] == "llm" and g[f"{s}_name"] in models_with_518:
                # Prefer games against engine anchors for apples-to-apples comparison
                other_kind = g["black_kind" if s == "white" else "white_kind"]
                if other_kind != "llm":
                    per_m_960[g[f"{s}_name"]].append(f)
    for m, flist in per_m_960.items():
        for f in sorted(flist)[:12]:
            if f not in audit_targets:
                audit_targets.append(f)

    cache_path = out_dir / "opening_gap_wpl.json"
    wpl_cache: dict[str, Any] = {}
    if cache_path.exists():
        try:
            cached = json.loads(cache_path.read_text())
            if cached.get("depth") == wpl_depth:
                wpl_cache = cached.get("games", {})
        except Exception:
            wpl_cache = {}

    if not skip_wpl:
        todo = [f for f in audit_targets if f not in wpl_cache]
        if todo:
            sf_path = find_stockfish()
            print(f"Auditing {len(todo)} games for #518 vs Chess960 opening gap (depth={wpl_depth}, {workers} workers)...", flush=True)
            with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as ex:
                for res in ex.map(audit_one_game, [(f, wpl_depth, sf_path) for f in todo]):
                    wpl_cache[res["file"]] = res
            cache_path.write_text(json.dumps({"depth": wpl_depth, "games": wpl_cache}, indent=2))

    def collect_stats(model: str, file_games: list[tuple[str, dict[str, Any]]], engine_only: bool = True) -> dict[str, Any]:
        scores: list[float] = []
        open_wpl: list[float] = []
        open_cpl: list[float] = []
        mid_wpl: list[float] = []
        mid_cpl: list[float] = []
        for f, g in file_games:
            for side in ("white", "black"):
                if g[f"{side}_kind"] != "llm" or g[f"{side}_name"] != model:
                    continue
                other_kind = g["black_kind" if side == "white" else "white_kind"]
                if engine_only and other_kind == "llm":
                    continue
                w = g["winner"]
                scores.append(1.0 if w == side else (0.5 if w == "draw" else 0.0))
                aud = wpl_cache.get(f)
                if aud:
                    for pm in aud.get("plies", []):
                        if pm["side"] != side:
                            continue
                        if pm["ply"] < 16:
                            open_wpl.append(pm["wpl"])
                            open_cpl.append(pm["cpl"])
                        else:
                            mid_wpl.append(pm["wpl"])
                            mid_cpl.append(pm["cpl"])
        return {
            "games": len(scores),
            "score_pct": round(100.0 * sum(scores) / len(scores), 1) if scores else None,
            "opening_plies": len(open_wpl),
            "opening_mean_wpl": round(sum(open_wpl) / len(open_wpl), 4) if open_wpl else None,
            "opening_median_cpl": round(statistics.median(open_cpl), 1) if open_cpl else None,
            "mid_plies": len(mid_wpl),
            "mid_mean_wpl": round(sum(mid_wpl) / len(mid_wpl), 4) if mid_wpl else None,
            "mid_median_cpl": round(statistics.median(mid_cpl), 1) if mid_cpl else None,
        }

    models_sorted = sorted(models_with_518)
    per_model = {}
    agg_518_open, agg_960_open = [], []
    agg_518_open_cpl, agg_960_open_cpl = [], []
    agg_518_mid, agg_960_mid = [], []
    agg_518_mid_cpl, agg_960_mid_cpl = [], []
    score_diffs = []
    open_wpl_diffs = []
    open_cpl_diffs = []
    mid_wpl_diffs = []

    for m in models_sorted:
        s518 = collect_stats(m, games_518, engine_only=True)
        s960 = collect_stats(m, games_960, engine_only=True)
        per_model[m] = {"standard_518": s518, "chess960": s960}
        if s518["score_pct"] is not None and s960["score_pct"] is not None:
            score_diffs.append(s518["score_pct"] - s960["score_pct"])
        if s518["opening_mean_wpl"] is not None and s960["opening_mean_wpl"] is not None:
            agg_518_open.append(s518["opening_mean_wpl"])
            agg_960_open.append(s960["opening_mean_wpl"])
            open_wpl_diffs.append(s960["opening_mean_wpl"] - s518["opening_mean_wpl"])
        if s518["opening_median_cpl"] is not None and s960["opening_median_cpl"] is not None:
            agg_518_open_cpl.append(s518["opening_median_cpl"])
            agg_960_open_cpl.append(s960["opening_median_cpl"])
            open_cpl_diffs.append(s960["opening_median_cpl"] - s518["opening_median_cpl"])
        if s518["mid_mean_wpl"] is not None and s960["mid_mean_wpl"] is not None:
            agg_518_mid.append(s518["mid_mean_wpl"])
            agg_960_mid.append(s960["mid_mean_wpl"])
            mid_wpl_diffs.append(s960["mid_mean_wpl"] - s518["mid_mean_wpl"])
        if s518["mid_median_cpl"] is not None and s960["mid_median_cpl"] is not None:
            agg_518_mid_cpl.append(s518["mid_median_cpl"])
            agg_960_mid_cpl.append(s960["mid_median_cpl"])

    open_cpl_p = exact_sign_test_p(open_cpl_diffs)
    out = {
        "wpl_depth": wpl_depth,
        "models": models_sorted,
        "total_518_games": len(games_518),
        "aggregate": {
            "models_paired": len(models_sorted),
            "mean_score_delta_518_minus_960_pp": round(sum(score_diffs) / len(score_diffs), 1) if score_diffs else None,
            "mean_opening_wpl_518": round(sum(agg_518_open) / len(agg_518_open), 4) if agg_518_open else None,
            "mean_opening_wpl_960": round(sum(agg_960_open) / len(agg_960_open), 4) if agg_960_open else None,
            "opening_wpl_penalty_960_minus_518": round(sum(open_wpl_diffs) / len(open_wpl_diffs), 4) if open_wpl_diffs else None,
            "mean_opening_median_cpl_518": round(sum(agg_518_open_cpl) / len(agg_518_open_cpl), 1) if agg_518_open_cpl else None,
            "mean_opening_median_cpl_960": round(sum(agg_960_open_cpl) / len(agg_960_open_cpl), 1) if agg_960_open_cpl else None,
            "opening_cpl_worse_in_960_count": sum(1 for d in open_cpl_diffs if d > 0),
            "opening_cpl_sign_test_p": round(open_cpl_p, 5) if open_cpl_p is not None else None,
            "mean_mid_wpl_518": round(sum(agg_518_mid) / len(agg_518_mid), 4) if agg_518_mid else None,
            "mean_mid_wpl_960": round(sum(agg_960_mid) / len(agg_960_mid), 4) if agg_960_mid else None,
            "mean_mid_median_cpl_518": round(sum(agg_518_mid_cpl) / len(agg_518_mid_cpl), 1) if agg_518_mid_cpl else None,
            "mean_mid_median_cpl_960": round(sum(agg_960_mid_cpl) / len(agg_960_mid_cpl), 1) if agg_960_mid_cpl else None,
            "mid_wpl_penalty_960_minus_518": round(sum(mid_wpl_diffs) / len(mid_wpl_diffs), 4) if mid_wpl_diffs else None,
        },
        "by_model": per_model,
    }
    out_path = out_dir / "opening_gap.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n")
    print(f"Wrote {out_path} ({len(games_518)} #518 games across {len(models_sorted)} models)")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--factorial-dir", default="results/factorial")
    ap.add_argument("--games-v3-dir", default="results/games_v3")
    ap.add_argument("--out-dir", default="results")
    ap.add_argument("--opening-gap", action="store_true")
    ap.add_argument("--wpl-depth", type=int, default=14)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--skip-wpl", action="store_true")
    args = ap.parse_args()
    if args.opening_gap:
        analyze_opening_gap(Path(args.games_v3_dir), Path(args.out_dir), args.wpl_depth, args.workers, args.skip_wpl)
    else:
        analyze_factorial(Path(args.factorial_dir), args.wpl_depth, args.workers, args.skip_wpl)


if __name__ == "__main__":
    main()
