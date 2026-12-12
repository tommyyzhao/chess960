#!/usr/bin/env python3
"""Build compact leaderboard/traces_index.json from leaderboard/traces/*.json.

Format (v1):
  {
    "v": 1,
    "k": ["summary", "raw_cot"],
    "f": ["game_0_...json", ...],
    "t": [[fileIdx, ply, turn, kindIdx, reasoningTokens, thinkingText], ...]
  }

Grouping turns by fileIdx maximizes Brotli/Gzip LZ77 window locality (~796 KB Brotli
for all 2,712 full thinking turns across 66 games), enabling 1-3ms client-side search
and 0ms Game Replay trace hydration.
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TRACES_DIR = ROOT / "leaderboard" / "traces"
OUT_PATH = ROOT / "leaderboard" / "traces_index.json"


def build_index() -> dict:
    kinds: list[str] = ["summary", "raw_cot"]
    kind_to_idx: dict[str, int] = {k: i for i, k in enumerate(kinds)}
    files: list[str] = []
    turns: list[list] = []

    if TRACES_DIR.is_dir():
        for path in sorted(TRACES_DIR.glob("*.json")):
            try:
                doc = json.loads(path.read_text(encoding="utf-8"))
            except Exception:
                continue
            file_turns: list[list] = []
            for ply_rec in doc.get("plies") or []:
                ply_num = int(ply_rec.get("ply", 0))
                for t in ply_rec.get("turns") or []:
                    thinking = (t.get("thinking") or "").strip()
                    if not thinking:
                        continue
                    kind = str(t.get("thinking_kind") or "summary")
                    if kind not in kind_to_idx:
                        kind_to_idx[kind] = len(kinds)
                        kinds.append(kind)
                    file_turns.append(
                        [
                            len(files),
                            ply_num,
                            int(t.get("turn", 1)),
                            kind_to_idx[kind],
                            int(t.get("reasoning_tokens") or 0),
                            thinking,
                        ]
                    )
            if file_turns:
                files.append(path.name)
                turns.extend(file_turns)

    payload = {"v": 1, "k": kinds, "f": files, "t": turns}
    OUT_PATH.write_text(
        json.dumps(payload, ensure_ascii=False, separators=(",", ":")),
        encoding="utf-8",
    )
    return {
        "files": len(files),
        "turns": len(turns),
        "bytes": OUT_PATH.stat().st_size,
    }


if __name__ == "__main__":
    stats = build_index()
    print(
        f"Wrote {OUT_PATH.relative_to(ROOT)}: "
        f"{stats['files']} files, {stats['turns']} turns, {stats['bytes']:,} bytes"
    )
