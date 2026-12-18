"""Assemble a review-only supplement from an explicit allowlist. Never publish it."""

import zipfile
from design import ROOT, OUT
from reference import sha


def build():
    base = ROOT / "research"
    files = [
        base / name
        for name in (
            "README.md",
            "DATACARD.md",
            "RIGHTS.md",
            "RELEASE.md",
            "REPLICATION.md",
            "REVIEW.md",
            "PROTOCOL.md",
            "LLM-CHESS-LICENSE",
            "requirements.txt",
        )
    ]
    files += [f for f in base.glob("*.py") if f.name != "package.py"] + list(
        (base / "paper").glob("*.tex")
    )
    files += list(OUT.glob("*.json")) + list(OUT.glob("*.jsonl"))
    files += [ROOT / "baml.toml", ROOT / "bridge/chess_bridge.py"]
    files += [
        p
        for folder in ("ns_agents", "ns_game", "ns_eval", "ns_research")
        for p in (ROOT / "baml_src" / folder).glob("*.baml")
    ]
    files += [
        base / "dataset" / name
        for name in (
            "actions.csv",
            "rules.csv",
            "choices.csv",
            "games.csv",
            "croissant.json",
            "README.md",
            "RIGHTS.md",
        )
    ]
    manifest = base / "SHA256SUMS"
    manifest.write_text(
        "".join(f"{sha(f)}  {f.relative_to(ROOT)}\n" for f in sorted(files))
    )
    temp = base / "work" / "review.tmp"
    temp.parent.mkdir(exist_ok=True)
    with zipfile.ZipFile(temp, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for f in sorted(files + [manifest]):
            raw = f.read_bytes()
            if any(
                s in raw
                for s in [b"/Users/", b"Bearer sk-", b"tommyyzhao", b"@gmail.com"]
            ):
                raise ValueError("Review identity or credential marker in " + f.name)
            info = zipfile.ZipInfo(str(f.relative_to(ROOT)))
            info.compress_type = zipfile.ZIP_DEFLATED
            z.writestr(info, raw)
    temp.replace(base / "review.zip")


if __name__ == "__main__":
    build()
