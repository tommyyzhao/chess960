"""All-action depth-12 census. Retain original development-only reference separately."""

import concurrent.futures, json, shutil
import reference as ref
from design import OUT, WORK, save, digest


def main():
    binary = shutil.which("stockfish")
    source = json.loads((OUT / "reference-12.json").read_text())
    if source["binary_sha256"] != ref.sha(binary) or source["method"] != ref.sha(
        ref.__file__
    ):
        raise ValueError("Reference configuration changed")
    ident = {k: v for k, v in source.items() if k not in ("engine", "depth", "rows")}
    base = WORK / "reference" / digest(json.dumps(ident, sort_keys=True))

    def one(i):
        path = base / f"{i}-12.json"
        if not path.exists():
            save(path, ref.reference(i, 12))
        return json.loads(path.read_text())

    try:
        with concurrent.futures.ThreadPoolExecutor(
            4, initializer=ref.configure, initargs=[binary]
        ) as pool:
            rows = list(pool.map(one, range(960)))
        for r in source["rows"]:
            if r != rows[r["position"]]:
                raise ValueError("Development reference drift")
        save(OUT / "depth12.json", dict(source, rows=rows))
    finally:
        for engine in ref.ENGINES:
            engine.quit()


if __name__ == "__main__":
    main()
