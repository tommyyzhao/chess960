"""Post hoc depth check on all >=100 cp e4 errors and equally many other starts."""

from concurrent.futures import ThreadPoolExecutor
import json, shutil
from design import OUT, WORK, save, digest
import reference as ref


def main():
    data = json.loads((OUT / "reference-10.json").read_text())
    hard = [
        r["position"]
        for r in data["rows"]
        if r["position"] != 518 and r["best_cp"] - r["moves"]["e2e4"][0] >= 100
    ]
    other = sorted(
        set(range(960)) - set(hard) - {518}, key=lambda i: digest(f"stress:{i}")
    )[: len(hard)]
    path = shutil.which("stockfish")
    meta = dict(engine=ref.sha(path), method=ref.sha(ref.__file__), depth=12)

    def compute(i):
        dest = WORK / "stress" / digest(json.dumps(meta, sort_keys=True)) / f"{i}.json"
        if not dest.exists():
            save(dest, ref.reference(i, 12))
        return json.loads(dest.read_text())

    try:
        with ThreadPoolExecutor(3, initializer=ref.configure, initargs=[path]) as ex:
            rows = list(ex.map(compute, hard + other))
        save(OUT / "stress.json", dict(**meta, hard=hard, other=other, rows=rows))
    finally:
        for e in ref.ENGINES:
            e.quit()


if __name__ == "__main__":
    main()
