#!/usr/bin/env python3
"""Turn .baml/btel into a compressed archive of every HTTP call, then delete it.

Usage (repo root, no BAML run active): python3 scripts/compact_recordings.py OUTDIR
Keeps request/response bodies; drops function-level spans. Deletes only if counts match.
"""
import datetime as dt, json, pathlib, shutil, subprocess, sys

FMT = "%Y-%m-%dT%H:%M:%S"


def query(sql):
    r = subprocess.run(
        ["baml", "local", "recordings", "query", sql, "--output-format", "jsonl",
         "--max-rows", "1000000", "--max-wall", "3000s"],
        capture_output=True, check=True,
    )
    return r.stdout.splitlines(True), b"truncated" in r.stderr


def export(out, a, b):
    lines, truncated = query(
        "select span_id, process_id, start_time, duration, status, span_name, "
        "input_args['request']['body'] as body, network_event_values as ev, error_value "
        "from spans where span_type='network_span' "
        f"and start_time >= '{a:{FMT}}' and start_time < '{b:{FMT}}'"
    )
    if truncated:  # the CLI cuts large results: split the window
        m = (a + (b - a) / 2).replace(microsecond=0)
        if not a < m < b:
            sys.exit(f"cannot split window at {a}; nothing deleted")
        return export(out, a, m) + export(out, m, b)
    rows = [l for l in lines if l.startswith(b'{"span_id"')]
    if rows:
        path = out / f"http-{a:%Y%m%dT%H%M%S}.jsonl.zst"
        subprocess.run(["zstd", "-q", "-12", "--long=27", "-o", path], input=b"".join(rows), check=True)
        subprocess.run(["zstd", "-q", "-t", "--long=27", path], check=True)
    return len(rows)


def main():
    store = pathlib.Path(".baml/btel")
    out = pathlib.Path(sys.argv[1])
    if not store.is_dir():
        sys.exit("no .baml/btel here")
    if any(subprocess.run(["pgrep", "-x", n], capture_output=True).returncode == 0 for n in ("baml", "baml-cli")):
        sys.exit("BAML is running; try again later")
    out.mkdir(parents=True)  # refuses to mix with an earlier export
    first = json.loads(query(
        "select count(*) n, min(start_time) a, max(start_time) b from spans where span_type='network_span'"
    )[0][0])
    saved = 0
    if first["n"]:
        a, b = (dt.datetime.strptime(first[k][:19], FMT) for k in ("a", "b"))
        saved = export(out, a, b + dt.timedelta(seconds=1))
    if saved != first["n"]:
        sys.exit(f"exported {saved} of {first['n']}; nothing deleted")
    shutil.rmtree(store)
    print(f"saved {saved} HTTP calls to {out}; deleted {store}")


main()
