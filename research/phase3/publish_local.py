"""Build local research deliverables from sealed results. No upload."""

import argparse
import csv
import json
from pathlib import Path
import shutil
import subprocess
import zipfile
import hashlib
from run import BASE
from pawn_mix import calculate
from check_replication import audit
from design import ROOT, WORK, save
import manuscript as m
from phase_tables import extend, pp, signed, interval

HERE = Path(__file__).resolve().parent
NAMES = {
    "cc/claude-sonnet-5-5": "Sonnet 5.5",
    "cc/claude-opus-5-5": "Opus 5.5",
    "cx/gpt-6.3-astra": "GPT-6.3 Astra",
    "cx/gpt-6.2-astra": "GPT-6.2 Astra",
}
ORDER = list(NAMES)


def load(path):
    return json.loads(path.read_text())


def display(x, fmt=signed):
    return fmt(x) if x is not None else "--"


def tables(stats, roster):
    census = []
    repeat = []
    for r in ORDER:
        v = stats[r]
        a, b = v["depth"]["10"], v["depth"]["12"]
        census.append(
            [
                NAMES[r],
                v["primary"]["invalid"],
                pp(a["loss"]),
                signed(a["excess_e4"]),
                display(a["legal_only_excess_e4"]),
                signed(b["excess_e4"]),
                signed(a["excess_ridge"]),
            ]
        )
        repeat.append(
            [
                NAMES[r],
                signed(v["primary"]["confirmation"]),
                signed(v["repeats"]["delta"]),
                interval(v["repeats"]["resampling_range"]),
                display(v["disagreement"], pp),
            ]
        )
    m.table(
        "replicate",
        "Replication across 959 shuffled starts. Invalid count, mean loss, excess over e4 at depth 10, paired legal-only excess, depth-12 excess and excess over the fitted policy. All differences in points. Positive means worse.",
        ["Endpoint", "Inv.", "Loss", "vs e4", "Legal", "D12", "Ridge"],
        census,
    )
    m.table(
        "repeat3",
        "Excess over e4 on 128 confirmation boards and the three-call average on 128 separate public boards. The range resamples public boards. Switch measures pairwise disagreement among valid triples in percent.",
        ["Endpoint", "Conf.", "Public", "95\\% range", "Switch"],
        repeat,
    )


def article(stats, roster, mix):
    m.BUILD = WORK / "phase3-paper"
    m.BUILD.mkdir(exist_ok=True, parents=True)
    m.tables()
    extend(m.write, m.table)
    m.checklist()
    tables(stats, roster)
    text = (m.BUILD / "study.tex").read_text()

    def replace(src, dest):
        nonlocal text
        if text.count(src) != 1:
            raise ValueError("Unexpected manuscript revision: " + src)
        text = text.replace(src, dest)

    replace(
        "We evaluate two low-cost model endpoints",
        "We first evaluate two low-cost model endpoints",
    )
    replace(
        "These measurements characterize specific model interfaces.",
        r"We then replicate the first-action test. "
        + finding(stats)
        + " These measurements characterize specific model interfaces.",
    )
    replace(
        "The study is exploratory.",
        "The initial study is exploratory. We fixed the replication scoring rule before querying four additional endpoints.",
    )
    replace(
        "The census covers initial White decisions from two endpoint configurations. The follow-up uses the same services.",
        "The opening study covers six dated services. The game, interface and castling studies cover only the two pilot endpoints.",
    )
    replace(
        r"\section{Limitations and conclusion}",
        r"""\section{Four-endpoint replication}
\input{phase3}
\section{Limitations and conclusion}""",
    )
    replace(
        r"\input{switches}",
        r"""\ifdefined\compactStudy
\else
\input{switches}
\fi""",
    )
    replace(
        r"\input{heatmap}",
        r"""\ifdefined\compactStudy
\else
\input{heatmap}
\fi""",
    )
    replace(
        r"\appendix",
        r"""\appendix
\section{Pilot choices and order effects}
\input{heatmap}
\input{switches}
The heatmap follows position numbering, without assuming adjacent IDs describe similar boards. The development comparisons use the same original answer for the intervention and repeat contrasts.
\clearpage""",
    )
    m.write("study", text)
    answers = (
        (m.BUILD / "answers.tex")
        .read_text()
        .replace(
            "the two measured endpoints and the observed archive",
            "six dated endpoints and the observed archive",
        )
    )
    m.write("answers", answers)
    inputs, outputs, over = [
        sum(v["usage"][key] for v in stats.values())
        for key in ("input", "output", "over512")
    ]
    gains = [pp(mix[r]["depth"]["10"]["gain"]) for r in ORDER]
    m.write(
        "phase3",
        r"""We locked the prompts, primary endpoint and analysis code locally before extending the first-action test. Each additional service received one request per start, then two identical repeats on each of the 128 public boards. No pilot response is reused for these services. All 3,840 initial responses preceded the 1,024 repeats. We retained failures, verified the returned route names and sealed the full collection before examining choices. The confirmation subset was reserved for new endpoints. It was already observed in the pilot.

Sonnet and Opus received a request for reasoning off. Both Astra services rejected that setting on four initial requests each. We recorded an amendment before any Astra completion, retained all ten completed Claude responses and requested low effort on Astra. The same board prompts, 512-token request limit, default sampling and scoring apply. This precludes an equal-compute comparison across providers.
\input{replicate}
\input{repeat3}
"""
        + f"""
The Astra services improved on both baselines at both depths. Their order reversed at depth 12. The confirmation subset and repeated boards favor both over e4. The repeated-board ranges resample observed triples and do not predict service drift. All four services played e4 on the orthodox start.

Could different pawn frequencies alone explain the gains? In a post hoc check we computed expected loss under uniform reassignment of each service's pawn moves across its own pawn boards. Other responses stayed fixed. Relative to that expectation, Sonnet, Opus, Astra 6.3 and Astra 6.2 reduced mean loss over 959 starts by {gains[0]}, {gains[1]}, {gains[2]} and {gains[3]} points. Both Astra services used only pawns. Reassignment erased their advantage over e4.

The gateway reported {inputs:,} input and {outputs:,} output tokens, with {over} completions above the requested limit. Actual effort and model weights remain unverified.""",
    )
    for name in ["ieee", "neurips"]:
        subprocess.run(["tectonic", name + ".tex"], check=True, cwd=m.BUILD)
        shutil.copy(m.BUILD / (name + ".pdf"), HERE / (name + ".pdf"))


def finding(stats):
    a, b = [pp(-stats[r]["primary"]["primary"]) for r in ORDER[2:]]
    return (
        f"At low effort, GPT-6.3 Astra and GPT-6.2 Astra reduced loss relative to e4 by {a} and {b} points. "
        "With reasoning requested off, Sonnet 5.5 and Opus 5.5 did not improve on e4."
    )


def export(root, stats, roster, receipt):
    save(HERE / "results.json", dict(verified=receipt, roster=roster, models=stats))
    control = {}
    actions = {r: {} for r in ORDER}
    with (HERE / "decisions.csv").open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(
            [
                "route",
                "requested_effort",
                "position",
                "item",
                "answer",
                "prompt_hash",
                "request_hash",
                "response_hash",
                "input_tokens",
                "output_tokens",
            ]
        )
        for r in ORDER:
            for path in sorted((root / r.replace("/", "__")).glob("*.json")):
                row = load(path)
                if row["id"] == "518-full":
                    control[r] = row["uci"] or "INVALID"
                elif row["stage"] == 0:
                    actions[r][int(row["id"][:3])] = row["uci"]
                w.writerow(
                    [
                        r,
                        roster["reasoning_effort"][r],
                        int(row["id"][:3]),
                        row["id"],
                        row["uci"] or "INVALID",
                        row["prompt"],
                        row["request"],
                        row["response_hash"],
                        row["usage"]["prompt_tokens"],
                        row["usage"]["completion_tokens"],
                    ]
                )
    if set(control.values()) != {"e2e4"} or len(control) != 4:
        raise ValueError("Orthodox description needs review")
    mix = calculate(ORDER, actions, stats)
    save(HERE / "exploratory.json", mix)
    lines = [
        "# Four-service Chess960 replication",
        "",
        finding(stats),
        "",
        "The baseline always plays e4. Loss is reported in Stockfish expected-score percentage points. Positive differences indicate more loss. Invalid first actions receive 100 points of loss. Each endpoint has one observation on all 959 shuffled starts. Position 518 is separate.",
        "",
        "| Service | Effort requested | Invalid | Mean loss | vs e4 | vs e4, valid only | vs e4, depth 12 | vs ridge |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in ORDER:
        x = stats[r]
        a = x["depth"]["10"]
        lines.append(
            f"| {NAMES[r]} | {roster['reasoning_effort'][r]} | {x['primary']['invalid']} | {pp(a['loss'])} | {signed(a['excess_e4'])} | {display(a['legal_only_excess_e4'])} | {signed(x['depth']['12']['excess_e4'])} | {signed(a['excess_ridge'])} |"
        )
    lines += [
        "",
        "On the orthodox start (#518), all four services played e4. These observations are excluded from the shuffled means.",
        "",
        "Both Astra services also improved on the fitted two-move policy. Their order reverses at depth 12. For Opus the gap to e4 shrinks from 0.59 to 0.28 points on the 956 valid positions.",
        "",
        "## Replication checks",
        "",
        "| Service | Confirmation vs e4 | Public vs e4 | Public 95% range | Valid triples | Disagreement |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for r in ORDER:
        x = stats[r]
        p = x["repeats"]
        lines.append(
            f"| {NAMES[r]} | {signed(x['primary']['confirmation'])} | {signed(p['delta'])} | {interval(p['resampling_range'])} | {x['valid_triples']} | {display(x['disagreement'], pp)}% |"
        )
    lines += [
        "",
        "The confirmation subset consists of 128 starts from the first pass. The separate public subset averages three responses per start and resamples 128 intact triples 5,000 times. The intervals describe these observed generations. They do not estimate future endpoint drift. The fitted comparator learns from engine scores and uses the back rank to choose e4 or d4.",
        "",
        "## Exploratory check of pawn choices",
        "",
        "Would the same pawn moves work equally well on other boards? After unsealing, we computed the exact expected loss from randomly reassigning each service’s pawn moves among the starts where it played a pawn. This preserves every move count and holds other responses fixed. All first pawn advances are legal on every start. The denominator stays at 959. A positive gain means the observed assignments did better.",
        "",
        "| Service | Pawn decisions | e4 count | Reassigned loss | Gain at depth 10 | Gain at depth 12 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for r in ORDER:
        x = mix[r]
        lines.append(
            f"| {NAMES[r]} | {x['pawn_count']} | {x['frequencies']['e2e4']} | {pp(x['depth']['10']['expected_loss'])} | {signed(x['depth']['10']['gain'])} | {signed(x['depth']['12']['gain'])} |"
        )
    lines += [
        "",
        "At depth 10, random reassignment puts both Astra services above the 3.90 points of loss from always playing e4. Both used exclusively pawn moves, so their overall move frequencies alone cannot explain the advantage. This comparison describes behavior and cannot identify internal reasoning. See the [exploratory estimates](exploratory.json).",
        "",
        "## Metering and provenance",
        "",
        "| Service | Input | Output | Above 512 | Reference USD |",
        "|---|---:|---:|---:|---:|",
    ]
    for r in ORDER:
        u = stats[r]["usage"]
        lines.append(
            f"| {NAMES[r]} | {u['input']:,} | {u['output']:,} | {u['over512']} | {u['micro_usd'] / 1e6:.3f} |"
        )
    lines += [
        "",
        f"Total reference usage was ${receipt['micro_usd'] / 1e6:.3f} out of the authorized $120 for {receipt['verified']:,} metered responses. These figures use the locked, undiscounted local rates. They are not invoices.",
        "",
        "The two Astra routes rejected reasoning off before returning any decisions. The [compatibility amendment](AMENDMENT-1.md) documents why these rows use low effort. Avoid attributing differences between providers to model strength alone. Services are dated aliases. This phase contains no new games, castling tests or interface probes.",
        "",
        "The [machine-readable results](results.json) include the original control, requested settings and scoring hashes. The [decision table](decisions.csv) contains parsed actions and hashes. All materials are local review candidates subject to the existing rights review.",
    ]
    (HERE / "RESULTS.md").write_text("\n".join(lines) + "\n")

    return mix


def pack(root):
    items = {}
    with zipfile.ZipFile(ROOT / "research/review.zip") as src:
        for path in src.namelist():
            items[path] = src.read(path)
    files = [
        HERE / name
        for name in [
            "README.md",
            "AMENDMENT-1.md",
            "RESULTS.md",
            "results.json",
            "exploratory.json",
            "pawn_mix.py",
            "decisions.csv",
            "report.py",
            "run.py",
            "check_replication.py",
            "publish_local.py",
            "test_run.py",
        ]
    ]
    files.extend(WORK / (s + "-requests.json") for s in ["pilot", "census", "repeats"])
    files.extend(
        root / name
        for name in [
            "roster.json",
            "roster.sha256",
            "usage.jsonl",
            "amendment.json",
            "sealed.json",
            "summary.json",
            "audit.json",
        ]
    )
    files.extend(
        root / "before-amendment" / name
        for name in [
            "roster.json",
            "roster.sha256",
            "usage.jsonl",
            "run.py",
            "report.py",
        ]
    )
    for route in ORDER:
        files.extend((root / route.replace("/", "__")).glob("*.json"))
    for f in files:
        raw = f.read_bytes()
        if any(
            s in raw
            for s in (
                b"/" + b"Users/",
                b"Bearer " + b"sk-",
                b"@" + b"gmail.com",
                b"api" + b'Key":',
            )
        ):
            raise ValueError(f.name)
        items[str(f.relative_to(ROOT))] = raw
    items["PHASE3SUMS"] = "".join(
        f"{hashlib.sha256(items[k]).hexdigest()}  {k}\n" for k in sorted(items)
    ).encode()
    temp = WORK / "phase3-review.tmp"
    with zipfile.ZipFile(temp, "w") as z:
        for k, v in sorted(items.items()):
            z.writestr(zipfile.ZipInfo(k), v, compress_type=zipfile.ZIP_DEFLATED)
    temp.replace(HERE / "review.zip")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument(
        "--paper-only",
        action="store_true",
        help="Rebuild both drafts from a review archive",
    )
    args = cli.parse_args()
    folder = BASE / "four"
    receipt = audit(folder)
    data = load(folder / "summary.json")
    roster = load(folder / "roster.json")
    mix = export(folder, data, roster, receipt)
    article(data, roster, mix)
    if not args.paper_only:
        pack(folder)
