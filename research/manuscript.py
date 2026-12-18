"""Build both anonymous drafts from the evidence bundle. No inference."""

import io
import shutil
import subprocess
import hashlib
import re
import urllib.request
import zipfile
from design import ROOT, WORK
from analyze import read, decisions

PAPER = ROOT / "research/paper"
BUILD = WORK / "tex"
STYLE = "https://media.neurips.cc/Conferences/NeurIPS2026/Formatting_Instructions_For_NeurIPS_2026.zip"
STYLE_HASH = "82473931e3ef710fcd3f4a8cd4119b9de32e56825f90f9e5a6d55f2d01b817d9"


def write(name, s):
    (BUILD / (name + ".tex")).write_text(s + "\n")


def table(name, caption, head, rows):
    body = "\n".join(" & ".join(map(str, row)) + r" \\" for row in [head] + rows)
    body = body.replace("\n", "\n\\midrule\n", 1)
    write(
        name,
        r"\begin{table}[tb]\centering\footnotesize\setlength{\tabcolsep}{3pt}"
        + "\n"
        + r"\caption{"
        + caption
        + r"}\label{tab:"
        + name
        + r"}\begin{tabular}{l"
        + "r" * (len(head) - 1)
        + r"}\toprule"
        + "\n"
        + body
        + "\n"
        + r"\bottomrule\end{tabular}\end{table}",
    )


def pct(v):
    return f"{100 * v:.1f}"


def tables():
    s = read("summary")
    models = [s["models"][k] for k in ["cc", "cx"]]
    a, b = models
    usage = [u for m in models for u in m["usage"].values()]
    macros = dict(
        numMoves=f"{s['first_moves']:,}",
        controlA=a["control_uci"],
        controlB=b["control_uci"],
        deltaHaiku=f"{-a['default_comparisons']['all']['gain_all'] * 100:+.2f}",
        deltaLuna=f"{-b['default_comparisons']['all']['gain_all'] * 100:+.2f}",
        agreement=round(33 * s["depth_check_best_agreement"]),
        inputCount=f"{sum(x['input'] for x in usage):,}",
        outputCount=f"{sum(x['output'] for x in usage):,}",
        eightShare=pct(s["sample_sensitivity"]["8"]["same_order"]) + r"\%",
        largeShare=pct(s["sample_sensitivity"]["128"]["same_order"]) + r"\%",
    )
    write(
        "numbers",
        "\n".join(
            "\\newcommand{\\" + k + "}{" + str(v) + "}" for k, v in macros.items()
        ),
    )
    rows = []
    for k, name in [
        ("uniform", "Uniform"),
        ("heuristic", "Heuristic"),
        ("sf1000", "Stockfish 1k"),
        ("d2d4", "Always d4"),
        ("e2e4", "Always e4"),
        ("cc", "Haiku"),
        ("cx", "Luna"),
    ]:
        r = s["baselines"][k] if k in s["baselines"] else s["models"][k]["shuffled"]
        rows.append(
            [
                name,
                pct(r["valid"]),
                f"{100 * r['loss']:.2f}",
                f"{100 * r['legal_loss']:.2f}",
                pct(r["near"]),
            ]
        )
    table(
        "policies",
        "All 959 shuffled starts. Loss in points, lower is better. Legal loss excludes invalid responses. Near means within 20 cp.",
        ["Policy", r"Valid \%", "Loss", "Legal loss", r"Near \%"],
        rows,
    )
    text = []
    for name, m in zip(["Haiku", "Luna"], models):
        d = m["default_comparisons"]
        r = d["all"]
        text.append(
            f"{name} played e4 on {r['e4']} starts. Of {r['departures']} legal alternatives, {r['improvements']} improved and {r['worse']} worsened the evaluation. Mean gain over e4 across all valid decisions was {100 * r['gain_valid']:+.2f} points."
        )
    write("departures", " ".join(text))
    rows = []
    for name, m in zip(["Haiku", "Luna"], models):
        r = m["repeated"]
        ci = r["loss_vs_e4"]["resampling_range"]
        rows.append(
            [
                name,
                r["n_valid"],
                pct(r["disagreement"]),
                f"{100 * r['loss_vs_e4']['delta']:+.2f}",
                f"[{ci[0] * 100:+.2f}, {ci[1] * 100:+.2f}]",
            ]
        )
    table(
        "repeated",
        "Three calls on each public start. Switch is the mean pairwise disagreement percentage among valid triples. Excess loss over e4 and resampling range use all 128 starts, in points.",
        ["Model", "Triples", "Switch", "Excess", "Range"],
        rows,
    )
    rows = []
    for name, m in zip(["Haiku", "Luna"], models):
        d = m["default_comparisons"]
        rows.append(
            [
                name,
                *[
                    f"{100 * d[k]['gain_valid']:+.2f}"
                    for k in ["hard", "hard_deep", "other", "other_deep"]
                ],
            ]
        )
    table(
        "stress",
        "Mean gain over e4 among valid responses on 43 selected starts and 43 other starts, by search depth. Positive favors the model.",
        ["Model", "Hard 10", "Hard 12", "Other 10", "Other 12"],
        rows,
    )
    lines = []
    for color, series, marker in [
        ("black", s["distance_control"], "square*"),
        ("blue!75!black", a["by_distance"], "*"),
        ("orange!90!black", b["by_distance"], "triangle*"),
    ]:
        coords = " ".join(
            f"({k},{100 * series[str(k)]['loss']:.4f})" for k in range(2, 9)
        )
        lines.append(
            rf"\draw[{color},thick] plot[mark={marker},mark size=1.4pt] coordinates {{{coords}}};"
        )
    write(
        "distance",
        r"""\begin{figure}[tb]\centering
\begin{tikzpicture}[x=.88cm,y=.29cm,font=\footnotesize]
\foreach \k in {0,2,4,6,8} {\node[anchor=east] at (1.9,\k) {\k};\draw[black!15] (2,\k)--(8,\k);}
\foreach \k in {2,3,4,5,6,7,8} {\node at (\k,-.6) {\k};}
\draw[black!50] (2,9)--(2,0)--(8,0);
"""
        + "\n".join(lines)
        + r"""
\node at (5,-1.9) {Files differing from orthodox chess};
\end{tikzpicture}
\caption{Mean loss in points by back-rank distance. Squares denote fixed e4, circles Haiku and triangles Luna. Bin sizes from left to right are 14, 27, 98, 188, 284, 253 and 95.}
\end{figure}""",
    )
    heatmap()

    rows = []
    for k, name in [
        ("reverse", "Reverse"),
        ("shuffle", "Shuffle"),
        ("no_id", "Hide ID"),
        ("fen", "FEN"),
        ("board", "Diagram"),
        ("pieces", "Coordinates"),
    ]:
        row = [name]
        for m in models:
            t = m["pilot"][k]
            row.append(f"{t['common_repeat_n']}")
            row.append(f"{pct(t['switch'])} / {pct(t['repeat_switch'])}")
        rows.append(row)
    table(
        "switches",
        r"Action changes (\%) after intervention / exact repeat, with common valid counts.",
        ["Intervention", "$n$", "Haiku", "$n$", "Luna"],
        rows,
    )
    rows = []
    for name, m in zip(["Haiku", "Luna"], models):
        t = m["rules"]
        rows.append(
            [
                name,
                *[pct(t["accuracy"][k]) for k in ("all", "True", "False")],
                pct(t["balanced"]),
                pct(t["both_correct"]),
            ]
        )
    table(
        "rules",
        r"Castling (\%). Recalls by ground truth, balanced accuracy and both members correct.",
        ["Model", "Overall", "Legal", "Illegal", "Balanced", "Pair"],
        rows,
    )
    table(
        "windows",
        "Historical loss by move window, in points. Last column counts configurations with higher loss on shuffled starts.",
        ["Moves", "Orthodox", "Shuffled", "Higher"],
        [
            [k, *map(pct, t["means"]), str(t["higher"]) + "/7"]
            for k, t in s["opening"].items()
            if k != "counts"
        ],
    )
    lines = []
    for j, n in enumerate([8, 32, 64, 128, 256]):
        t = s["sample_sensitivity"][str(n)]
        lo, hi = (x * 100 for x in t["range"])
        lines.append(
            rf"\node[anchor=east] at (-5.7,{-j}) {{{n}}};\draw[very thick,blue!65!black] ({lo},{-j}) -- ({hi},{-j});\fill ({100 * s['loss_gap_cc_minus_cx']:.4f},{-j}) circle (1.3pt);"
        )
    write(
        "sampling",
        r"""\begin{figure}[tb]\centering
\begin{tikzpicture}[x=0.32cm,y=0.4cm,font=\footnotesize]
\draw[dashed] (0,0.45)--(0,-4.45);
\foreach \k in {-5,0,5,10} {\node at (\k,-5) {\k};}
"""
        + "\n".join(lines)
        + r"""
\end{tikzpicture}
\caption{Paired Haiku minus Luna loss in points. Lines show the central 95\% of random subsets at each size. Dots mark the full result. Negative values favor Haiku.}
\end{figure}""",
    )
    for name in ("study", "ieee", "neurips", "transfer", "archive"):
        shutil.copy(PAPER / (name + ".tex"), BUILD)


def heatmap():
    refs = read("reference-10")["rows"]
    lines = [
        r"\begin{figure}[tb]\centering",
        r"\begin{tikzpicture}[x=.18cm,y=.12cm,font=\footnotesize]",
    ]
    for index, (route, label) in enumerate((("cc", "Haiku"), ("cx", "Luna"))):
        choices = {
            int(r["id"][:3]): r["uci"]
            for study in ("pilot", "census")
            for r in decisions(study, route)
            if r["id"].endswith("-full")
        }
        offset = -index * 30
        lines.append(rf"\node[anchor=west] at (0,{offset + 2}) {{{label}}};")
        lines.append(rf"\fill[black!7] (0,{offset}) rectangle (40,{offset - 24});")
        for i, r in enumerate(refs):
            if i == 518:
                continue
            u = choices[i]
            if u == "e2e4":
                continue
            if u not in r["moves"]:
                color = "black"
            else:
                gain = r["moves"][u][1] - r["moves"]["e2e4"][1]
                color = (
                    "blue!75!black"
                    if gain > 0
                    else "orange!90!black"
                    if gain < 0
                    else "gray"
                )
            lines.append(
                rf"\fill[{color}] ({i % 40},{offset - i // 40}) rectangle ++(1,-1);"
            )
    lines.extend(
        [
            r"\end{tikzpicture}",
            r"\caption{One cell per start in Scharnagl order, 40 per row. Pale cells denote e4 or the excluded standard start. Blue indicates an improvement, orange a loss, gray a tie and black an invalid response. Adjacency reflects the numbering scheme.}",
            r"\end{figure}",
        ]
    )
    write("heatmap", "\n".join(lines))


def checklist():
    style = WORK / "style.zip"
    if not style.exists():
        style.write_bytes(urllib.request.urlopen(STYLE, timeout=30).read())
    data = style.read_bytes()
    if hashlib.sha256(data).hexdigest() != STYLE_HASH:
        raise ValueError("NeurIPS template changed")
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        (BUILD / "neurips_2026.sty").write_bytes(z.read("neurips_2026.sty"))
        s = z.read("checklist.tex").decode()
    s = re.sub(
        "%%% BEGIN INSTRUCTIONS %%%.*?%%% END INSTRUCTIONS %%%", "", s, flags=re.S
    )
    answers = [
        (
            "Yes",
            "The abstract limits claims to the two measured endpoints and the observed archive.",
        ),
        (
            "Yes",
            "The final section discusses data selection, proxy evaluation, inference and generalization.",
        ),
        ("NA", "There is no new theoretical result."),
        (
            "Yes",
            "The design and supplied decision records permit recomputation. Fresh proprietary completions can differ.",
        ),
        (
            "Yes",
            "The supplementary package includes analysis code, reference values and decision records.",
        ),
        (
            "Yes",
            "The design specifies decoding requests, search budgets and sampling. The board-only ridge model uses grouped folds and a fixed penalty. No language model was trained.",
        ),
        (
            "Yes",
            "The study reports finite population estimates, repeat discordance and conditional resampling ranges. It makes no population significance claim.",
        ),
        (
            "No",
            "Compute settings and token totals are documented. Provider hardware and internal inference costs are unavailable.",
        ),
        (
            "No",
            "The draft requires author review of ethics and distribution permissions before submission.",
        ),
        (
            "Yes",
            "The discussion addresses benchmarking benefits and the risk of misleading comparisons with human ratings.",
        ),
        (
            "NA",
            "No weights, credentials, personal histories or dangerous capabilities are released.",
        ),
        (
            "No",
            "Sources and upstream licenses are documented. Final permission review for gateway-derived outputs remains outstanding.",
        ),
        (
            "Yes",
            "The protocol, dataset documentation and artifact instructions describe the new records and limitations.",
        ),
        (
            "NA",
            "This evaluation uses model decisions and game software without recruited participants.",
        ),
        ("NA", "There are no human participants in the study."),
        (
            "Yes",
            "The inference section and disclosure describe model use in evaluation and preparation.",
        ),
    ]
    for answer, why in answers:
        s = s.replace(
            r"\item[] Answer: \answerTODO{}",
            r"\item[] Answer: \answer" + answer + "{}",
            1,
        )
        s = s.replace(
            r"\item[] Justification: \justificationTODO{}",
            r"\item[] Justification: " + why,
            1,
        )
    if "justificationTODO" in s:
        raise ValueError("Checklist changed")
    write("answers", s)


if __name__ == "__main__":
    BUILD.mkdir(parents=True, exist_ok=True)
    tables()
    from phase_tables import extend

    extend(write, table)
    checklist()
    for name in ["ieee", "neurips"]:
        subprocess.run(["tectonic", name + ".tex"], cwd=BUILD, check=True)
        shutil.copy(BUILD / (name + ".pdf"), PAPER / (name + ".pdf"))
