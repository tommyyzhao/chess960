"""Generate text and results tables from the frozen follow-up records."""

from analyze import read

LABELS = {"cc": "Haiku", "cx": "Luna"}


def pp(x):
    return f"{x * 100:.2f}"


def signed(x):
    return f"{x * 100:+.2f}"


def interval(pair):
    return "[" + ", ".join(signed(v) for v in pair) + "]"


def extend(write, table):
    data = read("adaptation")
    ref = data["search"]
    checks = list(ref["forced"].items())
    checks.sort(key=lambda t: t[1]["depth"], reverse=True)
    policies = []
    for k, label in [
        ("e2e4", "Always e4"),
        ("d2d4", "Always d4"),
        ("ridge", "Board ridge"),
        ("cc", "Haiku"),
        ("cx", "Luna"),
        ("sf1000", "Stockfish 1k"),
        ("oracle", "Best of two"),
    ]:

        def loss(r):
            if k == "oracle":
                return r[k]
            if k in r["constant"]:
                return r["constant"][k]
            return r["policies"][k]["loss"]

        policies.append([label, *[pp(loss(ref[d])) for d in ("10", "12")]])
    table(
        "depth",
        "Same actions scored at two depths on 959 starts. Best of two is an oracle selecting the better of e4 and d4 separately at each depth.",
        ["Policy", "Depth 10", "Depth 12"],
        policies,
    )
    write(
        "robust",
        f"""Across the 959 shuffled boards, the sets of best centipawn moves intersect on {ref["best_overlap"]} boards at depths 10 and 12. Of the {len(ref["10"]["hard"])} boards where e4 loses at least 100 cp at depth 10, {len(ref["both_hard"])} remain above that threshold at depth 12. Exact agreement is sensitive to near ties and search depth.

The fitted policy uses e4 on {sum(r["move"] == "e2e4" for r in ref["folds"])} boards. Its average advantage over always playing e4 is {pp(ref["10"]["constant"]["e2e4"] - ref["10"]["policies"]["ridge"]["loss"])} points at depth 10 and {pp(ref["12"]["constant"]["e2e4"] - ref["12"]["policies"]["ridge"]["loss"])} at depth 12. At depth 12 it avoids e4 on {ref["12"]["policies"]["ridge"]["bad_e4"]["avoid"]} of {len(ref["12"]["hard"])} boards where e4 loses at least 100 cp. For a separate comparison we restrict fresh root searches to one candidate at a time on all shuffled starts. Mean gain over e4 is {pp(checks[0][1]["gain"])} points in Stockfish 19 at depth 16 and {pp(checks[1][1]["gain"])} in Fairy-Stockfish 14.0.1 with neural evaluation disabled at depth 12. These engines share ancestry. Their score scales need not agree.""",
    )
    panel = data["panel"]
    rows = []
    for k, name in [
        ("full", "Full"),
        ("repeat", "Repeat"),
        ("reverse", "Reverse"),
        ("shuffle", "Shuffle"),
        ("no_id", "Hide ID"),
        ("fen", "FEN"),
        ("board", "Diagram"),
        ("pieces", "Coordinates"),
        ("no_list", "No list"),
    ]:
        row = [name]
        for p in LABELS:
            v = panel[p]["arms"][k]
            row.extend(
                [
                    v["invalid"],
                    pp(v["loss"]),
                    "--"
                    if k in ("full", "repeat")
                    else signed(v["excess_switch"]["delta"]),
                ]
            )
        rows.append(row)
    table(
        "interfaces",
        "Public panel, 128 boards per row. For Haiku (H) and Luna (L), invalid count, loss and excess switching in percentage points relative to an identical repeat.",
        ["Input", "H inv.", "Loss", "Switch", "L inv.", "Loss", "Switch"],
        rows,
    )
    paired = []
    for p, name in LABELS.items():
        x = panel[p]["discrimination"]
        acc = x["all"]["accuracy"]
        paired.append(
            [
                name,
                pp(x["e4_better"]["accuracy"]["delta"]),
                pp(x["d4_better"]["accuracy"]["delta"]),
                pp(acc["delta"]),
                pp(x["all"]["both"]),
                pp(x["all"]["first"]),
            ]
        )
    table(
        "choices",
        r"Two candidates in both orders. Accuracy (\%) by preferred move and overall, both orders correct, and first-listed choice frequency.",
        ["Model", "e4", "d4", "All", "Both", "First"],
        paired,
    )
    cues = []
    for p, name in LABELS.items():
        x = panel[p]["discrimination"]
        ci = x["balanced_range"]
        cues.append(
            f"{name} scores {pp(x['all']['accuracy']['delta'])}\\% (range {pp(ci[0])}--{pp(ci[1])}\\%) with {x['all']['invalid']} invalid answers. Balanced accuracy on depth-consistent boards is {pp(x['stable_balanced'])}\\%."
        )
    write(
        "recognition",
        " ".join(cues)
        + f" The two depths agree on {x['consistent']['n']} of the 128 preferences.",
    )
    g = read("longitudinal")
    result = []
    descriptions = []
    for p, name in LABELS.items():
        r = g[p]
        for key, window in [("early", "1--4"), ("later", "5--8")]:
            v = r["windows"][key]
            result.append(
                [
                    name,
                    window,
                    pp(v["control"]),
                    pp(v["shuffled"]),
                    signed(v["delta"]),
                    interval(v["range95"]),
                ]
            )
        e, l = [r["windows"][k] for k in ["early", "later"]]
        counts = [
            str(v["counts"][j]["complete"])
            for v in [e, l]
            for j in ("shuffled", "control")
        ]
        outcomes = r["outcomes"]
        descriptions.append(
            f"{name} completed {counts[0]}/128 shuffled and {counts[1]}/16 control windows in moves 1--4, then {counts[2]}/128 and {counts[3]}/16 in moves 5--8. The early contrast is {signed(r['windows']['early_complete']['delta'])} points for complete windows and {signed(r['signed']['early']['delta'])} with signed score changes. The win/draw/loss record across 48 scheduled full games was {outcomes.get('win', 0)}/{outcomes.get('draw', 0)}/{outcomes.get('loss', 0)}."
        )
    table(
        "prospective",
        "Prospective loss in points for orthodox and shuffled starts. The difference subtracts orthodox from shuffled. Ranges resample starts and control repetitions.",
        ["Model", "Moves", "Orth.", "Shuf.", "Diff.", "95\\% range"],
        result,
    )
    descriptions.append(
        "Both early ranges include zero. The pilot cannot resolve a small average penalty. The 32 shuffled starts share just four orthodox observations per opponent and color. Adding shuffled starts alone leaves uncertainty from those shared controls."
    )
    write("completion", " ".join(descriptions))
    usage = [obj[p]["usage"] for obj in [panel, g] for p in LABELS]
    games = [g[p]["usage"] for p in LABELS]
    total = lambda key: sum(x[key] for x in usage)
    write(
        "accounting",
        f"""The follow-up panel used {sum(x["calls"] for x in usage[:2]):,} responses. Games used {sum(x["calls"] for x in games):,} responses including {sum(x["extra"] for x in games)} outside committed game turns after transport interruptions. Combined follow-up usage was {total("input"):,} input and {total("output"):,} output tokens. The gateway reported more than 512 completion tokens on {total("over512")} responses. This prevents a claim of equal realized compute. We retain those observations and do not infer billing from token totals.""",
    )
