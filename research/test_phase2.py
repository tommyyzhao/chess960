"""Negative controls and invariants for the extended study."""

from collections import Counter
import csv, json, unittest
import adaptation as a
import longitudinal as lg
import panel, pilot, replication, release, trials
from analyze import read, decisions
from design import split, WORK, OUT, digest
from reference import sha


class PhaseTwoTests(unittest.TestCase):
    def test_rotation_groups_and_label_isolation(self):
        base = read("reference-10")["rows"]
        before = a.fit(base)
        held = a.fold(base[0]["back_rank"])
        for r in base:
            rank = r["back_rank"]
            self.assertEqual(a.fold(rank), a.fold(rank[::-1]))
            if a.fold(rank) == held:
                r["moves"][a.E][0] += 100000
        after = a.fit(base)
        self.assertEqual(len(before), 959)
        self.assertTrue(
            all(
                before[i] == after[i]
                for i in a.IDS
                if a.fold(base[i]["back_rank"]) == held
            )
        )
        self.assertTrue(any(before[i] != after[i] for i in a.IDS))

    def test_entire_challenge_panel_held_out(self):
        rows = read("reference-10")["rows"]
        ids = panel.contrasts()
        before = a.fit(rows, ids)
        self.assertTrue(set(ids) <= set(before))
        for i in before:
            rows[i]["moves"][a.E][0] += 100000
        self.assertEqual(before, a.fit(rows, ids))
        observed = read("adaptation")["search"]
        self.assertEqual(observed["panel_holdout_n_train"], len(a.IDS) - len(before))
        self.assertEqual(
            observed["panel_holdout"]["all"]["accuracy"]["delta"],
            round(
                sum(before[i] == (a.E if j < 64 else a.D) for j, i in enumerate(ids))
                / 128,
                6,
            ),
        )

    def test_complete_action_map(self):
        refs = read("depth12")["rows"]
        original = read("reference-10")["rows"]
        self.assertEqual(len(refs), 960)
        self.assertEqual(sum(len(r["moves"]) for r in refs), 18882)
        for i, r in enumerate(refs):
            self.assertEqual(r["position"], i)
            self.assertEqual(r["fen"], original[i]["fen"])
            self.assertEqual(set(r["moves"]), set(original[i]["moves"]))
            self.assertEqual(r["best_cp"], max(v[0] for v in r["moves"].values()))
            self.assertTrue(all(0 <= v[1] <= 1 for v in r["moves"].values()))
        for row in read("stress")["rows"]:
            self.assertEqual(row["moves"], refs[row["position"]]["moves"])

    def test_balanced_choice_panel(self):
        rows = read("reference-10")["rows"]
        ids = panel.contrasts()
        self.assertEqual(len(set(ids)), 128)
        self.assertFalse(
            set(ids) & set(split()["confirmation"] + split()["development"] + [518])
        )
        for j, i in enumerate(ids):
            gap = rows[i]["moves"][a.E][0] - rows[i]["moves"][a.D][0]
            self.assertGreaterEqual(gap * (1 if j < 64 else -1), 30)
        constant = {(i, k): a.E for i in ids for k in ("ed", "de")}
        result = a.discriminate(constant, rows, rows)
        self.assertEqual(result["all"]["accuracy"]["delta"], 0.5)
        self.assertEqual(result["all"]["both"], 0.5)
        self.assertEqual(result["d4_better"]["both"], 0)
        constant[ids[0], "ed"] = "a2a4"
        result = a.discriminate(constant, rows, rows)
        self.assertEqual(result["all"]["invalid"], 1)
        self.assertEqual(result["all"]["valid_pairs"], 127)

    def test_panel_hashes(self):
        plan = read("panel-plan")
        self.assertEqual(len(plan), 1408)
        self.assertEqual(set(plan), {x["id"] for x in panel.items()})
        for i in split()["public"]:
            key = f"{i:03d}-full"
            self.assertEqual(plan[key], plan[f"{i:03d}-repeat"])
            self.assertEqual(plan[key], read("census-plan")[key])
        raw = WORK / "panel-requests.json"
        for p in pilot.ROUTES:
            rows = {r["id"]: r for r in decisions("panel", p)}
            if raw.exists():
                for r in json.loads(raw.read_text()):
                    self.assertEqual(
                        plan[r["id"]], digest(r["system"] + "\n" + r["user"])
                    )
                    self.assertEqual(
                        rows[r["id"]]["request"],
                        digest(json.dumps(pilot.payload(p, r), sort_keys=True)),
                    )

    def test_pinned_route(self):
        body = pilot.payload("cx", dict(system="s", user="u"))
        trials.check_body("cx", body)
        for override in [
            dict(model="unapproved"),
            dict(reasoning_effort="high"),
            dict(max_tokens=8192),
            dict(stream=True),
            dict(fallback="anything"),
        ]:
            with self.assertRaises(ValueError):
                trials.check_body("cx", dict(body, **override))

    def test_schedule_and_game_identity(self):
        plan = trials.plan()
        self.assertEqual(plan, read("trial-plan"))
        self.assertEqual(len(plan), 144)
        self.assertEqual(
            Counter((t["side"], t["engine_elo"]) for t in plan[128:]),
            Counter({k: 4 for k in lg.CELLS}),
        )
        trials_data = read("trials")
        self.assertEqual(
            trials_data["settings"]["trial-plan.json"], sha(OUT / "trial-plan.json")
        )
        self.assertEqual(len(trials_data["games"]), 288)
        for p in pilot.ROUTES:
            rows = [r for r in trials_data["games"] if r["provider"] == p]
            self.assertEqual([r["index"] for r in rows], list(range(144)))
            self.assertEqual(sum(r["stop_ply"] == 200 for r in rows), 48)
            for row in rows:
                self.assertFalse({"dialog", "thinking", "raw_output"} & row.keys())
                self.assertTrue(
                    all(
                        x["resolved"] in (trials.route(p), pilot.ROUTES[p])
                        for x in row["attempts"]
                    )
                )

    def test_bad_endpoints(self):
        r = next(r for r in read("trials")["games"] if r["reason"] == "censored")
        for patch in [
            dict(winner="draw"),
            dict(moves=r["moves"][:-1]),
            dict(stop_ply=200),
            dict(moves=["a1a8"]),
            dict(reason="checkmate"),
        ]:
            with self.assertRaises(ValueError):
                lg.replay(dict(r, **patch))

    def test_control_resampled_once_per_draw(self):
        def row(i, v):
            return dict(position=i, side="white", engine_elo=900, decisions=[(0, v)])

        control = [row(518, x) for x in (0, 0, 1, 1)]
        one = lg.window(control + [row(0, 0.3)], 0, 8)
        many = lg.window(control + [row(i, 0.3) for i in range(32)], 0, 8)
        self.assertEqual(one["range95"], many["range95"])
        self.assertAlmostEqual(many["delta"], -0.2)
        self.assertEqual(lg.window(control + [row(0, 0.3)], 0, 8, True)["starts"], 0)

    def test_no_per_move_weighting(self):
        rows = [
            dict(
                position=i,
                side="white",
                engine_elo=900,
                decisions=[(2 * j, v) for j in range(n)],
            )
            for i, n, v in [(518, 4, 0.2), (0, 4, 0.8), (1, 1, 0)]
        ]
        self.assertAlmostEqual(lg.window(rows, 0, 8)["delta"], 0.2)
        self.assertAlmostEqual(lg.window(rows, 0, 8, True)["delta"], 0.6)

    def test_replication_scoring(self):
        plan = read("replication")
        self.assertEqual(len(plan["requests"]), 2672)
        self.assertEqual(
            sum(r["batch"] in plan["core_batches"] for r in plan["requests"]), 1216
        )
        refs = read("reference-10")["rows"]
        constant = {i: a.E for i in range(960)}
        self.assertEqual(replication.score(constant, refs)["primary"], 0)
        constant[518] = None
        self.assertEqual(replication.score(constant, refs)["primary"], 0)
        del constant[123]
        with self.assertRaises(ValueError):
            replication.score(constant, refs)

    def test_dataset_files(self):
        meta = json.loads((release.DATA / "croissant.json").read_text())
        self.assertTrue(meta["rai:hasSyntheticData"])
        expected = {"actions": 18882, "choices": 5684, "rules": 608, "games": 288}
        self.assertEqual({r["name"] for r in meta["recordSet"]}, set(expected))
        for f, rs in zip(meta["distribution"], meta["recordSet"], strict=True):
            path = release.DATA / f["contentUrl"]
            self.assertEqual(sha(path), f["sha256"])
            with path.open() as raw:
                rows = csv.DictReader(raw)
                self.assertEqual(rows.fieldnames, [r["name"] for r in rs["field"]])
                self.assertEqual(sum(1 for _ in rows), expected[rs["name"]])
