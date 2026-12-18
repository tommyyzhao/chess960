import json, unittest, tempfile
from pathlib import Path
from unittest.mock import patch
import chess
import analyze, audit, design, diagnostics, pilot
from design import OUT, WORK, digest


class StudyTests(unittest.TestCase):
    def test_holdout(self):
        s = design.split()
        self.assertEqual(s, analyze.read("split"))
        self.assertEqual(sorted(sum(s.values(), [])), list(range(960)))
        self.assertEqual(
            [len(s[k]) for k in ("development", "public", "confirmation")],
            [32, 128, 128],
        )
        self.assertTrue(design.HIST.issubset(s["development"]))
        self.assertEqual(s["control"], [518])

    def test_census(self):
        items = design.pilot() + design.census()
        full = {x["position"]: x for x in items if x["condition"] == "full"}
        self.assertEqual(len(full), 960)
        for x in items:
            original = full[x["position"]]
            self.assertEqual(sorted(x["legal"]), original["legal"])
            if x["condition"] == "reverse":
                self.assertEqual(x["legal"], original["legal"][::-1])
            if x["condition"] == "repeat":
                self.assertEqual(
                    {**x, "condition": "full", "id": original["id"]}, original
                )

    def test_reference(self):
        for depth in [10, 12]:
            data = analyze.read(f"reference-{depth}")
            self.assertEqual(len(data["rows"]), 960 if depth == 10 else 33)
            for r in data["rows"]:
                b = chess.Board.from_chess960_pos(r["position"])
                self.assertEqual(b.shredder_fen(), r["fen"])
                self.assertEqual(set(r["moves"]), {m.uci() for m in b.legal_moves})
                self.assertEqual(max(x[0] for x in r["moves"].values()), r["best_cp"])
                self.assertIn(r["sf1000"], r["moves"])
                self.assertIn(r["heuristic"], r["moves"])

    def test_pairs(self):
        trials = diagnostics.schedule()
        self.assertEqual(trials, analyze.read("schedule"))
        self.assertEqual(len(trials), 128)
        self.assertEqual(sum(x["stop_ply"] == 200 for x in trials), 48)
        for i in set(r["position"] for r in trials):
            rows = [r for r in trials if r["position"] == i]
            self.assertIn(i, design.split()["public"])
            self.assertEqual(len({r["stop_ply"] for r in rows}), 1)
            self.assertEqual(
                {(r["engine_elo"], r["side"]) for r in rows},
                {(e, s) for e in (900, 1200) for s in ("black", "white")},
            )

    def test_castling(self):
        cases = diagnostics.castling()
        self.assertEqual(cases, analyze.read("castling"))
        for row in cases:
            b = chess.Board(row["fen"], chess960=True)
            self.assertTrue(b.is_valid())
            self.assertEqual(
                chess.Move.from_uci(row["uci"]) in b.legal_moves, row["legal"]
            )

    def test_invalid_and_ties(self):
        r = dict(best_cp=30, moves={"x": [30, 0.55], "y": [30, 0.55], "z": [-80, 0.3]})
        self.assertEqual(analyze.metric(r, "x")["best"], 1)
        self.assertEqual(analyze.metric(r, "y")["loss"], 0)
        self.assertAlmostEqual(analyze.metric(r, "z")["loss"], 0.25)
        self.assertEqual(analyze.metric(r, None)["loss"], 1)

    def test_repeats_share_exact_prompts(self):
        original = analyze.read("census-plan")
        repeated = analyze.read("repeats-plan")
        self.assertEqual(len(repeated), 256)
        for i in design.split()["public"]:
            for rep in (1, 2):
                self.assertEqual(original[f"{i:03d}-full"], repeated[f"{i:03d}-r{rep}"])

    def test_deeper_comparisons_have_both_candidates(self):
        rows = analyze.read("forced")["rows"]
        self.assertEqual(len(rows), 954)
        actions = {(r["position"], r["move"]) for r in rows}
        for i, u in actions:
            self.assertIn((i, "e2e4"), actions)
            self.assertNotEqual(i, 518)

    def test_archive_alignment(self):
        ratings = analyze.read("rating-input")
        self.assertTrue(all(g[3] != 518 for g in ratings["games"]))
        self.assertEqual(sum(g[4] for g in ratings["games"]), 675)
        self.assertEqual(len(analyze.read("audit")["undocumented"]), 23)

    def test_matching(self):
        data = analyze.read("openings")["games"]
        keys = lambda name: {
            (x["model"], x["side"], x["opponent"]) for x in data if x["group"] == name
        }
        self.assertEqual(keys("standard"), keys("shuffled"))
        self.assertEqual(len(keys("standard")), 20)
        self.assertTrue(
            all(x["side"] == "black" for x in data if x["group"] == "external")
        )

    def test_routes_and_request_ids(self):
        self.assertEqual(pilot.ROUTES, {"cc": "claude-haiku-5-5", "cx": "gpt-6-luna"})
        with self.assertRaises(KeyError):
            pilot.payload("other", {})
        for name in ["pilot", "rules", "census", "repeats"]:
            requests = WORK / (name + "-requests.json")
            if not requests.exists():
                continue
            plan = analyze.read(name + "-plan")
            for r in json.loads(requests.read_text()):
                self.assertEqual(plan[r["id"]], digest(r["system"] + "\n" + r["user"]))
                if name == "rules":
                    self.assertNotIn("case-", r["user"])
                for provider in pilot.ROUTES:
                    packed = OUT / f"{name}-{provider}.jsonl"
                    if not packed.exists():
                        continue
                    if not hasattr(self, "hashes"):
                        self.hashes = {}
                    if packed not in self.hashes:
                        self.hashes[packed] = {
                            x["id"]: x["request"]
                            for x in analyze.decisions(name, provider)
                        }
                    self.assertEqual(
                        self.hashes[packed][r["id"]],
                        digest(json.dumps(pilot.payload(provider, r), sort_keys=True)),
                    )

    def test_empty_telemetry_stops(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(pilot, "HOME", Path(tmp)),
        ):
            with self.assertRaises(OSError):
                pilot.quota("cc")

    @unittest.skipUnless(
        (design.ROOT / "results/games_v3").exists(),
        "Raw archive only in full repository",
    )
    def test_replay_corruption(self):
        g = json.loads(
            next((design.ROOT / "results/games_v3").glob("game_*.json")).read_text()
        )
        g["final_fen"] = "corrupt"
        with self.assertRaises(ValueError):
            audit.check_game(g)
