"""Run the complete study contract against an in-memory fixed policy."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import run
import report
from pawn_mix import gain


class PhaseThree(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tasks = run.core()

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.roster = run.manifest("pair", self.tasks, run.now())
        run.save(self.root / "roster.json", self.roster)
        (self.root / "roster.sha256").write_text(
            run.sha(self.root / "roster.json") + "\n"
        )
        self.route = self.roster["routes"][0]

    def test_coverage_and_strict_parse(self):
        self.assertEqual(len(self.tasks), 1216)
        self.assertEqual(sum(t["stage"] == 0 for t, p in self.tasks), 960)
        self.assertEqual(run.parse('{"uci":"a1a8"}'), "a1a8")
        for s in ("e4", '{"uci":1}', '{"uci":"e2e4","note":"go"}', '{"uci":"e4"}'):
            self.assertIsNone(run.parse(s))
        with self.assertRaises(ValueError):
            run.payload("unknown", {})

    def test_meter(self):
        with self.assertRaises(ValueError):
            run.charge(self.route, {})
        self.roster["budget_micro_usd"] = 1
        with self.assertRaises(RuntimeError):
            run.Ledger(self.root, self.roster).reserve(self.route, "k")

    def test_pawn_mix_exact_permutation(self):
        # Keep one knight and all invalid responses fixed. The two possible
        # pawn assignments give summed scores 1.6 and 0.6 with equal weight.
        actions = dict.fromkeys(set(range(960)) - {518})
        actions.update({0: "e2e4", 1: "d2d4", 2: "g1f3"})
        rows = [
            {"moves": {"e2e4": [0, 0.9], "d2d4": [0, 0.2]}},
            {"moves": {"e2e4": [0, 0.4], "d2d4": [0, 0.7]}},
        ]
        self.assertAlmostEqual(gain(actions, rows), 0.5 / 959)
        actions[0] = "d2d4"
        self.assertAlmostEqual(gain(actions, rows), 0)
        actions.pop(1)
        with self.assertRaises(ValueError):
            gain(actions, rows)

    def test_unresolved_request_cannot_be_reissued(self):
        run.Ledger(self.root, self.roster).reserve(self.route, "k")
        with self.assertRaises(RuntimeError):
            run.Ledger(self.root, self.roster)
        with self.assertRaises(FileNotFoundError):
            report.report(self.root)

    @patch.object(run.pilot, "quota", return_value=None)
    @patch.object(run.pilot, "call", return_value={"model": "unlisted"})
    def test_no_fallback(self, request, quota):
        with self.assertRaises(ValueError):
            run.Ledger(self.root, self.roster).send(self.route, 0, self.tasks[0], None)
        request.assert_called_once()
        quota.assert_called_once_with("cc")

    @patch.object(run.pilot, "key", return_value="synthetic")
    @patch.object(run.pilot, "quota", return_value=None)
    def test_full_synthetic_roster_and_resume(self, quota, key):
        def fake(method, path, token, body=None):
            if method == "GET":
                return {"data": [{"id": r} for r in self.roster["routes"]]}
            return dict(
                model=body["model"],
                usage=dict(prompt_tokens=100, completion_tokens=10),
                choices=[
                    dict(message=dict(content='{"uci":"e2e4"}'), finish_reason="stop")
                ],
            )

        with patch.object(run.pilot, "call", side_effect=fake) as req:
            run.Ledger(self.root, self.roster).send(self.route, 0, self.tasks[0], None)
            run.collect(self.root, self.roster, self.tasks)
            self.assertEqual(req.call_count, 2433)
        data = report.report(self.root)
        for route in self.roster["routes"]:
            self.assertEqual(data[route]["primary"]["primary"], 0)
            self.assertEqual(data[route]["valid_triples"], 128)
            self.assertEqual(data[route]["disagreement"], 0)
        (self.root / (run.key_for(self.route, 0) + ".json")).write_text("{}")
        with self.assertRaises(ValueError):
            report.report(self.root)


if __name__ == "__main__":
    unittest.main()
