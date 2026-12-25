import datetime as dt, json, unittest, tempfile, threading
from unittest.mock import patch
from pathlib import Path
import arena as a


def fake(method, path, token, body):
    return dict(
        id="test",
        object="chat.completion",
        created=0,
        model=body["model"],
        usage=dict(prompt_tokens=2123, completion_tokens=12, total_tokens=2135),
        choices=[
            dict(
                index=0,
                finish_reason="stop",
                message=dict(role="assistant", content='{"uci":"a1a8"}'),
            )
        ],
    )


class TestArena(unittest.TestCase):
    def test_budget(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(a, "quota"),
            patch.object(a, "call", side_effect=fake) as call,
            patch.object(a, "RAW", Path(tmp) / "raw"),
            patch.object(a, "CAP", 74_750_000),
        ):
            p = Path(tmp) / "ledger"
            meter = a.Ledger(p)
            r = a.NAMES[0]
            meter.post(0, r, dict(model=r), "")
            self.assertTrue((a.RAW / "1.json").exists())
            self.assertEqual(a.Ledger(p).spent, 123 * 4 + 12 * 20)
            meter.spent = a.CAP - 100
            with self.assertRaises(RuntimeError):
                meter.post(0, r, dict(model=r), "")
            self.assertEqual(call.call_count, 1)
            meter.log("post", id=2)
            with self.assertRaises(RuntimeError):
                a.Ledger(p)

    def test_plan(self):
        for stage, n in [(1, 20)]:
            self.assertEqual(a.first(stage + 1), a.first(stage) + n)
            rows = a.fixtures(stage)
            self.assertEqual(len(rows), n)
            for x, y in zip(rows[::2], rows[1::2]):
                self.assertEqual(
                    x, dict(position=y["position"], white=y["black"], black=y["white"])
                )
                self.assertNotEqual(x["position"], 518)

    def test_guard(self):
        f = a.fixtures(1)[0]
        for data in (
            {"model": a.NAMES[3]},
            {"max_tokens": 512},
            {"reasoning_effort": "none"},
            {"temperature": 0},
            {"tools": []},
            {"stream": True},
        ):
            body = dict(
                model=f["white"], max_tokens=32768, stream=False, reasoning_effort="low"
            )
            self.assertEqual(a.validate(f, body), f["white"])
            with self.assertRaises(ValueError):
                a.validate(f, body | data)

    def test_tokens(self):
        # Shapes recorded 13 Dec 2026.
        gaip = dict(prompt_tokens=5523, completion_tokens=5,
                    completion_tokens_details=dict(reasoning_tokens=3405))
        self.assertEqual(a.tokens("gaip/gemini-4-hydrogen", gaip),
                         dict(prompt_tokens=118, completion_tokens=3410))
        self.assertEqual(a.tokens("cc/claude-opus-5-5", dict(prompt_tokens=2069, completion_tokens=94)),
                         dict(prompt_tokens=69, completion_tokens=94))
        with self.assertRaises(ValueError):
            a.tokens("cc/claude-opus-5-5", dict(prompt_tokens=69, completion_tokens=94))

    def test_quota(self):
        ok = dict(provider="claude", quotas={"5h": dict(used=10, total=100)})
        full = dict(provider="claude", quotas={"5h": dict(used=100, total=100)})
        for plans, passes in [([ok], 1), ([ok, full], 0), ([ok, ok | dict(quotas={})], 0), ([], 0)]:
            with tempfile.TemporaryDirectory() as t, patch.object(a.pilot, "HOME", Path(t)):
                (Path(t) / "plan-quota").mkdir()
                (Path(t) / "plan-quota/quota.jsonl").write_text(
                    json.dumps(dict(utc=dt.datetime.now(dt.UTC).isoformat(), plans=plans)) + "\n"
                )
                if passes:
                    a.quota("cc")
                else:
                    with self.assertRaises(RuntimeError):
                        a.quota("cc")

    def test_assemble(self):
        sse = [
            b'data: {"model":"m","choices":[{"delta":{"content":"{\\"uci\\":"}}]}\n',
            b": keepalive\n",
            b'data: {"choices":[{"delta":{"content":"\\"a1a8\\"}"},"finish_reason":"stop"}]}\n',
            b'data: {"choices":[],"usage":{"prompt_tokens":5,"completion_tokens":7}}\n',
            b"data: [DONE]\n",
        ]
        r = a.assemble(sse)
        self.assertEqual(r["model"], "m")
        self.assertEqual(r["usage"], dict(prompt_tokens=5, completion_tokens=7))
        self.assertEqual(r["choices"][0]["finish_reason"], "stop")
        self.assertEqual(r["choices"][0]["message"]["content"], '{"uci":"a1a8"}')

    def test_baml(self):
        with (
            tempfile.TemporaryDirectory() as t,
            patch.object(a, "call", side_effect=fake),
            patch.object(a, "quota"),
            patch.object(a, "RAW", Path(t) / "raw"),
            patch.object(a, "CAP", 74_750_000),
        ):
            s = a.ThreadingHTTPServer(("127.0.0.1", 0), a.Guard)
            s.jobs = {}
            s.token = "test"
            s.ledger = a.Ledger(Path(t) / "ledger")
            threading.Thread(target=s.serve_forever, daemon=True).start()
            try:
                for idx, f in enumerate(
                    [a.fixtures(1)[i] for i in (0, 1, 10)], start=999000
                ):
                    p = a.BASE / f"{idx}.fixture"
                    if any(p.parent.glob(f"{idx}.*")):
                        raise RuntimeError("test path in use")
                    a.save(p, f)
                    try:
                        a.play(s, idx, f)
                        g = a.read(p.with_suffix(".json"))
                        self.assertEqual(g["forfeited_by"], "white")
                        self.assertEqual(g[g["forfeited_by"] + "_dialog_turns"], 3)
                    finally:
                        for x in p.parent.glob(f"{idx}.*"):
                            x.unlink()
            finally:
                s.shutdown()
                s.server_close()


if __name__ == "__main__":
    unittest.main()
