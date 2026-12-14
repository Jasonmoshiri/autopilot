import contextlib
import io
import json
import os
import tempfile
import unittest
from html.parser import HTMLParser
from pathlib import Path

from autopilot.cases import DataError, load
from autopilot.cli import main

SAMPLE = Path(__file__).resolve().parent.parent / "samples" / "support-desk.csv"


def run(*args):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = main(list(args))
    return code, out.getvalue(), err.getvalue()


class Loading(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.path = Path(self.dir.name)

    def tearDown(self):
        self.dir.cleanup()

    def write(self, name, text):
        p = self.path / name
        p.write_text(text, encoding="utf-8")
        return p

    def test_common_names_and_comparison(self):
        p = self.write("a.csv", "Ticket_ID,Prediction,Label,Score\n1,refund,Refund,0.9\n2,refund,cancel,0.8\n")
        data = load(p)
        self.assertEqual([c.correct for c in data.cases], [True, False])
        self.assertEqual(data.cases[0].id, "1")
        self.assertTrue(any("comparing" in n for n in data.notes))

    def test_percentages(self):
        p = self.write("b.csv", "confidence,correct\n95,1\n80%,0\n0.5%,1\n")
        data = load(p)
        self.assertEqual([round(c.confidence, 4) for c in data.cases], [0.95, 0.8, 0.005])

    def test_json_lines_and_arrays(self):
        p = self.write("c.jsonl", '{"conf": 0.9, "ok": true}\n\n{"conf": 0.7, "ok": false}\n')
        data = load(p, correct="ok")
        self.assertEqual(len(data.cases), 2)
        q = self.write("d.json", json.dumps({"cases": [{"confidence": 0.9, "correct": "yes"}]}))
        self.assertTrue(load(q).cases[0].correct)

    def test_errors_name_the_row(self):
        bad = [
            ("e.csv", "confidence,correct\n0.9,1\nhigh,1\n", "case 2"),
            ("f.csv", "confidence,correct\n0.9,maybe\n", "right or wrong"),
            ("g.csv", "confidence\n0.9\n", "can't tell"),
            ("h.csv", "correct\n1\n", "no confidence column"),
            ("i.csv", "confidence,correct\n150,1\n", "between 0 and 1"),
            ("j.jsonl", '{"confidence": 0.9}\nnot json\n', "line 2"),
        ]
        for name, text, needle in bad:
            with self.subTest(name=name):
                with self.assertRaises(DataError) as e:
                    load(self.write(name, text))
                self.assertIn(needle, str(e.exception))


class CommandLine(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.old = os.getcwd()
        os.chdir(self.dir.name)

    def tearDown(self):
        os.chdir(self.old)
        self.dir.cleanup()

    def test_sample_plan_route_monitor(self):
        code, out, _ = run("sample", "--cases", "4000", "--seed", "3", "--out", "desk.csv")
        self.assertEqual(code, 0)
        code, out, _ = run("plan", "desk.csv", "--target", "5%", "--segment", "queue", "--splits", "30",
                           "--json", "plan.json", "--per-day", "300")
        self.assertEqual(code, 0, out)
        self.assertIn("handle", out)
        plan = json.loads(Path("plan.json").read_text(encoding="utf-8"))
        self.assertGreater(plan["past"]["automated"], 0)
        self.assertEqual(plan["validation"]["splits"], 30)

        html = Path("rollout.html").read_text(encoding="utf-8")
        self.assertNotIn("NaN", html)
        self.assertIn("<svg", html)
        HTMLParser().feed(html)
        embedded = html.split('id="plan">', 1)[1].split("</script>", 1)[0]
        self.assertEqual(json.loads(embedded)["source"], "desk.csv")
        md = Path("rollout.md").read_text(encoding="utf-8")
        self.assertIn("## Why not just trust the confidence?", md)
        self.assertIn("Warning", md)  # one shared cut-off lets the fraud queue run over the target

        Path("new.csv").write_text("id,queue,confidence\nn1,cards,0.999\nn2,cards,0.6\n", encoding="utf-8")
        code, _, err = run("route", "policy.json", "new.csv", "--out", "routed.csv")
        self.assertEqual(code, 0)
        routed = Path("routed.csv").read_text(encoding="utf-8").splitlines()
        self.assertEqual(routed[1].split(",")[1], "auto")
        self.assertEqual(routed[2].split(",")[1], "person")

        Path("good.csv").write_text("correct\n" + "1\n" * 300, encoding="utf-8")
        code, out, _ = run("monitor", "policy.json", "good.csv")
        self.assertEqual(code, 0)
        self.assertIn("no sign", out)
        Path("bad.csv").write_text("correct\n" + "1\n0\n0\n1\n" * 100, encoding="utf-8")
        code, out, _ = run("monitor", "policy.json", "bad.csv")
        self.assertEqual(code, 2)
        self.assertIn("ALARM", out)

    def test_per_segment_and_overall(self):
        run("sample", "--cases", "3000", "--seed", "4", "--out", "desk.csv")
        code, out, _ = run("plan", "desk.csv", "--target", "5%", "--segment", "queue", "--by-segment",
                           "--never", "fraud", "--splits", "0")
        self.assertEqual(code, 0)
        self.assertIn("fraud", Path("rollout.md").read_text(encoding="utf-8"))
        code, out, _ = run("plan", "desk.csv", "--target", "0.02", "--overall", "--splits", "0")
        self.assertEqual(code, 0)
        self.assertIn("per case", out)

    def test_friendly_errors(self):
        code, _, err = run("plan", "missing.csv", "--target", "3%")
        self.assertEqual(code, 1)
        self.assertIn("no such file", err)
        Path("x.csv").write_text("confidence,correct\n0.9,1\n", encoding="utf-8")
        code, _, err = run("plan", "x.csv", "--target", "3%", "--by-segment")
        self.assertEqual(code, 1)
        self.assertIn("--segment", err)
        with self.assertRaises(SystemExit):
            run("plan", "x.csv", "--target", "lots")

    def test_shipped_sample_still_plans(self):
        code, out, _ = run("plan", str(SAMPLE), "--target", "3%", "--splits", "0")
        self.assertEqual(code, 0)
        self.assertIn("35%", out)


if __name__ == "__main__":
    unittest.main()
