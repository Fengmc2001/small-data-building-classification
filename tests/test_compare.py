import tempfile
import unittest
from pathlib import Path

from src.compare import compare, load, write_predictions


class ComparisonTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / "examples.csv"

    def test_same_accuracy_different_classes(self):
        folder = Path(__file__).resolve().parents[1] / "examples/synthetic"
        a, b = (load(folder / f"{name}.csv") for name in ("baseline", "candidate"))
        result = compare(a, b)
        self.assertEqual(result["paired"], {
            "both_correct": 4, "baseline_only": 2, "candidate_only": 2, "both_wrong": 2,
        })
        self.assertEqual(result["delta_percentage_points"], 0)
        self.assertAlmostEqual(result["baseline_accuracy"], 0.6)
        self.assertAlmostEqual(result["baseline_macro_recall"], 4 / 9)
        self.assertAlmostEqual(result["candidate_macro_recall"], 2 / 3)
        self.assertEqual(sum(t["count"] for t in result["changed_predictions"]), 5)
        self.assertEqual(result, compare(a, dict(reversed(list(b.items())))))

    def test_invalid_csv(self):
        for rows in ("", "s,1,1\ns,1,0\n", "s,0,\n", "s,0,1,x\n", "s,1\n", " ,1,1\n"):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                self.path.write_text("id,truth,prediction\n" + rows)
                load(self.path)
        self.path.write_text("id,id,prediction\nx,1,1\n")
        with self.assertRaises(ValueError):
            load(self.path)

    def test_wrong_split_or_ground_truth(self):
        for data in ({}, {"b": ("1", "1")}, {"a": ("0", "1")}):
            with self.assertRaises(ValueError):
                compare({"a": ("1", "1")}, data)

    def test_round_trip(self):
        write_predictions(self.path, [0, 1], [1, 1])
        predictions = load(self.path)
        self.assertEqual(predictions, {"row-00000": ("0", "1"), "row-00001": ("1", "1")})
        self.assertEqual(compare(predictions, predictions)["paired"]["both_wrong"], 1)
        with self.assertRaises(ValueError):
            write_predictions(self.path, [0], [])


if __name__ == "__main__":
    unittest.main()
