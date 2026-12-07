import unittest

import torch

from src.metrics import calibrate_threshold, summarize


class MetricsTest(unittest.TestCase):
    def test_per_user_accuracy_matches_weighted_closed_set_top1(self):
        users = ["alice", "bob"]
        probabilities = torch.tensor([[0.6, 0.4], [0.2, 0.8], [0.4, 0.6], [0.9, 0.1]])
        labels = torch.tensor([0, 0, 1, 2])
        for threshold in (0.0, 0.95):
            with self.subTest(threshold=threshold):
                report = summarize(probabilities, labels, threshold, users)
                per_user = report["per_user_accuracy"]
                self.assertEqual(per_user, {"alice": 0.5, "bob": 1.0})
                counts = {name: int((labels == index).sum()) for index, name in enumerate(users)}
                weighted = sum(counts[name] * per_user[name] for name in users) / sum(counts.values())
                self.assertAlmostEqual(weighted, report["closed_set_top1_accuracy"])

    def test_validation_threshold_respects_unknown_limit(self):
        probabilities = torch.tensor(
            [
                [0.90, 0.10],
                [0.20, 0.85],
                [0.55, 0.20],
                [0.10, 0.15],
            ]
        )
        labels = torch.tensor([0, 1, 2, 2])
        threshold, report = calibrate_threshold(
            probabilities, labels, ["alice", "bob"], maximum_unknown_fpr=0.0
        )
        self.assertGreater(threshold, 0.55)
        self.assertEqual(report["watermarked_top1_accuracy"], 1.0)
        self.assertEqual(report["unknown_false_attribution_rate"], 0.0)

    def test_summary_uses_one_unknown_class(self):
        probabilities = torch.tensor([[0.8, 0.1], [0.2, 0.7], [0.3, 0.4]])
        labels = torch.tensor([0, 1, 3])
        report = summarize(probabilities, labels, 0.5, ["alice", "bob"])
        self.assertEqual(report["overall_accuracy"], 1.0)
        self.assertEqual(report["confusion_matrix_true_rows_predicted_columns"][2][2], 1)


if __name__ == "__main__":
    unittest.main()
