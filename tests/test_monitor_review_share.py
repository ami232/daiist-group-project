"""The Monitoring tab counts the share of questions sent to review, not the share of papers with any review."""
import unittest

import pandas as pd

import monitor


def logs():
    def outputs(n):
        return {"component_b": {"answers": [{}] * n}}
    return pd.DataFrame({
        "timestamp": pd.to_datetime(["2026-11-30T10:00Z", "2026-11-30T10:10Z", "2026-11-30T10:20Z"]),
        "review": [True, True, False],
        "f_review_share": [20 / 35, 5 / 35, 0.0],
        "outputs": [outputs(35), outputs(35), outputs(35)],
        "feedback": [pd.NA, pd.NA, pd.NA],
        "latency_s": [60.0, 70.0, 65.0],
        "cost_eur": [0.002, 0.002, 0.002],
    })


class ReviewShare(unittest.TestCase):
    def test_the_tile_counts_questions_and_keeps_papers_apart(self):
        values = dict(zip(*monitor.summary(logs()).T.values))
        self.assertEqual(values["answers sent to review"], "24%")  # 25 of 105 questions
        self.assertEqual(values["papers with an answer to review"], "67%")

    def test_the_chart_counts_questions(self):
        quality = monitor.quality(logs())
        share = quality[quality["signal"] == "share of answers sent to review"]["value"]
        self.assertAlmostEqual(float(share.iloc[0]), 25 / 105)

    def test_old_logs_without_the_share_count_as_all_or_nothing(self):
        old = logs().drop(columns="f_review_share")
        counts = monitor.answers_to_review(old)
        self.assertEqual(list(counts["referred"]), [35.0, 35.0, 0.0])


if __name__ == "__main__":
    unittest.main()
