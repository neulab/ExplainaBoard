"""Tests for explainaboard.metrics.log_prob"""

from __future__ import annotations

import unittest

import numpy as np

from explainaboard.metrics.log_prob import LogProb, LogProbConfig
from explainaboard.metrics.metric import ConfidenceInterval, Score


class LogProbConfigTest(unittest.TestCase):
    def test_serialize(self) -> None:
        self.assertEqual(
            LogProbConfig(ppl=True).serialize(),
            {
                "source_language": None,
                "target_language": None,
                "ppl": True,
            },
        )

    def test_deserialize(self) -> None:
        self.assertEqual(
            LogProbConfig.deserialize({"ppl": True}),
            LogProbConfig(ppl=True),
        )

    def test_to_metric(self) -> None:
        self.assertIsInstance(LogProbConfig().to_metric(), LogProb)


class LogProbTest(unittest.TestCase):
    def test_token_batches_have_one_statistic_per_row(self) -> None:
        aggregates = np.array([[-1.0], [-2.0], [-3.0]])
        for ppl in (False, True):
            with self.subTest(ppl=ppl):
                metric = LogProbConfig(ppl=ppl).to_metric()
                scores = metric.calc_metric_from_aggregate(aggregates)
                expected = np.exp(-aggregates[:, 0]) if ppl else aggregates[:, 0]
                np.testing.assert_allclose(scores, expected)

    def test_perplexity_interval_for_constant_tokens(self) -> None:
        metric = LogProbConfig(ppl=True).to_metric()
        for n in (4, 40):
            with self.subTest(n=n):
                stats = metric.calc_stats_from_data([], [-1.0] * n)
                result = metric.evaluate_from_stats(stats, confidence_alpha=0.05)
                score = result.get_value(Score, "score").value
                interval = result.get_value(ConfidenceInterval, "score_ci")
                self.assertAlmostEqual(score, np.e)
                self.assertAlmostEqual(interval.low, score)
                self.assertAlmostEqual(interval.high, score)

    def test_perplexity_bounds_reverse_log_probability_bounds(self) -> None:
        log_prob = LogProbConfig().to_metric()
        perplexity = LogProbConfig(ppl=True).to_metric()
        stats = log_prob.calc_stats_from_data([], [-1.0, -2.0] * 25)
        raw = log_prob.calc_confidence_interval(stats, 0.05)
        transformed = perplexity.calc_confidence_interval(stats, 0.05)
        assert raw is not None and transformed is not None
        np.testing.assert_allclose(transformed, np.exp(-np.array(raw[::-1])))

    def test_sentence_batches_use_total_token_counts(self) -> None:
        metric = LogProbConfig(ppl=True).to_metric()
        scores = metric.calc_metric_from_aggregate(np.array([[-6.0, 3], [-5.0, 5]]))
        np.testing.assert_allclose(scores, np.exp([2.0, 1.0]))

    def test_one_token_has_no_interval(self) -> None:
        metric = LogProbConfig(ppl=True).to_metric()
        stats = metric.calc_stats_from_data([], [-2.0])
        self.assertIsNone(metric.calc_confidence_interval(stats, 0.05))
