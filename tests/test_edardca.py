import unittest
from fractions import Fraction as F

from edardca.core import (
    Item, aligned, bounded_review, dca, dp_oracle, evaluate,
    greedy_indivisible, memberships, metrics, oracle_lr_memberships,
    population, score_anchor, score_anchor_preferred, score_aux,
    score_fusion, score_fusion_norm, score_max, score_min,
    strict_threshold, threshold_metrics,
)

B = F(1, 20)


class PopulationTest(unittest.TestCase):
    def test_mass_and_prevalence(self):
        items = population()
        self.assertEqual(sum(i.weight for i in items), F(1))
        self.assertEqual(sum(i.weight for i in items if i.y), F(1, 4))

    def test_scenario_weights(self):
        items = population(scenario_offsets=(F(0), F(1)),
                           scenario_weights=(F(1, 3), F(2, 3)),
                           scenario_prev=[F(1, 2), F(1, 4)])
        self.assertEqual(sum(i.weight for i in items), F(1))
        pos = sum(i.weight for i in items if i.y)
        self.assertEqual(pos, F(1, 3) * F(1, 2) + F(2, 3) * F(1, 4))


class ReleaseTest(unittest.TestCase):
    def setUp(self):
        self.items = population()

    def test_budget_spent_exactly(self):
        for s in (score_anchor, score_aux(0), score_fusion(F(1, 2)),
                  score_max, score_min):
            self.assertEqual(evaluate(self.items, s, B).fp, B)

    def test_zero_budget_releases_nothing_positive_free(self):
        m = evaluate(self.items, score_fusion(F(1, 2)), F(0))
        self.assertEqual(m.fp, F(0))

    def test_huge_budget_releases_everything(self):
        m = evaluate(self.items, score_anchor, F(10))
        self.assertEqual(m.recall, F(1))
        self.assertEqual(m.fp, F(3, 4))

    def test_fusion_beats_anchor_and_aux(self):
        anchor = evaluate(self.items, score_anchor, B)
        aux = evaluate(self.items, score_aux(0), B)
        fusion = evaluate(self.items, score_fusion(F(1, 2)), B)
        self.assertGreater(fusion.tp, anchor.tp)
        self.assertGreater(anchor.tp, aux.tp)

    def test_oracle_lr_dominates(self):
        oracle = metrics(self.items, oracle_lr_memberships(self.items, B))
        for s in (score_anchor, score_fusion(F(1, 2)), score_fusion(F(2)),
                  score_max):
            self.assertGreaterEqual(oracle.tp, evaluate(self.items, s, B).tp)

    def test_strict_threshold_respects_budget_and_loses_to_fractional(self):
        thr, m = strict_threshold(self.items, score_anchor, B)
        self.assertLessEqual(m.fp, B)
        self.assertLess(m.tp, evaluate(self.items, score_anchor, B).tp)
        # anchor score is coarse: strict recall collapses vs fractional
        self.assertLess(m.recall, F(1, 10))
        self.assertGreater(evaluate(self.items, score_anchor, B).recall,
                           F(1, 5))

    def test_anchor_preferred_band_must_cover_margin(self):
        inside = evaluate(self.items,
                          score_anchor_preferred(F(1, 2), F(3), F(4)), B)
        outside = evaluate(self.items,
                           score_anchor_preferred(F(1, 2), F(2), F(3)), B)
        self.assertEqual(inside.tp,
                         evaluate(self.items, score_fusion(F(1, 2)), B).tp)
        self.assertEqual(outside.tp, evaluate(self.items, score_anchor, B).tp)

    def test_alignment_recovers_scenario_inflation(self):
        items = population(scenario_offsets=(F(0), F(1)),
                           scenario_weights=(F(1, 2), F(1, 2)))
        raw = evaluate(items, score_fusion(F(1, 2)), B)
        al = evaluate(items, aligned(score_fusion(F(1, 2)), (F(0), F(1))), B)
        self.assertGreater(al.tp, raw.tp)


class DcaTest(unittest.TestCase):
    def setUp(self):
        self.items = population()

    def test_decomposition_identities(self):
        for w in (F(1, 16), F(1, 2), F(2), F(8)):
            a = dca(self.items, score_fusion(w), B)
            self.assertEqual(a.converted + a.fusion_only - a.regression,
                             a.net_gain)
            self.assertEqual(a.pool, a.converted + a.unconverted)

    def test_w_zero_is_anchor(self):
        a = dca(self.items, score_fusion(F(0)), B)
        self.assertEqual(a.net_gain, F(0))
        self.assertEqual(a.converted, F(0))
        self.assertEqual(a.unconverted, a.pool)
        self.assertGreater(a.pool, F(0))

    def test_pool_cannot_reach_80_percent_recall(self):
        a = dca(self.items, score_fusion(F(1, 2)), B)
        self.assertLess(a.recall_ceiling(), F(1, 2))
        self.assertLess(a.pool_vs_needed(F(4, 5)), F(1, 3))

    def test_more_auxiliaries_inflate_pool_faster_than_net(self):
        a1 = dca(population(n_aux=1), score_fusion(F(1, 2)), B)
        a5 = dca(population(n_aux=5), score_fusion(F(1, 2)), B)
        self.assertGreater(a5.pool, a1.pool)
        self.assertGreater(a5.unconverted, a1.unconverted)
        self.assertLess(a5.net_gain - a1.net_gain, a5.pool - a1.pool)

    def test_noiseless_anchor_fusion_net_zero_despite_pool(self):
        items = population(ea=(F(0), F(1), F(0)))
        a = dca(items, score_fusion(F(1, 2)), B)
        self.assertEqual(a.net_gain, F(0))
        self.assertGreater(a.pool, F(0))

    def test_regression_grows_with_w(self):
        small = dca(self.items, score_fusion(F(1, 2)), B)
        large = dca(self.items, score_fusion(F(8)), B)
        self.assertGreater(large.regression, small.regression)
        self.assertGreater(large.converted, small.converted)
        self.assertLess(large.net_gain, small.net_gain)


class ReviewTest(unittest.TestCase):
    def setUp(self):
        self.items = population()
        self.base = evaluate(self.items, score_fusion(F(1, 2)), B)

    def test_review_released_adds_no_credit(self):
        m = bounded_review(self.items, score_fusion(F(1, 2)), B,
                           F(1, 50), F(1), "released")
        self.assertEqual(m.tp, self.base.tp)
        self.assertLess(m.fp, self.base.fp)
        self.assertGreater(m.precision, self.base.precision)

    def test_review_unreleased_adds_credit_at_same_fp(self):
        m = bounded_review(self.items, score_fusion(F(1, 2)), B,
                           F(1, 50), F(1), "unreleased")
        self.assertGreater(m.tp, self.base.tp)
        self.assertEqual(m.fp, self.base.fp)

    def test_review_gain_linear_in_q(self):
        half = bounded_review(self.items, score_fusion(F(1, 2)), B,
                              F(1, 50), F(1, 2), "unreleased")
        full = bounded_review(self.items, score_fusion(F(1, 2)), B,
                              F(1, 50), F(1), "unreleased")
        self.assertEqual(half.tp - self.base.tp,
                         (full.tp - self.base.tp) / 2)

    def test_review_zero_mass_is_base(self):
        m = bounded_review(self.items, score_fusion(F(1, 2)), B,
                           F(0), F(1), "both")
        self.assertEqual(m.tp, self.base.tp)
        self.assertEqual(m.fp, self.base.fp)


class DriftTest(unittest.TestCase):
    def test_prevalence_drop_breaches_fa_budget(self):
        val = population()
        thr, m = strict_threshold(val, score_fusion_norm(F(1, 2)), B)
        self.assertLessEqual(m.fa_per_hour(F(20)), F(1))
        test = population(prev=F(1, 10))
        mm = threshold_metrics(test, score_fusion_norm(F(1, 2)), thr)
        self.assertGreater(mm.fa_per_hour(F(20)), F(1))
        self.assertEqual(mm.recall, m.recall)  # recall hides the breach

    def test_hotter_negatives_double_fa(self):
        val = population()
        thr, m = strict_threshold(val, score_fusion_norm(F(1, 2)), B)
        test = population(g_neg=(2, 3, 3, 2))
        mm = threshold_metrics(test, score_fusion_norm(F(1, 2)), thr)
        self.assertGreater(mm.fa_per_hour(F(20)),
                           F(3, 2) * m.fa_per_hour(F(20)))


class DpTest(unittest.TestCase):
    def test_dp_beats_ratio_greedy_at_budget_11(self):
        counts = [(9, 5), (8, 4), (7, 4), (6, 3),
                  (5, 3), (4, 2), (3, 2), (2, 1)]
        ranked = sorted(counts, key=lambda c: -F(c[0], c[1]))
        self.assertEqual(dp_oracle(counts, 11), 21)
        self.assertEqual(greedy_indivisible(ranked, 11)[0], 20)

    def test_dp_zero_budget(self):
        self.assertEqual(dp_oracle([(5, 1), (3, 0)], 0), 3)


class CensusTest(unittest.TestCase):
    def test_census_81(self):
        wins = unc = pool_short = total = 0
        for eb in [(F(1, 16), F(7, 8), F(1, 16)), (F(1, 4), F(1, 2), F(1, 4)),
                   (F(3, 8), F(1, 4), F(3, 8))]:
            for prev in (F(1, 10), F(1, 4), F(1, 2)):
                for budget in (F(1, 50), F(1, 20), F(1, 10)):
                    for w in (F(1, 8), F(1, 2), F(2)):
                        a = dca(population(prev=prev, eb=eb),
                                score_fusion(w), budget)
                        total += 1
                        wins += a.net_gain > 0
                        unc += a.unconverted > a.converted
                        p = a.pool_vs_needed(F(4, 5))
                        pool_short += p is not None and p < 1
        self.assertEqual(total, 81)
        self.assertEqual(wins, 81)
        self.assertEqual(pool_short, 81)
        self.assertGreaterEqual(unc, 70)


if __name__ == "__main__":
    unittest.main()
