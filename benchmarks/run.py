"""Benchmark tables for edardca-lab (exact Fraction arithmetic).

Run: python3 -m benchmarks.run
"""

from fractions import Fraction as F

from edardca.core import (
    aligned, bounded_review, dca, dp_oracle, evaluate, greedy_indivisible,
    memberships, metrics, oracle_lr_memberships, population, score_anchor,
    score_anchor_preferred, score_aux, score_fusion, score_fusion_norm,
    score_max, score_min, strict_threshold, threshold_metrics,
)

B = F(1, 20)          # FP mass budget = 1 FA/h at 20 alerts/h
ALERTS_H = F(20)


def f4(x):
    return f"{float(x):.4f}"


def row(label, m):
    print(f"  {label:34s} TP={f4(m.tp)} FP={f4(m.fp)} "
          f"prec={f4(m.precision)} rec={f4(m.recall)} rel={f4(m.released)}")


def main():
    items = population()
    print(f"population: {len(items)} alert types, "
          f"positive mass {f4(sum(i.weight for i in items if i.y))}, "
          f"FP budget {B} (=1 FA/h at 20 alerts/h)")

    print("\n[1] Policies at the same FA budget (fractional tie split)")
    for name, s in [("anchor", score_anchor), ("aux0 standalone", score_aux(0)),
                    ("fusion w=1/2", score_fusion(F(1, 2))),
                    ("fusion w=2", score_fusion(F(2))),
                    ("anchor-pref band[3,4)", score_anchor_preferred(F(1, 2), F(3), F(4))),
                    ("anchor-pref band[2,3)", score_anchor_preferred(F(1, 2), F(2), F(3))),
                    ("max(anchor,aux)", score_max), ("min(anchor,aux)", score_min)]:
        row(name, evaluate(items, s, B))
    row("oracle LR ranking", metrics(items, oracle_lr_memberships(items, B)))

    print("\n[2] DCA decomposition vs fusion weight w")
    print("  w        net      converted fusion_only regression unconverted pool")
    for w in [F(0), F(1, 16), F(1, 2), F(1), F(2), F(4), F(8)]:
        a = dca(items, score_fusion(w), B)
        print(f"  {float(w):<8.4f} {f4(a.net_gain)}   {f4(a.converted)}    "
              f"{f4(a.fusion_only)}      {f4(a.regression)}     "
              f"{f4(a.unconverted)}      {f4(a.pool)}")
    a = dca(items, score_fusion(F(1, 2)), B)
    print(f"  identity check: converted+fusion_only-regression-net = "
          f"{a.converted + a.fusion_only - a.regression - a.net_gain}, "
          f"pool-converted-unconverted = {a.pool - a.converted - a.unconverted}")

    print("\n[3] Budget sweep: recall, DCA ceiling, pool vs 80%-recall need")
    for budget in [F(1, 100), F(1, 50), F(1, 20), F(1, 10), F(1, 5)]:
        a = dca(items, score_fusion(F(1, 2)), budget)
        print(f"  FP budget {float(budget):.2f} (FA/h {float(budget * ALERTS_H):.1f}): "
              f"anchor rec={f4(a.anchor_tp / a.pos_mass)} "
              f"fusion rec={f4(a.fusion_tp / a.pos_mass)} "
              f"ceiling={f4(a.recall_ceiling())} "
              f"pool/needed80={f4(a.pool_vs_needed(F(4, 5)))}")

    print("\n[4] Strict threshold vs fractional tie split (discreteness cost)")
    for name, s in [("anchor", score_anchor), ("aux0", score_aux(0)),
                    ("fusion w=1/2", score_fusion(F(1, 2)))]:
        thr, m = strict_threshold(items, s, B)
        row(f"{name} strict thr={thr}", m)
        row(f"{name} fractional", evaluate(items, s, B))

    print("\n[5] Auxiliary noise and number of auxiliaries")
    for eb in [(F(1, 16), F(7, 8), F(1, 16)), (F(1, 8), F(3, 4), F(1, 8)),
               (F(1, 4), F(1, 2), F(1, 4)), (F(3, 8), F(1, 4), F(3, 8)),
               (F(1, 2), F(0), F(1, 2))]:
        it = population(eb=eb)
        a = dca(it, score_fusion(F(1, 2)), B)
        print(f"  eb=({float(eb[0]):.3f},{float(eb[1]):.3f},{float(eb[2]):.3f}) "
              f"aux rec={f4(evaluate(it, score_aux(0), B).recall)} "
              f"fusion rec={f4(evaluate(it, score_fusion(F(1, 2)), B).recall)} "
              f"pool={f4(a.pool)} converted={f4(a.converted)} "
              f"regression={f4(a.regression)}")
    for n in (1, 2, 3, 5):
        it = population(n_aux=n)
        a = dca(it, score_fusion(F(1, 2)), B)
        print(f"  n_aux={n}: fusion rec={f4(evaluate(it, score_fusion(F(1, 2)), B).recall)} "
              f"pool={f4(a.pool)} unconverted={f4(a.unconverted)} "
              f"net={f4(a.net_gain)}")

    print("\n[6] Anchor noise (anchor quality)")
    for ea in [(F(0), F(1), F(0)), (F(1, 16), F(7, 8), F(1, 16)),
               (F(1, 8), F(3, 4), F(1, 8)), (F(1, 4), F(1, 2), F(1, 4)),
               (F(3, 8), F(1, 4), F(3, 8))]:
        it = population(ea=ea)
        a = dca(it, score_fusion(F(1, 2)), B)
        print(f"  ea=({float(ea[0]):.3f},{float(ea[1]):.3f},{float(ea[2]):.3f}) "
              f"anchor rec={f4(evaluate(it, score_anchor, B).recall)} "
              f"fusion rec={f4(evaluate(it, score_fusion(F(1, 2)), B).recall)} "
              f"pool={f4(a.pool)} net={f4(a.net_gain)}")

    print("\n[7] Scenario score inflation (+1 in scenario 1) and alignment")
    it = population(scenario_offsets=(F(0), F(1)),
                    scenario_weights=(F(1, 2), F(1, 2)))
    row("anchor raw", evaluate(it, score_anchor, B))
    row("anchor aligned", evaluate(it, aligned(score_anchor, (F(0), F(1))), B))
    row("fusion raw", evaluate(it, score_fusion(F(1, 2)), B))
    row("fusion aligned", evaluate(it, aligned(score_fusion(F(1, 2)), (F(0), F(1))), B))
    memb = memberships(it, score_anchor, B)
    for s in (0, 1):
        fp = sum(i.weight * m for i, m in zip(it, memb)
                 if not i.y and i.scenario == s)
        tp = sum(i.weight * m for i, m in zip(it, memb)
                 if i.y and i.scenario == s)
        print(f"  raw anchor scenario {s}: FP={f4(fp)} TP={f4(tp)}")

    print("\n[8] Validation threshold transferred to drifted test")
    thr, m = strict_threshold(items, score_fusion_norm(F(1, 2)), B)
    print(f"  validation threshold {thr} (budget 1.0 FA/h)")
    row("validation", m)
    for label, test in [("same", population()),
                        ("prevalence 1/4->1/10", population(prev=F(1, 10))),
                        ("prevalence 1/4->1/2", population(prev=F(1, 2))),
                        ("negatives hotter", population(g_neg=(2, 3, 3, 2))),
                        ("aux degraded", population(eb=(F(3, 8), F(1, 4), F(3, 8)))),
                        ("anchor degraded", population(ea=(F(1, 4), F(1, 2), F(1, 4))))]:
        mm = threshold_metrics(test, score_fusion_norm(F(1, 2)), thr)
        print(f"  {label:24s} prec={f4(mm.precision)} rec={f4(mm.recall)} "
              f"FA/h={f4(mm.fa_per_hour(ALERTS_H))}")

    print("\n[9] Bounded review (mass 1/50 of alerts, reviewer accuracy q)")
    row("base fusion w=1/2", evaluate(items, score_fusion(F(1, 2)), B))
    for side in ("unreleased", "released", "both"):
        for q in (F(1, 2), F(3, 4), F(1)):
            row(f"review {side} q={float(q)}",
                bounded_review(items, score_fusion(F(1, 2)), B, F(1, 50), q, side))

    print("\n[10] Census 81 cells (eb x prevalence x budget x w) + DP oracle")
    cnt = dict(fusion_wins=0, net_negative=0, unconverted_gt_converted=0,
               regression_gt_converted=0, pool_lt_needed80=0)
    total = 0
    for eb in [(F(1, 16), F(7, 8), F(1, 16)), (F(1, 4), F(1, 2), F(1, 4)),
               (F(3, 8), F(1, 4), F(3, 8))]:
        for prev in (F(1, 10), F(1, 4), F(1, 2)):
            for budget in (F(1, 50), F(1, 20), F(1, 10)):
                for w in (F(1, 8), F(1, 2), F(2)):
                    a = dca(population(prev=prev, eb=eb), score_fusion(w), budget)
                    total += 1
                    cnt["fusion_wins"] += a.net_gain > 0
                    cnt["net_negative"] += a.net_gain < 0
                    cnt["unconverted_gt_converted"] += a.unconverted > a.converted
                    cnt["regression_gt_converted"] += a.regression > a.converted
                    p = a.pool_vs_needed(F(4, 5))
                    cnt["pool_lt_needed80"] += p is not None and p < 1
    print(f"  census {total} cells: " +
          ", ".join(f"{k}={v}" for k, v in cnt.items()))
    counts = [(9, 5), (8, 4), (7, 4), (6, 3), (5, 3), (4, 2), (3, 2), (2, 1)]
    ranked = sorted(counts, key=lambda c: -F(c[0], c[1]))
    for budget in (5, 8, 11, 12):
        print(f"  indivisible FP budget {budget}: DP oracle TP="
              f"{dp_oracle(counts, budget)}, ratio-greedy TP="
              f"{greedy_indivisible(ranked, budget)[0]}")


if __name__ == "__main__":
    main()
