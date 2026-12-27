"""Exact (Fraction) miniature of EDAR / Decision Complementarity Audit.

Inspired by arXiv:2612.40569 (abstract only).  This module does not
reproduce AIT-ADS or any author number; it formalises the audit
question at the smallest scale where it can be settled exactly:

    Given an anchor policy and standalone auxiliary policies, all
    releasing alerts under the same false-release budget, how much
    of the fusion gain is converted complementarity, how much is
    fusion-only, how much anchor credit does fusion regress, and how
    much complementarity was never converted at all?

Population model
----------------
Each alert has a latent stage strength ``g in {0,1,2,3}`` whose
distribution depends on the true label ``y`` (mapped stage or not).
The anchor score is ``g + ea`` with small noise; each of three
auxiliary scores is ``g + eb_i`` with larger noise.  Shared ``g``
induces the correlation that makes complementarity scarce: the
auxiliaries mostly catch what the anchor already catches.

Release rule
------------
A policy is a ranking (score function).  Under a false-release
budget (mass of false positives, i.e. FA/h divided by alerts/h) the
policy releases score groups from the top, fractionally splitting
the group that exhausts the budget (randomised tie-breaking), so
every policy spends exactly the same FA budget and comparisons are
pure ranking comparisons.  A strict-threshold variant is provided to
price the discreteness that fractional splitting hides.

DCA decomposition (exact identity, per positive alert)
------------------------------------------------------
With fractional memberships ``A`` (anchor), ``U`` (best standalone
auxiliary), ``F`` (fusion), all in [0, 1]:

    converted     = max(0, min(F, U) - A)   complementarity converted
    fusion_only   = max(0, F - max(A, U))   gain no standalone had
    regression    = max(0, A - F)           anchor credit lost
    unconverted   = max(0, U - max(A, F))   complementarity left over
    pool          = max(0, U - A)           complement pool

    F - A = converted + fusion_only - regression
    pool  = converted + unconverted
"""

from dataclasses import dataclass
from fractions import Fraction as F
from itertools import product

# ---------------------------------------------------------------- items


@dataclass(frozen=True)
class Item:
    weight: F          # probability mass of this alert type
    y: int             # 1 = mapped stage (credit), 0 = false release
    anchor: F
    aux: tuple         # tuple of Fraction auxiliary scores
    scenario: int = 0


def population(prev=F(1, 4), ea=(F(1, 8), F(3, 4), F(1, 8)),
               eb=(F(1, 4), F(1, 2), F(1, 4)), n_aux=3,
               g_pos=(1, 2, 3, 4), g_neg=(4, 3, 2, 1),
               scenario_offsets=(F(0),), scenario_weights=(F(1),),
               scenario_prev=None):
    """Enumerate the exact alert-type population.

    ``scenario_offsets[s]`` is added to every score in scenario s
    (score inflation); ``scenario_prev`` optionally overrides the
    prevalence per scenario.
    """
    assert len(scenario_offsets) == len(scenario_weights)
    assert sum(scenario_weights) == 1
    if scenario_prev is None:
        scenario_prev = [prev] * len(scenario_offsets)
    agg = {}
    for s, (off, sw, sp) in enumerate(
            zip(scenario_offsets, scenario_weights, scenario_prev)):
        for y in (0, 1):
            py = sp if y else 1 - sp
            gw = g_pos if y else g_neg
            for g in range(4):
                pg = F(gw[g], sum(gw))
                for da, pa in zip((-1, 0, 1), ea):
                    for dbs in product((-1, 0, 1), repeat=n_aux):
                        pb = F(1)
                        for db in dbs:
                            pb *= eb[db + 1]
                        w = sw * py * pg * pa * pb
                        if not w:
                            continue
                        key = (y, F(g + da) + off,
                               tuple(F(g + db) + off for db in dbs), s)
                        agg[key] = agg.get(key, F(0)) + w
    return [Item(w, y, a, aux, s) for (y, a, aux, s), w in sorted(agg.items())]


# ---------------------------------------------------------------- scores


def score_anchor(it):
    return it.anchor


def score_aux(i):
    return lambda it: it.aux[i]


def score_fusion(w):
    """Anchor plus w * mean auxiliary (w=1: equal footing)."""
    return lambda it: it.anchor + w * sum(it.aux) / len(it.aux)


def score_fusion_norm(w):
    """Fusion rescaled to the anchor's numeric range."""
    return lambda it: (it.anchor + w * sum(it.aux) / len(it.aux)) / (1 + w)


def score_anchor_preferred(w, lo, hi):
    """Auxiliaries may only move alerts inside the anchor band [lo, hi).

    Outside the band the anchor score stands (normalised fusion inside
    the band keeps the two scales comparable).  Alerts the anchor
    rates below ``lo`` cannot be rescued; alerts at or above ``hi``
    cannot be demoted.
    """
    def score(it):
        if lo <= it.anchor < hi:
            return (it.anchor + w * sum(it.aux) / len(it.aux)) / (1 + w)
        return it.anchor
    return score


def score_max(it):
    return max([it.anchor, *it.aux])


def score_min(it):
    return min([it.anchor, *it.aux])


def aligned(score, offsets):
    """Scenario-balanced alignment: subtract the per-scenario offset."""
    return lambda it: score(it) - offsets[it.scenario]


# ---------------------------------------------------------------- release


def memberships(items, score, fp_budget):
    """Fractional release membership per item under an FP-mass budget."""
    groups = {}
    for idx, it in enumerate(items):
        groups.setdefault(score(it), []).append(idx)
    memb = [F(0)] * len(items)
    remaining = fp_budget
    for s in sorted(groups, reverse=True):
        idxs = groups[s]
        gfp = sum(items[i].weight for i in idxs if not items[i].y)
        if gfp <= remaining:
            frac = F(1)
        elif remaining > 0:
            frac = remaining / gfp
        else:
            frac = F(0)
        for i in idxs:
            memb[i] = frac
        remaining -= frac * gfp
    return memb


@dataclass(frozen=True)
class Metrics:
    tp: F
    fp: F
    precision: F
    recall: F
    released: F        # total released mass (burden proxy)

    def fa_per_hour(self, alerts_per_hour):
        return self.fp * alerts_per_hour

    def credits(self, total_alerts):
        return self.tp * total_alerts


def metrics(items, memb):
    tp = sum(it.weight * m for it, m in zip(items, memb) if it.y)
    fp = sum(it.weight * m for it, m in zip(items, memb) if not it.y)
    pos = sum(it.weight for it in items if it.y)
    prec = tp / (tp + fp) if tp + fp else F(0)
    return Metrics(tp, fp, prec, tp / pos if pos else F(0), tp + fp)


def evaluate(items, score, fp_budget):
    return metrics(items, memberships(items, score, fp_budget))


def strict_threshold(items, score, fp_budget):
    """Best recall with a single hard threshold (no fractional split).

    Returns (threshold, Metrics).  Threshold None means release none.
    """
    best_thr, best = None, metrics(items, [F(0)] * len(items))
    for thr in sorted({score(it) for it in items}):
        memb = [F(1) if score(it) >= thr else F(0) for it in items]
        m = metrics(items, memb)
        if m.fp <= fp_budget and m.tp > best.tp:
            best_thr, best = thr, m
    return best_thr, best


def threshold_metrics(items, score, thr):
    return metrics(items, [F(1) if score(it) >= thr else F(0) for it in items])


def oracle_lr_memberships(items, fp_budget):
    """Neyman-Pearson oracle ranking by per-type posterior odds."""
    odds = {}
    for it in items:
        key = (it.anchor, it.aux, it.scenario)
        tp, fp = odds.get(key, (F(0), F(0)))
        if it.y:
            tp += it.weight
        else:
            fp += it.weight
        odds[key] = (tp, fp)

    def score(it):
        tp, fp = odds[(it.anchor, it.aux, it.scenario)]
        if fp == 0:
            return F(10 ** 9)
        return tp / fp

    return memberships(items, score, fp_budget)


# ---------------------------------------------------------------- DCA


@dataclass(frozen=True)
class Audit:
    anchor_tp: F
    fusion_tp: F
    converted: F
    fusion_only: F
    regression: F
    unconverted: F
    pool: F
    pos_mass: F

    @property
    def net_gain(self):
        return self.fusion_tp - self.anchor_tp

    def recall_ceiling(self):
        """Recall if every complement-pool credit were converted."""
        return (self.anchor_tp + self.pool) / self.pos_mass

    def pool_vs_needed(self, target_recall):
        """Pool as a fraction of the extra credit a recall target needs."""
        needed = target_recall * self.pos_mass - self.anchor_tp
        if needed <= 0:
            return None
        return self.pool / needed


def dca(items, fusion_score, fp_budget):
    """Decision Complementarity Audit of a fusion score vs the anchor."""
    a_memb = memberships(items, score_anchor, fp_budget)
    n_aux = len(items[0].aux)
    aux_memb = [memberships(items, score_aux(i), fp_budget)
                for i in range(n_aux)]
    f_memb = memberships(items, fusion_score, fp_budget)
    conv = fo = reg = unc = pool = F(0)
    for idx, it in enumerate(items):
        if not it.y:
            continue
        A = a_memb[idx]
        U = max(m[idx] for m in aux_memb)
        Fm = f_memb[idx]
        conv += it.weight * max(F(0), min(Fm, U) - A)
        fo += it.weight * max(F(0), Fm - max(A, U))
        reg += it.weight * max(F(0), A - Fm)
        unc += it.weight * max(F(0), U - max(A, Fm))
        pool += it.weight * max(F(0), U - A)
    return Audit(metrics(items, a_memb).tp, metrics(items, f_memb).tp,
                 conv, fo, reg, unc, pool,
                 sum(it.weight for it in items if it.y))


# ---------------------------------------------------------------- review


def bounded_review(items, score, fp_budget, review_mass, q,
                   side="unreleased"):
    """Expected metrics after reviewing ``review_mass`` of alerts.

    Reviewed alerts are decided correctly with probability ``q``
    (release iff truly positive) and keep their original fractional
    decision otherwise.  ``side`` picks which alerts get reviewed:
    highest-scoring unreleased, lowest-scoring released, or the
    margin on both sides ("both", half the mass each).
    """
    memb = memberships(items, score, fp_budget)
    order = sorted(range(len(items)), key=lambda i: score(items[i]),
                   reverse=True)
    # reviewed fraction of the unreleased / released sub-pool per type
    rev_unrel = [F(0)] * len(items)
    rev_rel = [F(0)] * len(items)

    def take(candidates, mass, pool_frac, store):
        # Review by score group; inside a tied group the reviewer
        # cannot see types, so review mass spreads proportionally.
        remaining = mass
        groups = {}
        for i in candidates:
            groups.setdefault(score(items[i]), []).append(i)
        for s in sorted(groups, reverse=True) if store is rev_unrel \
                else sorted(groups):
            if remaining <= 0:
                break
            idxs = groups[s]
            avail = {i: items[i].weight * pool_frac[i] * (1 - store[i])
                     for i in idxs}
            total = sum(avail.values())
            if not total:
                continue
            got_total = min(total, remaining)
            for i in idxs:
                pool = items[i].weight * pool_frac[i]
                if pool:
                    store[i] += got_total * avail[i] / total / pool
            remaining -= got_total

    unrel = [1 - m for m in memb]
    if side == "unreleased":
        take([i for i in order if memb[i] < 1], review_mass, unrel, rev_unrel)
    elif side == "released":
        take([i for i in reversed(order) if memb[i] > 0],
             review_mass, memb, rev_rel)
    elif side == "both":
        take([i for i in order if memb[i] < 1], review_mass / 2,
             unrel, rev_unrel)
        take([i for i in reversed(order) if memb[i] > 0],
             review_mass / 2, memb, rev_rel)
    else:
        raise ValueError(side)
    new = []
    for it, m, ru, rr in zip(items, memb, rev_unrel, rev_rel):
        correct = F(1) if it.y else F(0)
        # unreleased sub-pool: reviewer releases iff correct-and-positive
        add = (1 - m) * ru * q * correct
        # released sub-pool: reviewer withdraws iff correct-and-negative
        sub = m * rr * q * (1 - correct)
        new.append(m + add - sub)
    return metrics(items, new)


# ---------------------------------------------------------------- DP oracle


def dp_oracle(counts, fp_budget_count):
    """Indivisible oracle: max TP count with FP count <= budget.

    ``counts`` is a list of (tp_count, fp_count) alert types, each
    taken whole or not at all.  Exact knapsack DP.
    """
    dp = [0] * (fp_budget_count + 1)
    for tp, fp in counts:
        for b in range(fp_budget_count, fp - 1, -1):
            dp[b] = max(dp[b], dp[b - fp] + tp)
    return max(dp)


def greedy_indivisible(items_ranked, fp_budget_count):
    """Take whole types in ranked order while the FP budget allows."""
    tp = fp = 0
    for t, f in items_ranked:
        if fp + f <= fp_budget_count:
            tp += t
            fp += f
    return tp, fp
