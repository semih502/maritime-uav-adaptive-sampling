#!/usr/bin/env python3
"""Automated verification suite for budget compliance and online causality.

Runs 5,000 randomized test cases against ``uyarlanabilir_secim`` in ``on_deney.py``
to verify:
  1. Strict budget adherence: total processed frames never exceed the uniform
     baseline budget ``len(range(baslangic, n, adim))``, and indices are valid
     and strictly increasing.
  2. Strict online causality (zero future leakage): arbitrarily perturbing all
     frame detections at and after any cutoff frame ``t_cut`` produces the exact
     same selection prefix up to and including ``t_cut``.
"""
import os
import random
import sys
import unittest

# Allow running directly or via `python -m unittest discover -s tests`
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from on_deney import uyarlanabilir_secim

NUM_RANDOM_TRIALS = 5000


def _random_confidences(rng, n):
    """Generate synthetic per-frame detector confidence lists."""
    frames = []
    for _ in range(n):
        count = rng.choices([0, 1, 2, 3], weights=[0.4, 0.3, 0.2, 0.1])[0]
        frames.append([rng.random() for _ in range(count)])
    return frames


class TestBudgetAndCausality(unittest.TestCase):
    def test_5000_randomized_budget_and_causality_cases(self):
        rng = random.Random(42)

        for trial in range(NUM_RANDOM_TRIALS):
            n = rng.randint(1, 600)
            adim = rng.randint(1, min(100, max(1, n)))
            baslangic = rng.randint(0, adim - 1)
            zayif_alt = rng.uniform(0.01, 0.20)
            zayif_ust = rng.uniform(zayif_alt + 0.01, 0.60)
            odak_say = rng.randint(0, 5)
            odak_adim = rng.randint(1, 30)

            guvenler = _random_confidences(rng, n)
            secili = uyarlanabilir_secim(
                guvenler, adim, baslangic, zayif_alt, zayif_ust, odak_say, odak_adim
            )

            expected_budget = len(range(baslangic, n, adim))

            # 1. Strict budget compliance & index validity
            self.assertLessEqual(
                len(secili),
                expected_budget,
                f"Trial {trial}: selected {len(secili)} > budget {expected_budget}",
            )
            self.assertEqual(
                secili,
                sorted(set(secili)),
                f"Trial {trial}: indices must be strictly increasing and unique",
            )
            if secili:
                self.assertGreaterEqual(secili[0], baslangic)
                self.assertLess(secili[-1], n)

            # 2. Strict online causality (no lookahead)
            t_cut = rng.randint(0, n - 1)
            perturbed = guvenler[:t_cut] + _random_confidences(rng, n - t_cut)
            secili_perturbed = uyarlanabilir_secim(
                perturbed, adim, baslangic, zayif_alt, zayif_ust, odak_say, odak_adim
            )

            prefix_orig = [t for t in secili if t <= t_cut]
            prefix_perturbed = [t for t in secili_perturbed if t <= t_cut]
            self.assertEqual(
                prefix_orig,
                prefix_perturbed,
                f"Trial {trial}: future perturbation at t>={t_cut} altered past/current decisions",
            )


if __name__ == "__main__":
    unittest.main()
