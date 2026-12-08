#!/usr/bin/env python3
"""Unit tests for the non-destructive OMLX_TB4_EVICTION=slru hook in launch_omlx_tb4.py."""

import os
import sys
import types
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import launch_omlx_tb4  # noqa: E402


def _make_fake_moe_module():
    """Minimal faithful replica of omlx.patches.deepseek_v41.moe_offload._ExpertSlots."""

    class FakeExpertSlots:
        def __init__(self, capacity: int):
            self.capacity = capacity
            self.slot_of = {}
            self.free = list(range(capacity))
            self.hits = 0
            self.misses = 0
            self.fetched_bytes = 0
            self._clock = 0
            self._uses = {}

        def _score(self, needed):
            self._clock += 1
            for e in needed:
                c, _ = self._uses.get(e, (0.0, self._clock))
                self._uses[e] = (c + 1.0, self._clock)

        def _hotness(self, expert, decay):
            c, t = self._uses.get(expert, (1.0, 0))
            return c + 1e-6 * t

        def _victim(self, protected):
            for e in self.slot_of:
                if e not in protected:
                    return e
            return None

        def _resize(self, capacity):
            order = list(self.slot_of)
            if len(order) > capacity:
                recent = {e: i for i, e in enumerate(order)}
                keep = sorted(order, key=lambda e: (-self._hotness(e, 0.01), -recent[e]))[:capacity]
                keep.sort(key=recent.__getitem__)
            else:
                keep = order
            self.capacity = capacity
            self.slot_of = {e: i for i, e in enumerate(keep)}
            self.free = list(range(len(keep), capacity))

        def release_slots(self, target):
            self._resize(target)

        def ensure_ids(self, ids):
            needed = list(dict.fromkeys(ids))
            assert len(needed) <= self.capacity
            self._score(needed)
            misses = []
            for e in needed:
                if e in self.slot_of:
                    self.hits += 1
                    self.slot_of[e] = self.slot_of.pop(e)
                else:
                    misses.append(e)
            protected = set(needed)
            for e in misses:
                slot = self.free.pop() if self.free else self.slot_of.pop(self._victim(protected))
                self.slot_of[e] = slot
                self.misses += 1
                self.fetched_bytes += 1024
            return [self.slot_of[e] for e in ids]

    mod = types.SimpleNamespace(_ExpertSlots=FakeExpertSlots)
    return mod


class TestSlruEvictionHook(unittest.TestCase):
    def setUp(self):
        self._old_ev = os.environ.get("OMLX_TB4_EVICTION")
        self._old_frac = os.environ.get("OMLX_TB4_SLRU_PROTECTED_FRAC")

    def tearDown(self):
        if self._old_ev is None:
            os.environ.pop("OMLX_TB4_EVICTION", None)
        else:
            os.environ["OMLX_TB4_EVICTION"] = self._old_ev
        if self._old_frac is None:
            os.environ.pop("OMLX_TB4_SLRU_PROTECTED_FRAC", None)
        else:
            os.environ["OMLX_TB4_SLRU_PROTECTED_FRAC"] = self._old_frac

    def test_scan_resistance_and_promotion(self):
        os.environ["OMLX_TB4_EVICTION"] = "slru"
        os.environ["OMLX_TB4_SLRU_PROTECTED_FRAC"] = "0.80"
        mod = _make_fake_moe_module()
        info = launch_omlx_tb4._install_eviction_and_stats_hooks(mod)
        self.assertEqual(info["policy"], "slru")

        # capacity=26 -> 21 protected (80.8%), 5 probation (19.2%)
        bank = mod._ExpertSlots(26)

        # Warm up 18 hot experts twice -> all 18 promoted into protected
        hot = list(range(18))
        for i in range(0, 18, 6):
            bank.ensure_ids(hot[i : i + 6])
        for i in range(0, 18, 6):
            bank.ensure_ids(hot[i : i + 6])
        self.assertEqual(set(bank._slru_prot.keys()), set(hot))
        self.assertEqual(len(bank._slru_prob), 0)

        # Stream 40 one-shot cold scan experts (in batches of 4 <= 5 probation slots)
        for base in range(100, 140, 4):
            bank.ensure_ids([base, base + 1, base + 2, base + 3])

        # ALL 18 protected hot experts MUST still be resident!
        for h in hot:
            self.assertIn(h, bank.slot_of, f"Hot expert {h} was wrongly evicted by scan!")
        self.assertEqual(len(bank.slot_of), 26)
        self.assertEqual(len(bank.free), 0)

        # Re-accessing all 18 hot experts should be 100% hits!
        hits_before = bank.hits
        misses_before = bank.misses
        for i in range(0, 18, 6):
            bank.ensure_ids(hot[i : i + 6])
        self.assertEqual(bank.hits - hits_before, 18)
        self.assertEqual(bank.misses, misses_before)

    def test_protected_spillover_and_resize(self):
        os.environ["OMLX_TB4_EVICTION"] = "slru"
        os.environ["OMLX_TB4_SLRU_PROTECTED_FRAC"] = "0.80"
        mod = _make_fake_moe_module()
        launch_omlx_tb4._install_eviction_and_stats_hooks(mod)
        bank = mod._ExpertSlots(10)  # 8 protected, 2 probation

        # Promote 8 experts into protected (0..7) and 2 into probation (8..9)
        bank.ensure_ids(list(range(8)))
        bank.ensure_ids(list(range(8)))
        bank.ensure_ids([8, 9])
        self.assertEqual(list(bank._slru_prot.keys()), list(range(8)))
        self.assertEqual(list(bank._slru_prob.keys()), [8, 9])

        # Large cold burst of 6 misses > 2 probation slots: must evict 8, 9 then LRU of protected (0, 1, 2, 3)
        bank.ensure_ids([50, 51, 52, 53, 54, 55])
        self.assertEqual(len(bank.slot_of), 10)
        for e in (4, 5, 6, 7, 50, 51, 52, 53, 54, 55):
            self.assertIn(e, bank.slot_of)

        # release_slots(5) -> must keep 4 protected (4,5,6,7) + 1 most recent probation (55), and shrink prot_cap
        bank.release_slots(5)
        self.assertEqual(bank.capacity, 5)
        self.assertEqual(len(bank.slot_of), 5)
        for e in (4, 5, 6, 7):
            self.assertIn(e, bank.slot_of)
        self.assertTrue(set(bank._slru_prot).issubset(set(bank.slot_of)))
        self.assertTrue(set(bank._slru_prob).issubset(set(bank.slot_of)))
        self.assertLessEqual(len(bank._slru_prot), 4)

    def test_default_lfu_untouched(self):
        os.environ["OMLX_TB4_EVICTION"] = "lfu"
        mod = _make_fake_moe_module()
        orig_victim = mod._ExpertSlots._victim
        info = launch_omlx_tb4._install_eviction_and_stats_hooks(mod)
        self.assertEqual(info["policy"], "lfu")
        self.assertIs(mod._ExpertSlots._victim, orig_victim)
        bank = mod._ExpertSlots(8)
        bank.ensure_ids([1, 2, 3])
        bank.ensure_ids([1, 2])
        self.assertEqual(bank.hits, 2)
        self.assertEqual(bank.misses, 3)


if __name__ == "__main__":
    unittest.main(verbosity=2)
