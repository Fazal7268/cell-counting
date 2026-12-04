"""Unit tests for synthetic image generation, segmentation, and cell counting."""

import unittest
import numpy as np

from count_cells import count_simple, count_watershed, make_image, segment


def _two_discs_mask(center_dx, radius=10, size=64):
    yy, xx = np.mgrid[:size, :size]
    cy = size // 2
    cx1 = size // 2 - center_dx // 2
    cx2 = cx1 + center_dx
    disc1 = (yy - cy) ** 2 + (xx - cx1) ** 2 <= radius ** 2
    disc2 = (yy - cy) ** 2 + (xx - cx2) ** 2 <= radius ** 2
    return disc1 | disc2


class TestCellCounting(unittest.TestCase):
    def test_empty_mask_returns_zero(self):
        empty = np.zeros((64, 64), dtype=bool)
        self.assertEqual(count_simple(empty), 0)
        ws_count, labels = count_watershed(empty)
        self.assertEqual(ws_count, 0)
        self.assertEqual(labels.max(), 0)

    def test_separated_cells_counted_accurately_by_both_methods(self):
        mask = _two_discs_mask(center_dx=28, radius=8)
        self.assertEqual(count_simple(mask), 2)
        ws_count, _ = count_watershed(mask, min_distance=6)
        self.assertEqual(ws_count, 2)

    def test_touching_cells_merge_in_simple_and_split_with_small_min_distance(self):
        # Centers 14 px apart with radius 10 -> overlapping touching pair
        touching = _two_discs_mask(center_dx=14, radius=10)
        self.assertEqual(count_simple(touching), 1)

        split_count, _ = count_watershed(touching, min_distance=3)
        self.assertEqual(split_count, 2)

        # Large min_distance suppresses the second distance peak, merging them back to 1
        suppressed_count, _ = count_watershed(touching, min_distance=20)
        self.assertEqual(suppressed_count, 1)

    def test_make_image_and_segment_deterministic_and_bounded(self):
        img1 = make_image(15, 0.1, np.random.default_rng(7), size=128)
        img2 = make_image(15, 0.1, np.random.default_rng(7), size=128)
        np.testing.assert_array_equal(img1, img2)
        self.assertEqual(img1.shape, (128, 128))
        self.assertGreaterEqual(float(img1.min()), 0.0)
        self.assertLessEqual(float(img1.max()), 1.0)

        mask = segment(img1)
        self.assertEqual(mask.dtype, bool)
        self.assertTrue(mask.any())


if __name__ == "__main__":
    unittest.main()
