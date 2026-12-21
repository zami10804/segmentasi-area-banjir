import unittest

import numpy as np

from processing.metrics import dice_score, evaluate, iou_score, is_ambiguous, to_binary


def half_mask(value=1, size=8):
    mask = np.zeros((size, size), np.uint8)
    mask[: size // 2] = value
    return mask


class MetricsTest(unittest.TestCase):
    def assert_scores(self, scores, iou, dice, accuracy):
        self.assertEqual(scores, {"IoU": iou, "Dice Score": dice, "Pixel Accuracy": accuracy})

    def test_identical_masks_are_exactly_one(self):
        rng = np.random.default_rng(0)
        for _ in range(20):
            mask = rng.integers(0, 2, (64, 64), dtype=np.uint8)
            self.assert_scores(evaluate(mask, mask), 1, 1, 1)

    def test_both_empty_is_one(self):
        empty = np.zeros((8, 8), np.uint8)
        self.assert_scores(evaluate(empty, empty), 1, 1, 1)

    def test_one_empty_is_zero(self):
        empty = np.zeros((8, 8), np.uint8)
        self.assert_scores(evaluate(empty, half_mask()), 0, 0, 0.5)
        self.assert_scores(evaluate(half_mask(), empty), 0, 0, 0.5)

    def test_known_partial_overlap(self):
        pred = np.array([[1, 1, 0, 0]], np.uint8)
        gt = np.array([[0, 1, 1, 0]], np.uint8)
        self.assert_scores(evaluate(pred, gt), 1 / 3, 0.5, 0.5)

    def test_0_255_masks_equal_0_1_masks(self):
        self.assert_scores(evaluate(half_mask(1), half_mask(255)), 1, 1, 1)
        self.assertEqual(iou_score(half_mask(255), half_mask(255)), 1)
        self.assertEqual(dice_score(half_mask(255), half_mask(255)), 1)

    def test_threshold_boundary(self):
        np.testing.assert_array_equal(
            to_binary(np.array([[0, 1, 127, 128, 255]], np.uint8)), [[0, 0, 0, 1, 1]])

    def test_ambiguous_label_mask(self):
        self.assertTrue(is_ambiguous(half_mask(2)))
        for value in (0, 1, 255):
            self.assertFalse(is_ambiguous(half_mask(value)))

    def test_different_size_uses_nearest_neighbor(self):
        self.assert_scores(evaluate(half_mask(1, 8), half_mask(255, 16)), 1, 1, 1)


if __name__ == "__main__":
    unittest.main()
