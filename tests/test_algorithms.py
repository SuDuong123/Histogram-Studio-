import unittest

import cv2
import numpy as np

from enhancement import clahe, histogram_equalization, histogram_stretching
from evaluation import compare_images, image_metrics, psnr
from histogram import (
    cumulative_histogram,
    histogram_channels,
    histogram_gray,
    normalized_histogram,
)
from threshold import otsu_threshold


class HistogramTests(unittest.TestCase):
    def test_histogram_counts_and_normalization(self):
        image = np.array([[0, 0, 127], [255, 127, 255]], dtype=np.uint8)
        hist = histogram_gray(image)
        self.assertEqual(hist.shape, (256,))
        self.assertEqual(int(hist[0]), 2)
        self.assertEqual(int(hist[127]), 2)
        self.assertEqual(int(hist[255]), 2)
        normalized = normalized_histogram(hist)
        self.assertAlmostEqual(float(normalized.sum()), 1.0)
        self.assertEqual(int(cumulative_histogram(hist)[-1]), image.size)

    def test_color_channel_order_is_bgr(self):
        image = np.array([[[1, 2, 3]]], dtype=np.uint8)
        channels = histogram_channels(image)
        self.assertEqual(int(channels["B"][1]), 1)
        self.assertEqual(int(channels["G"][2]), 1)
        self.assertEqual(int(channels["R"][3]), 1)


class EnhancementTests(unittest.TestCase):
    def test_stretching_reaches_full_range(self):
        image = np.array([[50, 100, 150]], dtype=np.uint8)
        result = histogram_stretching(image)
        np.testing.assert_array_equal(result, [[0, 128, 255]])

    def test_constant_image_is_unchanged(self):
        image = np.full((4, 5), 83, dtype=np.uint8)
        np.testing.assert_array_equal(histogram_stretching(image), image)
        np.testing.assert_array_equal(histogram_equalization(image), image)

    def test_color_equalization_preserves_chroma_channels(self):
        gray = np.array([[30, 30, 80, 80], [30, 30, 80, 80]], dtype=np.uint8)
        image = np.dstack((gray, gray, gray))
        result = histogram_equalization(image)
        self.assertEqual(result.shape, image.shape)
        before_ycc = cv2.cvtColor(image, cv2.COLOR_BGR2YCrCb)
        after_ycc = cv2.cvtColor(result, cv2.COLOR_BGR2YCrCb)
        np.testing.assert_array_equal(after_ycc[:, :, 1:], before_ycc[:, :, 1:])
        self.assertFalse(np.array_equal(result, image))

    def test_clahe_supports_gray_and_color(self):
        gray = np.arange(64, dtype=np.uint8).reshape(8, 8)
        color = np.dstack((gray, gray, gray))
        enhanced = clahe(gray, tile_grid_size=2)
        self.assertEqual(enhanced.shape, gray.shape)
        self.assertFalse(np.array_equal(enhanced, gray))
        self.assertEqual(clahe(color, tile_grid_size=2).shape, color.shape)
        with self.assertRaises(ValueError):
            clahe(gray, clip_limit=0)


class OtsuAndEvaluationTests(unittest.TestCase):
    def test_otsu_separates_two_levels(self):
        image = np.array([[10, 10, 10, 200, 200, 200]], dtype=np.uint8)
        threshold, binary = otsu_threshold(image)
        self.assertEqual(threshold, 10)
        np.testing.assert_array_equal(binary, [[0, 0, 0, 255, 255, 255]])

    def test_otsu_accepts_color_and_constant_input(self):
        color = np.zeros((2, 2, 3), dtype=np.uint8)
        threshold, result = otsu_threshold(color)
        self.assertEqual(threshold, 0)
        self.assertTrue(np.all(result == 0))

    def test_metrics_and_psnr_identical_images(self):
        image = np.array([[0, 255], [0, 255]], dtype=np.uint8)
        metrics = image_metrics(image)
        self.assertAlmostEqual(metrics["mean"], 127.5)
        self.assertAlmostEqual(metrics["entropy"], 1.0)
        self.assertTrue(np.isinf(psnr(image, image.copy())))
        self.assertTrue(np.isinf(compare_images(image, image)["psnr"]))


if __name__ == "__main__":
    unittest.main()
