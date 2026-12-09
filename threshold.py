"""Phân ngưỡng Otsu với bước tìm ngưỡng tự cài đặt."""

import numpy as np

from histogram import histogram_gray, to_gray


def otsu_threshold(image):
    """Trả về (ngưỡng, ảnh nhị phân) bằng cách cực đại hóa phương sai liên lớp."""
    gray = to_gray(image)
    hist = histogram_gray(gray)
    total = gray.size
    total_sum = 0
    for level in range(256):
        total_sum += level * int(hist[level])

    background_weight = 0
    background_sum = 0
    best_variance = -1.0
    threshold = 0
    for level in range(255):
        background_weight += int(hist[level])
        background_sum += level * int(hist[level])
        foreground_weight = total - background_weight
        if background_weight == 0 or foreground_weight == 0:
            continue
        mean_background = background_sum / background_weight
        mean_foreground = (total_sum - background_sum) / foreground_weight
        difference = mean_background - mean_foreground
        between_variance = (
            background_weight * foreground_weight * difference * difference
        )
        if between_variance > best_variance:
            best_variance = between_variance
            threshold = level

    # Nếu ảnh đồng nhất thì không tồn tại hai lớp hợp lệ; dùng ngưỡng 0.
    binary = np.empty_like(gray)
    for index, pixel in enumerate(gray.flat):
        binary.flat[index] = 255 if int(pixel) > threshold else 0
    return threshold, binary
