"""Kéo giãn, cân bằng histogram thủ công và CLAHE."""

import cv2
import numpy as np

from histogram import cumulative_histogram, histogram_gray


def _validate_image(image):
    if not isinstance(image, np.ndarray) or image.size == 0:
        raise ValueError("Ảnh đầu vào không hợp lệ hoặc rỗng.")
    if image.dtype != np.uint8:
        raise TypeError("Ảnh đầu vào phải có kiểu uint8.")
    if image.ndim not in (2, 3) or (image.ndim == 3 and image.shape[2] != 3):
        raise ValueError("Chỉ hỗ trợ ảnh xám hoặc ảnh màu 3 kênh.")


def _stretch_channel(channel):
    low = 255
    high = 0
    for pixel in channel.flat:
        value = int(pixel)
        if value < low:
            low = value
        if value > high:
            high = value
    if high == low:
        return channel.copy()
    lookup = np.empty(256, dtype=np.uint8)
    for value in range(256):
        mapped = int((value - low) * 255.0 / (high - low) + 0.5)
        lookup[value] = min(255, max(0, mapped))
    return lookup[channel]


def histogram_stretching(image):
    """Kéo giãn ảnh xám; ảnh màu chỉ kéo giãn độ sáng V trong HSV."""
    _validate_image(image)
    if image.ndim == 2:
        return _stretch_channel(image)
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    hsv[:, :, 2] = _stretch_channel(hsv[:, :, 2])
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)


def _equalize_channel(channel):
    hist = histogram_gray(channel)
    cdf = cumulative_histogram(hist)
    first_level = -1
    occupied_levels = 0
    for level, count in enumerate(hist):
        if count > 0:
            if first_level < 0:
                first_level = level
            occupied_levels += 1
    if occupied_levels <= 1:
        return channel.copy()
    cdf_min = int(cdf[first_level])
    denominator = channel.size - cdf_min
    if denominator <= 0:
        return channel.copy()
    lookup = np.empty(256, dtype=np.uint8)
    for level in range(256):
        mapped = int((int(cdf[level]) - cdf_min) * 255.0 / denominator + 0.5)
        lookup[level] = min(255, max(0, mapped))
    return lookup[channel]


def histogram_equalization(image):
    """Cân bằng thủ công bằng histogram -> CDF -> LUT; màu chỉ xử lý độ sáng Y."""
    _validate_image(image)
    if image.ndim == 2:
        return _equalize_channel(image)
    ycrcb = cv2.cvtColor(image, cv2.COLOR_BGR2YCrCb)
    ycrcb[:, :, 0] = _equalize_channel(ycrcb[:, :, 0])
    return cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2BGR)


def _clahe_channel(channel, clip_limit, tile_grid_size):
    """Clip histogram mỗi tile, tạo LUT CDF rồi nội suy bilinear giữa các tile."""
    height, width = channel.shape
    rows = min(tile_grid_size, height)
    columns = min(tile_grid_size, width)
    maps = np.empty((rows, columns, 256), dtype=np.uint8)

    for tile_y in range(rows):
        y_start = tile_y * height // rows
        y_end = (tile_y + 1) * height // rows
        for tile_x in range(columns):
            x_start = tile_x * width // columns
            x_end = (tile_x + 1) * width // columns
            tile = channel[y_start:y_end, x_start:x_end]
            tile_size = tile.size
            histogram = histogram_gray(tile)
            clip_threshold = max(int(clip_limit * tile_size / 256.0), 1)

            excess = 0
            for level in range(256):
                if histogram[level] > clip_threshold:
                    excess += int(histogram[level]) - clip_threshold
                    histogram[level] = clip_threshold

            quotient, remainder = divmod(excess, 256)
            for level in range(256):
                histogram[level] += quotient
            for extra_index in range(remainder):
                level = extra_index * 256 // remainder
                histogram[level] += 1

            cumulative = cumulative_histogram(histogram)
            for level in range(256):
                mapped = int(int(cumulative[level]) * 255.0 / tile_size + 0.5)
                maps[tile_y, tile_x, level] = min(255, mapped)

    # Mỗi pixel nhận nội suy bilinear từ bốn LUT của các tile lân cận.
    x_positions = (np.arange(width, dtype=np.float64) + 0.5) * columns / width - 0.5
    y_positions = (np.arange(height, dtype=np.float64) + 0.5) * rows / height - 0.5
    x_positions = np.clip(x_positions, 0.0, columns - 1.0)
    y_positions = np.clip(y_positions, 0.0, rows - 1.0)
    x0 = np.floor(x_positions).astype(np.intp)
    y0 = np.floor(y_positions).astype(np.intp)
    x1 = np.minimum(x0 + 1, columns - 1)
    y1 = np.minimum(y0 + 1, rows - 1)
    wx = x_positions - x0
    wy = y_positions - y0
    result = np.empty_like(channel)

    for y in range(height):
        pixels = channel[y]
        top_left = maps[y0[y], x0, pixels].astype(np.float64)
        top_right = maps[y0[y], x1, pixels].astype(np.float64)
        bottom_left = maps[y1[y], x0, pixels].astype(np.float64)
        bottom_right = maps[y1[y], x1, pixels].astype(np.float64)
        top = top_left * (1.0 - wx) + top_right * wx
        bottom = bottom_left * (1.0 - wx) + bottom_right * wx
        interpolated = top * (1.0 - wy[y]) + bottom * wy[y]
        result[y] = np.clip(interpolated + 0.5, 0, 255).astype(np.uint8)
    return result


def clahe(image, clip_limit=2.0, tile_grid_size=8):
    """CLAHE tự cài đặt cho ảnh xám hoặc kênh sáng Y của ảnh màu."""
    _validate_image(image)
    clip_limit = float(clip_limit)
    tile_grid_size = int(tile_grid_size)
    if clip_limit <= 0 or tile_grid_size <= 0:
        raise ValueError("Clip Limit và Tile Grid Size phải lớn hơn 0.")
    if image.ndim == 2:
        return _clahe_channel(image, clip_limit, tile_grid_size)
    ycrcb = cv2.cvtColor(image, cv2.COLOR_BGR2YCrCb)
    ycrcb[:, :, 0] = _clahe_channel(ycrcb[:, :, 0], clip_limit, tile_grid_size)
    return cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2BGR)
