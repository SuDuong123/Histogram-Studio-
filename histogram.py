"""Các phép tính histogram cài đặt bằng NumPy cho ảnh uint8."""

import cv2
import numpy as np


def _validate_image(image):
    if not isinstance(image, np.ndarray):
        raise TypeError("Ảnh phải là một NumPy array.")
    if image.size == 0:
        raise ValueError("Ảnh không được rỗng.")
    if image.dtype != np.uint8:
        raise TypeError("Ảnh đầu vào phải có kiểu uint8.")
    if image.ndim not in (2, 3) or (image.ndim == 3 and image.shape[2] != 3):
        raise ValueError("Chỉ hỗ trợ ảnh xám hoặc ảnh màu 3 kênh.")


def to_gray(image):
    """Trả về ảnh xám; ảnh màu được hiểu theo thứ tự kênh BGR của OpenCV."""
    _validate_image(image)
    if image.ndim == 2:
        return image.copy()
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def histogram_gray(image):
    """Đếm thủ công từng pixel vào 256 ô histogram."""
    _validate_image(image)
    if image.ndim != 2:
        raise ValueError("histogram_gray chỉ nhận ảnh xám.")
    histogram = np.zeros(256, dtype=np.int64)
    for pixel in image.flat:
        histogram[int(pixel)] += 1
    return histogram


def histogram_channels(image):
    """Histogram từng kênh B, G, R; ảnh xám trả về một histogram."""
    _validate_image(image)
    if image.ndim == 2:
        return {"Gray": histogram_gray(image)}
    channels = {}
    for index, name in enumerate(("B", "G", "R")):
        histogram = np.zeros(256, dtype=np.int64)
        for pixel in image[:, :, index].flat:
            histogram[int(pixel)] += 1
        channels[name] = histogram
    return channels


def normalized_histogram(histogram):
    """Chuẩn hóa thủ công từng bin theo tổng số pixel."""
    values = np.asarray(histogram)
    if values.ndim != 1:
        raise ValueError("Histogram phải là mảng một chiều.")
    total = 0.0
    for count in values:
        total += float(count)
    if total <= 0:
        raise ValueError("Histogram phải là mảng một chiều có tổng lớn hơn 0.")
    normalized = np.empty(values.shape, dtype=np.float64)
    for index, count in enumerate(values):
        normalized[index] = float(count) / total
    return normalized


def cumulative_histogram(histogram):
    """Tính CDF bằng vòng lặp cộng dồn từng bin, không gọi np.cumsum."""
    values = np.asarray(histogram)
    if values.ndim != 1:
        raise ValueError("Histogram phải là mảng một chiều.")
    result = np.empty(values.shape, dtype=np.result_type(values.dtype, np.int64))
    running_total = 0
    for index, count in enumerate(values):
        running_total += count
        result[index] = running_total
    return result


def image_histograms(image, mode="count", channel_mode="rgb"):
    """Tính dữ liệu biểu đồ cho ảnh xám hoặc các kênh BGR / độ sáng."""
    _validate_image(image)
    selected = image if image.ndim == 2 or channel_mode == "rgb" else to_gray(image)
    histograms = histogram_channels(selected)
    if mode == "normalized":
        return {key: normalized_histogram(value) for key, value in histograms.items()}
    if mode == "cumulative":
        return {key: cumulative_histogram(value) for key, value in histograms.items()}
    if mode != "count":
        raise ValueError("Chế độ histogram không hợp lệ.")
    return histograms
