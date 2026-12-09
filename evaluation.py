"""Các chỉ số thống kê và so sánh ảnh trước/sau xử lý, tính bằng vòng lặp."""

import math

from histogram import histogram_gray, to_gray


def image_metrics(image):
    """Tự tính Mean, độ lệch chuẩn dân số và entropy trên ảnh xám/độ sáng."""
    gray = to_gray(image)
    hist = histogram_gray(gray)
    pixels = gray.size
    intensity_sum = 0
    for pixel in gray.flat:
        intensity_sum += int(pixel)
    mean = intensity_sum / pixels

    squared_deviation_sum = 0.0
    for pixel in gray.flat:
        difference = int(pixel) - mean
        squared_deviation_sum += difference * difference
    standard_deviation = math.sqrt(squared_deviation_sum / pixels)

    entropy = 0.0
    for count in hist:
        if count > 0:
            probability = int(count) / pixels
            entropy -= probability * math.log2(probability)
    return {
        "mean": float(mean),
        "std": float(standard_deviation),
        "entropy": float(entropy),
        "pixels": int(pixels),
        "height": int(gray.shape[0]),
        "width": int(gray.shape[1]),
    }


def psnr(reference, candidate):
    """PSNR trên ảnh xám; trả về vô cùng khi hai ảnh giống hệt nhau."""
    reference_gray = to_gray(reference)
    candidate_gray = to_gray(candidate)
    if reference_gray.shape != candidate_gray.shape:
        raise ValueError("Hai ảnh phải có cùng kích thước để tính PSNR.")
    squared_error_sum = 0
    for reference_pixel, candidate_pixel in zip(reference_gray.flat, candidate_gray.flat):
        difference = int(reference_pixel) - int(candidate_pixel)
        squared_error_sum += difference * difference
    mse = squared_error_sum / reference_gray.size
    if mse == 0:
        return math.inf
    return float(10.0 * math.log10((255.0 ** 2) / mse))


def compare_images(reference, candidate):
    """Tổng hợp metric ảnh gốc, ảnh kết quả và PSNR tương đối so với ảnh gốc."""
    before = image_metrics(reference)
    after = image_metrics(candidate)
    return {"before": before, "after": after, "psnr": psnr(reference, candidate)}
