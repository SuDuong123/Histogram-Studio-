"""Sinh sáu ảnh kiểm thử tổng hợp, kết quả xử lý và histogram trước/sau."""

import csv
import sys
from pathlib import Path

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")

import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from enhancement import clahe, histogram_equalization, histogram_stretching
from evaluation import compare_images
from histogram import histogram_channels
from threshold import otsu_threshold


def _color_from_brightness(brightness):
    brightness = brightness.astype(np.float32)
    blue = np.clip(brightness * 0.72, 0, 255)
    green = np.clip(brightness * 0.88, 0, 255)
    return np.stack((blue, green, brightness), axis=2).astype(np.uint8)


def _build_cases():
    yy, xx = np.indices((256, 256))
    pattern = ((xx // 16 + yy // 16) % 8).astype(np.uint8)
    cases = []

    low_contrast = 82 + pattern * 2
    cases.append(
        {
            "name": "01_mau_tuong_phan_thap",
            "title": "Ảnh màu tương phản thấp",
            "image": _color_from_brightness(low_contrast),
            "operation": "Kéo giãn histogram",
            "process": histogram_stretching,
            "note": "Kéo dải độ sáng hẹp rộng hơn; kiểm tra sự thay đổi của histogram và màu.",
        }
    )

    bright = 216 + pattern * 5
    cases.append(
        {
            "name": "02_mau_do_sang_cao",
            "title": "Ảnh màu độ sáng cao",
            "image": _color_from_brightness(bright),
            "operation": "Cân bằng histogram",
            "process": histogram_equalization,
            "note": "Histogram độ sáng ban đầu tập trung vùng cao; cân bằng lại phân bố sáng.",
        }
    )

    dark = 12 + pattern * 3
    cases.append(
        {
            "name": "03_mau_do_sang_thap",
            "title": "Ảnh màu độ sáng thấp",
            "image": _color_from_brightness(dark),
            "operation": "CLAHE (clip=2, tile=8)",
            "process": lambda image: clahe(image, clip_limit=2.0, tile_grid_size=8),
            "note": "CLAHE tăng tương phản cục bộ; đối chiếu mức sáng và khả năng lộ nhiễu.",
        }
    )

    gray_low_contrast = (104 + pattern * 2).astype(np.uint8)
    cases.append(
        {
            "name": "04_xam_tuong_phan_thap",
            "title": "Ảnh xám tương phản thấp",
            "image": gray_low_contrast,
            "operation": "Kéo giãn histogram",
            "process": histogram_stretching,
            "note": "Dải mức xám hẹp được ánh xạ về gần toàn khoảng 0–255.",
        }
    )

    illumination = np.tile(np.linspace(24, 180, 256, dtype=np.float32), (256, 1))
    uneven_gray = np.clip(illumination + (yy % 13) * 1.8, 0, 255).astype(np.uint8)
    cases.append(
        {
            "name": "05_xam_chieu_sang_khong_deu",
            "title": "Ảnh xám chiếu sáng không đều",
            "image": uneven_gray,
            "operation": "CLAHE (clip=2, tile=8)",
            "process": lambda image: clahe(image, clip_limit=2.0, tile_grid_size=8),
            "note": "CLAHE cân bằng theo vùng; quan sát chi tiết cục bộ và vùng chuyển tiếp.",
        }
    )

    bimodal = np.full((256, 256), 38, dtype=np.uint8)
    bimodal[64:192, 64:192] = 205
    cases.append(
        {
            "name": "06_otsu_hai_lop",
            "title": "Ảnh hai lớp phù hợp Otsu",
            "image": bimodal,
            "operation": "Otsu Thresholding",
            "process": otsu_threshold,
            "note": "Histogram có hai cụm; kiểm tra ngưỡng và vùng nhị phân tách được.",
        }
    )
    return cases


def _write_image(path, image):
    success, encoded = cv2.imencode(".png", image)
    if not success:
        raise OSError("Không mã hóa được ảnh: {}".format(path))
    encoded.tofile(str(path))


def _plot_histogram(axis, image, title):
    colors = {"B": "#3572b0", "G": "#25823b", "R": "#d43f3a", "Gray": "#7552a3"}
    for channel, histogram in histogram_channels(image).items():
        axis.plot(
            np.arange(256),
            histogram,
            color=colors[channel],
            linewidth=1.1,
            label=channel,
        )
    axis.set_title(title)
    axis.set_xlabel("Mức cường độ (0–255)")
    axis.set_ylabel("Số pixel")
    axis.set_xlim(0, 255)
    axis.grid(alpha=0.2)
    axis.legend(loc="best")


def generate(output_directory=None):
    output = Path(output_directory) if output_directory else Path(__file__).parent / "results"
    output.mkdir(parents=True, exist_ok=True)
    report_rows = []

    for case in _build_cases():
        original = case["image"]
        original_copy = original.copy()
        operation = case["process"]
        threshold = ""
        if case["name"].startswith("06_"):
            threshold, result = operation(original)
        else:
            result = operation(original)
        if not np.array_equal(original, original_copy):
            raise AssertionError("Thuật toán đã làm thay đổi ảnh đầu vào.")

        prefix = output / case["name"]
        _write_image(prefix.with_name(prefix.name + "_input.png"), original)
        _write_image(prefix.with_name(prefix.name + "_result.png"), result)

        figure, axes = plt.subplots(1, 2, figsize=(12, 4), tight_layout=True)
        _plot_histogram(axes[0], original, "Trước xử lý: " + case["title"])
        _plot_histogram(axes[1], result, "Sau xử lý: " + case["operation"])
        figure.savefig(prefix.with_name(prefix.name + "_histogram.png"), dpi=130)
        plt.close(figure)

        metrics = compare_images(original, result)
        report_rows.append(
            {
                "case": case["title"],
                "operation": case["operation"],
                "threshold_otsu": threshold,
                "mean_before": metrics["before"]["mean"],
                "mean_after": metrics["after"]["mean"],
                "std_before": metrics["before"]["std"],
                "std_after": metrics["after"]["std"],
                "entropy_before": metrics["before"]["entropy"],
                "entropy_after": metrics["after"]["entropy"],
                "psnr_db": metrics["psnr"],
                "observation": case["note"],
            }
        )
        print("{}: {}".format(case["title"], case["note"]))
        if threshold != "":
            print("  Ngưỡng Otsu: {}".format(threshold))

    report_path = output / "summary.csv"
    with report_path.open("w", newline="", encoding="utf-8-sig") as report_file:
        writer = csv.DictWriter(report_file, fieldnames=report_rows[0].keys())
        writer.writeheader()
        writer.writerows(report_rows)
    print("Đã ghi ảnh, biểu đồ và báo cáo tại: {}".format(output.resolve()))
    return output


if __name__ == "__main__":
    generate()
