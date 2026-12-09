"""Persistence MySQL cho bộ ảnh và lịch sử các lần xử lý."""

import hashlib
import json
import os
import re
import uuid
from pathlib import Path

import cv2
import numpy as np

from evaluation import image_metrics, psnr
from histogram import histogram_channels


class MySQLRepository:
    """Lưu ảnh dưới dạng PNG trên đĩa, chỉ lưu đường dẫn và số liệu trong MySQL."""

    def __init__(self, project_root=None):
        self.project_root = Path(project_root or Path(__file__).resolve().parent)
        self.data_root = self.project_root / "data"

    @staticmethod
    def _connection():
        try:
            import mysql.connector
        except ImportError as error:
            raise RuntimeError(
                "Chưa cài mysql-connector-python. Hãy cài requirements.txt."
            ) from error

        user = os.environ.get("XLA_DB_USER", "root")
        database = os.environ.get("XLA_DB_NAME", "xla_histogram")
        if not re.fullmatch(r"[A-Za-z0-9_]+", database):
            raise ValueError("Tên database chỉ được chứa chữ, số và dấu gạch dưới.")
        connection_options = {
            "host": os.environ.get("XLA_DB_HOST", "127.0.0.1"),
            "port": int(os.environ.get("XLA_DB_PORT", "3306")),
            "user": user,
            "password": os.environ.get("XLA_DB_PASSWORD", ""),
            "connection_timeout": 5,
            "charset": "utf8mb4",
        }
        try:
            return mysql.connector.connect(database=database, **connection_options)
        except mysql.connector.Error as error:
            if getattr(error, "errno", None) != 1049:
                raise

        bootstrap_connection = mysql.connector.connect(**connection_options)
        bootstrap_cursor = None
        try:
            bootstrap_cursor = bootstrap_connection.cursor()
            bootstrap_cursor.execute(
                "CREATE DATABASE IF NOT EXISTS `{}` CHARACTER SET utf8mb4".format(
                    database
                )
            )
            bootstrap_connection.commit()
        finally:
            if bootstrap_cursor is not None:
                bootstrap_cursor.close()
            bootstrap_connection.close()
        return mysql.connector.connect(database=database, **connection_options)

    def test_connection(self):
        """Mở kết nối và xác nhận database phản hồi truy vấn."""
        connection = self._connection()
        cursor = None
        try:
            cursor = connection.cursor()
            cursor.execute("SELECT 1")
            result = cursor.fetchone()
            if result is None or result[0] != 1:
                raise RuntimeError("MySQL không trả về kết quả xác nhận kết nối.")
        finally:
            if cursor is not None:
                cursor.close()
            connection.close()

    @staticmethod
    def _histograms_json(image):
        histograms = histogram_channels(image)
        serializable = {
            channel: [int(count) for count in histogram]
            for channel, histogram in histograms.items()
        }
        return json.dumps(serializable, separators=(",", ":"))

    @staticmethod
    def _image_hash(image):
        digest = hashlib.sha256()
        digest.update(str(image.shape).encode("ascii"))
        digest.update(image.tobytes(order="C"))
        return digest.hexdigest()

    def _encode_png(self, image, target):
        success, encoded = cv2.imencode(".png", image)
        if not success:
            raise OSError("Không thể mã hóa ảnh để lưu: {}".format(target))
        target.parent.mkdir(parents=True, exist_ok=True)
        encoded.tofile(str(target))

    def _relative_path(self, path):
        return path.resolve().relative_to(self.project_root.resolve()).as_posix()

    @staticmethod
    def _create_tables(cursor):
        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS image_records (
                id BIGINT UNSIGNED NOT NULL AUTO_INCREMENT PRIMARY KEY,
                sha256 CHAR(64) NOT NULL UNIQUE,
                file_name VARCHAR(255) NOT NULL,
                original_path VARCHAR(512) NOT NULL,
                width INT UNSIGNED NOT NULL,
                height INT UNSIGNED NOT NULL,
                channels TINYINT UNSIGNED NOT NULL,
                mean_original DOUBLE NOT NULL,
                std_original DOUBLE NOT NULL,
                entropy_original DOUBLE NOT NULL,
                histogram_original_json LONGTEXT NOT NULL,
                created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
            ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
            """
        )
        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS processing_runs (
                id BIGINT UNSIGNED NOT NULL AUTO_INCREMENT PRIMARY KEY,
                image_id BIGINT UNSIGNED NOT NULL,
                method VARCHAR(40) NOT NULL,
                parameters_json LONGTEXT NOT NULL,
                result_path VARCHAR(512) NOT NULL,
                threshold_otsu SMALLINT UNSIGNED NULL,
                mean_result DOUBLE NOT NULL,
                std_result DOUBLE NOT NULL,
                entropy_result DOUBLE NOT NULL,
                psnr_db DOUBLE NULL,
                psnr_infinite BOOLEAN NOT NULL DEFAULT FALSE,
                histogram_result_json LONGTEXT NOT NULL,
                created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
                INDEX idx_processing_runs_image_created (image_id, created_at),
                CONSTRAINT fk_processing_runs_image
                    FOREIGN KEY (image_id) REFERENCES image_records(id)
                    ON DELETE CASCADE
            ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
            """
        )

    def initialize(self):
        """Tạo database nếu thiếu (cần quyền CREATE DATABASE) và tạo các bảng."""
        connection = self._connection()
        cursor = None
        try:
            cursor = connection.cursor()
            self._create_tables(cursor)
            connection.commit()
        except Exception:
            connection.rollback()
            raise
        finally:
            if cursor is not None:
                cursor.close()
            connection.close()

    def save_run(
        self,
        original,
        result,
        source_name,
        method,
        parameters=None,
        threshold_otsu=None,
        input_source="original",
    ):
        if not isinstance(original, np.ndarray) or original.size == 0:
            raise ValueError("Ảnh gốc không hợp lệ.")
        if not isinstance(result, np.ndarray) or result.size == 0:
            raise ValueError("Ảnh kết quả không hợp lệ.")
        if original.dtype != np.uint8 or result.dtype != np.uint8:
            raise TypeError("Chỉ lưu ảnh uint8.")
        if original.ndim not in (2, 3) or result.ndim not in (2, 3):
            raise ValueError("Ảnh phải là ảnh xám hoặc ảnh màu.")

        original_hash = self._image_hash(original)
        original_path = self.data_root / "originals" / (original_hash + ".png")
        if not original_path.is_file():
            self._encode_png(original, original_path)
        result_path = self.data_root / "results" / (uuid.uuid4().hex + ".png")
        self._encode_png(result, result_path)

        original_metrics = image_metrics(original)
        result_metrics = image_metrics(result)
        psnr_value = psnr(original, result)
        parameters_record = dict(parameters or {})
        parameters_record["input_source"] = input_source
        channels = 1 if original.ndim == 2 else int(original.shape[2])
        connection = None
        cursor = None
        try:
            connection = self._connection()
            cursor = connection.cursor()
            self._create_tables(cursor)
            cursor.execute(
                "SELECT id FROM image_records WHERE sha256 = %s",
                (original_hash,),
            )
            existing = cursor.fetchone()
            if existing:
                image_id = int(existing[0])
            else:
                height, width = original.shape[:2]
                cursor.execute(
                    """
                    INSERT INTO image_records (
                        sha256, file_name, original_path, width, height, channels,
                        mean_original, std_original, entropy_original,
                        histogram_original_json
                    ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                    """,
                    (
                        original_hash,
                        Path(source_name).name or "image",
                        self._relative_path(original_path),
                        width,
                        height,
                        channels,
                        original_metrics["mean"],
                        original_metrics["std"],
                        original_metrics["entropy"],
                        self._histograms_json(original),
                    ),
                )
                image_id = int(cursor.lastrowid)

            cursor.execute(
                """
                INSERT INTO processing_runs (
                    image_id, method, parameters_json, result_path, threshold_otsu,
                    mean_result, std_result, entropy_result, psnr_db, psnr_infinite,
                    histogram_result_json
                ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                """,
                (
                    image_id,
                    method,
                    json.dumps(parameters_record, ensure_ascii=False),
                    self._relative_path(result_path),
                    threshold_otsu,
                    result_metrics["mean"],
                    result_metrics["std"],
                    result_metrics["entropy"],
                    None if np.isinf(psnr_value) else psnr_value,
                    bool(np.isinf(psnr_value)),
                    self._histograms_json(result),
                ),
            )
            run_id = int(cursor.lastrowid)
            connection.commit()
            return run_id
        except Exception:
            if connection is not None:
                connection.rollback()
            if result_path.exists():
                result_path.unlink()
            raise
        finally:
            if cursor is not None:
                cursor.close()
            if connection is not None:
                connection.close()

    def list_runs(self, limit=500):
        limit = int(limit)
        if limit < 1:
            raise ValueError("Giới hạn truy vấn phải lớn hơn 0.")
        connection = self._connection()
        cursor = None
        try:
            cursor = connection.cursor(dictionary=True)
            cursor.execute(
                """
                SELECT r.id, i.file_name, r.method, r.parameters_json,
                       r.result_path, r.threshold_otsu, r.mean_result,
                       r.std_result, r.entropy_result, r.psnr_db,
                       r.psnr_infinite, r.created_at
                FROM processing_runs AS r
                JOIN image_records AS i ON i.id = r.image_id
                ORDER BY r.created_at DESC, r.id DESC
                LIMIT %s
                """,
                (limit,),
            )
            return cursor.fetchall()
        finally:
            if cursor is not None:
                cursor.close()
            connection.close()

    def load_result(self, run_id):
        connection = self._connection()
        cursor = None
        try:
            cursor = connection.cursor()
            cursor.execute(
                "SELECT result_path FROM processing_runs WHERE id = %s",
                (int(run_id),),
            )
            row = cursor.fetchone()
            if row is None:
                raise LookupError("Không tìm thấy lần xử lý trong CSDL.")
            image_path = (self.project_root / row[0]).resolve()
            if not image_path.is_relative_to(self.project_root.resolve()):
                raise ValueError("Đường dẫn ảnh trong CSDL nằm ngoài thư mục dự án.")
            if not image_path.is_file():
                raise FileNotFoundError("Không tìm thấy ảnh kết quả: {}".format(image_path))
            encoded = np.fromfile(str(image_path), dtype=np.uint8)
            image = cv2.imdecode(encoded, cv2.IMREAD_UNCHANGED)
            if image is None:
                raise OSError("Không giải mã được ảnh kết quả đã lưu.")
            return image
        finally:
            if cursor is not None:
                cursor.close()
            connection.close()
