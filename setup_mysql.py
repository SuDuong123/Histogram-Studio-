"""Khởi tạo database và các bảng MySQL cho Histogram Studio."""

import sys

from database import MySQLRepository


def main():
    try:
        MySQLRepository().initialize()
    except Exception as error:
        print("Không khởi tạo được MySQL: {}".format(error), file=sys.stderr)
        return 1
    print("Đã khởi tạo database và các bảng cho Histogram Studio.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
