"""Điểm khởi chạy ứng dụng Histogram Studio."""

import sys

from PyQt5.QtWidgets import QApplication

from gui import MainWindow


def main():
    app = QApplication(sys.argv)
    app.setApplicationName("Histogram Studio")
    window = MainWindow()
    window.show()
    return app.exec_()


if __name__ == "__main__":
    sys.exit(main())
