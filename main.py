"""BevIQ Brand Annotator — Beverage Intelligence, Simplified.

Run:  .venv\\Scripts\\python.exe main.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from PyQt5.QtWidgets import QApplication  # noqa: E402

from beviq.data.db import Database  # noqa: E402
from beviq.data.store import AnnotationStore  # noqa: E402
from beviq.ui.common import STYLE  # noqa: E402
from beviq.ui.main_window import MainWindow  # noqa: E402


def main():
    app = QApplication(sys.argv)
    app.setApplicationName("BevIQ Brand Annotator")
    app.setStyleSheet(STYLE)
    store = AnnotationStore(Database())
    window = MainWindow(store)
    window.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
