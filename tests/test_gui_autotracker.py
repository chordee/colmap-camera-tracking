import os
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QCoreApplication
from PySide6.QtWidgets import QApplication

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from gui_autotracker import MainWindow

# Runs the worker as a child process, the way run_autotracker.py runs COLMAP.
PARENT = "import subprocess, sys; subprocess.run([sys.executable, '-c', sys.argv[1], sys.argv[2]])"
# Rewrites a file until it is killed. Gives up after 60 s so a failed test leaves nothing behind.
WORKER = (
    "import sys, time\n"
    "for n in range(600):\n"
    "    open(sys.argv[1], 'w').write(str(n))\n"
    "    time.sleep(0.1)\n"
)


class TestRunProcess(unittest.TestCase):
    app: QCoreApplication

    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.window = MainWindow()

    def start(self, *cmd):
        with mock.patch.object(self.window, "_build_command", return_value=list(cmd)):
            self.window.start_btn.click()

    def wait_for(self, condition, timeout=20):
        deadline = time.monotonic() + timeout
        while not condition():
            self.assertLess(time.monotonic(), deadline, "timed out")
            self.app.processEvents()
            time.sleep(0.02)

    def test_child_gets_the_full_environment(self):
        code = "import os; print('marker', os.environ.get('GUI_TEST_MARKER'), os.environ.get('PYTHONUNBUFFERED'))"
        with mock.patch.dict(os.environ, {"GUI_TEST_MARKER": "inherited"}):
            self.start(sys.executable, "-c", code)
            self.wait_for(self.window.start_btn.isEnabled)
        self.assertIn("marker inherited 1", self.window.log.toPlainText())

    def test_stop_ends_the_tools_started_by_the_script(self):
        with tempfile.TemporaryDirectory() as tmp:
            heartbeat = Path(tmp, "heartbeat")
            self.start(sys.executable, "-c", PARENT, WORKER, str(heartbeat))
            self.wait_for(heartbeat.exists)
            self.window.stop_btn.click()
            self.wait_for(self.window.start_btn.isEnabled)
            time.sleep(0.5)
            last = heartbeat.read_text()
            time.sleep(1)
            self.assertEqual(heartbeat.read_text(), last, "the worker is still running")

    def test_can_start_again_after_a_failed_start(self):
        self.start("no-such-program")
        self.wait_for(self.window.start_btn.isEnabled, timeout=5)
        self.assertFalse(self.window.stop_btn.isEnabled())
        self.start(sys.executable, "-c", "print('second run')")
        self.wait_for(self.window.start_btn.isEnabled)
        self.assertIn("second run", self.window.log.toPlainText())


if __name__ == "__main__":
    unittest.main()
