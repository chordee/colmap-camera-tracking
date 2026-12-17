import contextlib
import io
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import autotracker
import batch_run
import run_autotracker


class TempDirTest(unittest.TestCase):
    def setUp(self):
        tmp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(tmp_dir.cleanup)
        self.tmp = Path(tmp_dir.name)

    def write_frames(self, folder, width, height, count=2):
        folder.mkdir(parents=True)
        for n in range(1, count + 1):
            cv2.imwrite(str(folder / f"frame_{n:06d}.jpg"), np.full((height, width, 3), 128, np.uint8))

    def run_main(self, module, *args):
        """Run a script's main() with these arguments and return its exit code."""
        argv = [module.__name__, *map(str, args)]
        with mock.patch.object(sys, "argv", argv), contextlib.redirect_stdout(io.StringIO()):
            try:
                module.main()
            except SystemExit as e:
                return e.code or 0
        return 0


class TestAutotracker(TempDirTest):
    def test_empty_input_does_not_wait_for_a_key(self):
        (self.tmp / "in").mkdir()
        cmd = [sys.executable, str(ROOT / "autotracker.py"), str(self.tmp / "in"), str(self.tmp / "out")]
        # The GUI leaves stdin open and never writes to it.
        with subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL) as proc:
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                proc.kill()
                self.fail("autotracker.py is waiting for input")

    def test_each_video_gets_its_own_camera_params(self):
        self.write_frames(self.tmp / "in" / "a", 200, 100)
        self.write_frames(self.tmp / "in" / "b", 400, 300)
        commands = []

        def record(cmd, *args, **kwargs):
            commands.append(cmd)
            return True

        with mock.patch.object(autotracker, "run_command", record):
            self.run_main(autotracker, self.tmp / "in", self.tmp / "out", "--focal_length_mm", 36,
                          "--extra_fe", '{"SiftExtraction.max_num_features": 4096}')
        params = [cmd[cmd.index("--ImageReader.camera_params") + 1] for cmd in commands if "feature_extractor" in cmd]
        self.assertEqual(params, ["200.0,100.0,50.0,0", "400.0,200.0,150.0,0"])

    def test_failed_scene_is_reported_in_the_exit_code(self):
        self.write_frames(self.tmp / "in" / "a", 200, 100)
        with mock.patch.object(autotracker, "run_command", return_value=False):
            code = self.run_main(autotracker, self.tmp / "in", self.tmp / "out")
        self.assertEqual(code, autotracker.EXIT_SCENES_FAILED)

    def test_mapper_without_a_model_is_a_failure(self):
        self.write_frames(self.tmp / "in" / "a", 200, 100)
        with mock.patch.object(autotracker, "run_command", return_value=True):
            code = self.run_main(autotracker, self.tmp / "in", self.tmp / "out")
        self.assertEqual(code, autotracker.EXIT_SCENES_FAILED)


class TestRunAutotracker(TempDirTest):
    def setUp(self):
        super().setUp()
        for scene in ("good", "bad"):
            model = self.tmp / "out" / scene / "sparse" / "0"
            model.mkdir(parents=True)
            (model / "cameras.bin").touch()
            (model / "points3D.txt").touch()
            (self.tmp / "out" / scene / "points3D.ply").touch()
            # Left over from an earlier run.
            (self.tmp / "out" / scene / "undistort").mkdir()
            (self.tmp / "out" / scene / "undistort" / "transforms_undistorted.json").touch()

    def run_pipeline(self, *args, fail=None, returncode=1):
        """Run the pipeline with every step faked. ``fail`` picks the commands that fail."""
        commands = []

        def fake_run(cmd, check=False, cwd=None, **kwargs):
            commands.append(cmd)
            failed = fail is not None and fail(" ".join(cmd))
            if "colmap2nerf.py" in " ".join(cmd) and not failed:
                Path(cwd, cmd[cmd.index("--out") + 1]).touch()
            if failed and check:
                raise subprocess.CalledProcessError(returncode, cmd)
            return subprocess.CompletedProcess(cmd, returncode if failed else 0)

        with mock.patch("subprocess.run", fake_run):
            code = self.run_main(run_autotracker, self.tmp / "in", self.tmp / "out", *args)
        return code, commands

    def scenes_built_by(self, script, commands):
        return {scene for scene in ("good", "bad") for cmd in commands
                if script in " ".join(cmd) and f"{os.sep}{scene}{os.sep}undistort" in " ".join(cmd)}

    def test_success(self):
        code, commands = self.run_pipeline("--skip-houdini")
        self.assertEqual(code, 0)
        self.assertEqual(self.scenes_built_by("build_usd_scene.py", commands), {"good", "bad"})

    def test_failed_undistortion_stops_that_scene_only(self):
        hfs = self.tmp / "hfs" / "bin"
        hfs.mkdir(parents=True)
        (hfs / ("hython.exe" if sys.platform == "win32" else "hython")).touch()
        code, commands = self.run_pipeline(
            "--hfs", hfs.parent, fail=lambda cmd: "undistortionNerf" in cmd and "bad_transforms" in cmd)
        self.assertEqual(code, 1)
        self.assertEqual(self.scenes_built_by("build_usd_scene.py", commands), {"good"})
        self.assertEqual(self.scenes_built_by("build_houdini_scene.py", commands), {"good"})

    def test_failed_export_is_reported_in_the_exit_code(self):
        for step in ("model_converter", "colmap2nerf.py", "build_usd_scene.py"):
            with self.subTest(step):
                code, _ = self.run_pipeline("--skip-houdini", fail=lambda cmd: step in cmd)
                self.assertEqual(code, 1)

    def test_missing_points_are_reported_in_the_exit_code(self):
        (self.tmp / "out" / "bad" / "sparse" / "0" / "points3D.txt").unlink()
        code, commands = self.run_pipeline("--skip-houdini")
        self.assertEqual(code, 1)
        self.assertEqual(self.scenes_built_by("build_usd_scene.py", commands), {"good"})

    def test_failed_video_does_not_stop_the_other_scenes(self):
        code, commands = self.run_pipeline(
            "--skip-houdini", fail=lambda cmd: f"{os.sep}autotracker.py" in cmd,
            returncode=autotracker.EXIT_SCENES_FAILED)
        self.assertEqual(code, 1)
        self.assertEqual(self.scenes_built_by("build_usd_scene.py", commands), {"good", "bad"})

    def test_hython_is_found_on_path(self):
        hython = self.tmp / "bin" / ("hython.exe" if sys.platform == "win32" else "hython")
        hython.parent.mkdir()
        hython.touch(mode=0o755)
        with mock.patch.dict(os.environ, {"PATH": str(hython.parent)}):
            code, commands = self.run_pipeline()
        self.assertEqual(code, 0)
        used = {os.path.normcase(cmd[0]) for cmd in commands if "build_houdini_scene.py" in " ".join(cmd)}
        self.assertEqual(used, {os.path.normcase(str(hython))})

    def test_missing_hython_is_reported_in_the_exit_code(self):
        with mock.patch.dict(os.environ, {"PATH": str(self.tmp)}):
            code, _ = self.run_pipeline()
        self.assertEqual(code, 1)


class TestBatchRun(TempDirTest):
    def test_failed_folder_is_reported_after_running_the_rest(self):
        (self.tmp / "a").mkdir()
        (self.tmp / "b").mkdir()
        error = subprocess.CalledProcessError(1, "run_autotracker.py")
        with mock.patch("subprocess.run", side_effect=[error, None]) as run:
            code = self.run_main(batch_run, self.tmp)
        self.assertEqual(run.call_count, 2)
        self.assertEqual(code, 1)


if __name__ == "__main__":
    unittest.main()
