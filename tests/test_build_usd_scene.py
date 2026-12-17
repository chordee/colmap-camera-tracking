import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from pxr import Usd, UsdGeom

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from build_usd_scene import build_usd_scene

W, H = 1920, 1080
FL_X, FL_Y, CX, CY = 1500.0, 1520.0, 1010.0, 470.0
# World-space positions in COLMAP convention (X right, Y down, Z forward).
POINTS = {7: (0.5, -0.3, 6.0), 3: (-1.0, 0.8, 9.0), 12: (2.0, 1.0, 12.0)}
CAMERA_X = {1: 0.0, 2: 0.5}


class TestBuildUsdScene(unittest.TestCase):
    def setUp(self):
        tmp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(tmp_dir.cleanup)
        tmp = Path(tmp_dir.name)
        self.tmp = tmp

        frames = []
        for num, x in CAMERA_X.items():
            c2w = np.diag([1.0, -1.0, -1.0, 1.0])
            c2w[0, 3] = x
            frames.append({"file_path": f"images_undistorted/frame_{num:06d}.jpg", "transform_matrix": c2w.tolist()})
        json_path = tmp / "transforms_undistorted.json"
        json_path.write_text(json.dumps({
            "w": W, "h": H, "sensor_w": 1800, "fl_x": FL_X, "fl_y": FL_Y, "cx": CX, "cy": CY, "frames": frames,
        }))
        points_path = tmp / "points3D.txt"
        points_path.write_text("# comment\n" + "".join(
            f"{i} {x} {y} {z} 255 0 0 0.5 1 0 2 4\n" for i, (x, y, z) in POINTS.items()
        ))

        output = tmp / "scene.usdc"
        build_usd_scene(str(json_path), str(points_path), str(output), fps=23.976, sensor_width_mm=36.0)
        self.stage = Usd.Stage.Open(str(output))
        self.camera = UsdGeom.Camera(self.stage.GetPrimAtPath("/Track/Camera"))
        self.trackers = UsdGeom.Points(self.stage.GetPrimAtPath("/Track/Trackers"))

    def test_trackers_project_to_their_pixels(self):
        ids = list(self.trackers.GetIdsAttr().Get())
        self.assertEqual(sorted(ids), sorted(POINTS))
        for num, cam_x in CAMERA_X.items():
            frustum = self.camera.GetCamera(num).frustum
            view_proj = np.array(frustum.ComputeViewMatrix() * frustum.ComputeProjectionMatrix())
            for point_id, position in zip(ids, self.trackers.GetPointsAttr().Get()):
                clip = np.append(np.array(position), 1.0) @ view_proj
                pixel = ((clip[0] / clip[3] + 1) / 2 * W, (1 - clip[1] / clip[3]) / 2 * H)
                x, y, z = POINTS[point_id]
                expected = (FL_X * (x - cam_x) / z + CX, FL_Y * y / z + CY)
                np.testing.assert_allclose(pixel, expected, atol=1e-2)

    def test_focal_length_is_physical(self):
        # USD lens values are tenths of a scene unit.
        unit_mm = UsdGeom.GetStageMetersPerUnit(self.stage) * 1000 / 10
        self.assertAlmostEqual(self.camera.GetFocalLengthAttr().Get() * unit_mm, 1500 / 1800 * 36.0, places=4)

    def test_timing(self):
        self.assertAlmostEqual(self.stage.GetTimeCodesPerSecond(), 23.976)
        self.assertEqual((self.stage.GetStartTimeCode(), self.stage.GetEndTimeCode()), (1, 2))

    def test_empty_solve_is_rejected(self):
        empty = self.tmp / "empty.txt"
        empty.write_text("# Number of points: 0\n")
        output = self.tmp / "empty.usdc"
        with self.assertRaises(ValueError):
            build_usd_scene(str(self.tmp / "transforms_undistorted.json"), str(empty), str(output), fps=24)
        self.assertFalse(output.exists())

    def test_quality_primvars(self):
        primvars = UsdGeom.PrimvarsAPI(self.trackers)
        self.assertEqual(list(primvars.GetPrimvar("reprojError").Get()), [0.5] * 3)
        self.assertEqual(list(primvars.GetPrimvar("trackLength").Get()), [2] * 3)


if __name__ == "__main__":
    unittest.main()
