import argparse
import json
import os
import re

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, Vt

# COLMAP/OpenCV world -> Y-up world: Rx(180), the same rotation
# build_houdini_scene.py applies to its camera and point cloud.
FLIP_YZ = np.diag([1.0, -1.0, -1.0, 1.0])

# One scene unit is declared as 1 m. USD stores focal length and aperture in
# tenths of a scene unit, so 1 mm is 0.01 of them.
METERS_PER_UNIT = 1.0
MM_TO_USD_LENS = 0.01


def frame_number(file_path):
    match = re.search(r'(\d+)', os.path.basename(file_path))
    return int(match.group(1)) if match else 0


def read_points3d(points3d_path):
    """Read COLMAP points3D.txt. Returns (ids, xyz, rgb, errors, track_lengths)."""
    ids, xyz, rgb, errors, track_lengths = [], [], [], [], []
    with open(points3d_path, "r") as f:
        for line in f:
            if line.startswith("#"):
                continue
            # POINT3D_ID X Y Z R G B ERROR (IMAGE_ID POINT2D_IDX)*
            elems = line.split()
            if not elems:
                continue
            ids.append(int(elems[0]))
            xyz.append([float(v) for v in elems[1:4]])
            rgb.append([int(v) for v in elems[4:7]])
            errors.append(float(elems[7]))
            track_lengths.append((len(elems) - 8) // 2)
    return (
        np.array(ids, dtype=np.int64),
        np.array(xyz, dtype=np.float64).reshape(-1, 3),
        np.array(rgb, dtype=np.float64).reshape(-1, 3),
        np.array(errors, dtype=np.float32),
        np.array(track_lengths, dtype=np.int32),
    )


def add_camera(stage, path, data, frames, sensor_width_mm):
    w, h = float(data["w"]), float(data["h"])
    fl_x, fl_y = float(data["fl_x"]), float(data["fl_y"])
    cx, cy = float(data["cx"]), float(data["cy"])
    # Width before the undistorted canvas was expanded, so the focal length in
    # mm stays physical. Absent from JSON files written by older versions.
    sensor_w = float(data.get("sensor_w", w))

    focal = fl_x / sensor_w * sensor_width_mm * MM_TO_USD_LENS

    cam = UsdGeom.Camera.Define(stage, path)
    cam.CreateFocalLengthAttr(focal)
    cam.CreateHorizontalApertureAttr(w / fl_x * focal)
    cam.CreateVerticalApertureAttr(h / fl_y * focal)
    cam.CreateHorizontalApertureOffsetAttr((w / 2 - cx) / fl_x * focal)
    cam.CreateVerticalApertureOffsetAttr((cy - h / 2) / fl_y * focal)
    # The solve has no real-world scale, so USD's default near clip of 1 unit
    # can cut into the scene.
    cam.CreateClippingRangeAttr(Gf.Vec2f(0.01, 100000.0))

    xform = cam.AddTransformOp()
    for frame in frames:
        # USD matrices are row-major with row vectors, hence the transpose.
        matrix = (FLIP_YZ @ np.array(frame["transform_matrix"], dtype=np.float64)).T
        xform.Set(Gf.Matrix4d(matrix.tolist()), frame_number(frame["file_path"]))


def add_trackers(stage, path, points3d_path, frames):
    ids, xyz, rgb, errors, track_lengths = read_points3d(points3d_path)
    # COLMAP exits successfully even when a failed solve leaves no points.
    if len(ids) == 0:
        raise ValueError(f"No 3D points in {points3d_path}: the COLMAP solve failed")
    positions = xyz @ FLIP_YZ[:3, :3]

    points = UsdGeom.Points.Define(stage, path)
    points.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(positions.astype(np.float32)))
    points.CreateIdsAttr(Vt.Int64Array.FromNumpy(ids))

    # Scale the display width to the scene, whose units are arbitrary.
    first_cam = (FLIP_YZ @ np.array(frames[0]["transform_matrix"]))[:3, 3]
    width = 0.002 * float(np.median(np.linalg.norm(positions - first_cam, axis=1)))
    points.CreateWidthsAttr([width])
    points.SetWidthsInterpolation(UsdGeom.Tokens.constant)
    points.CreateExtentAttr(
        UsdGeom.Points.ComputeExtent(points.GetPointsAttr().Get(), points.GetWidthsAttr().Get())
    )

    # displayColor is linear; COLMAP samples it from sRGB JPGs.
    linear_rgb = ((rgb / 255.0) ** 2.2).astype(np.float32)
    points.CreateDisplayColorPrimvar(UsdGeom.Tokens.vertex).Set(Vt.Vec3fArray.FromNumpy(linear_rgb))

    primvars = UsdGeom.PrimvarsAPI(points)
    primvars.CreatePrimvar(
        "reprojError", Sdf.ValueTypeNames.FloatArray, UsdGeom.Tokens.vertex
    ).Set(Vt.FloatArray.FromNumpy(errors))
    primvars.CreatePrimvar(
        "trackLength", Sdf.ValueTypeNames.IntArray, UsdGeom.Tokens.vertex
    ).Set(Vt.IntArray.FromNumpy(track_lengths))
    return len(ids)


def build_usd_scene(json_path, points3d_path, output_path, fps, sensor_width_mm=36.0):
    with open(json_path, "r") as f:
        data = json.load(f)
    frames = sorted(data["frames"], key=lambda fr: frame_number(fr["file_path"]))
    if not frames:
        raise ValueError(f"No frames found in {json_path}")

    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.y)
    UsdGeom.SetStageMetersPerUnit(stage, METERS_PER_UNIT)
    stage.SetTimeCodesPerSecond(fps)
    stage.SetFramesPerSecond(fps)
    stage.SetStartTimeCode(frame_number(frames[0]["file_path"]))
    stage.SetEndTimeCode(frame_number(frames[-1]["file_path"]))

    root = UsdGeom.Xform.Define(stage, "/Track")
    stage.SetDefaultPrim(root.GetPrim())
    add_camera(stage, "/Track/Camera", data, frames, sensor_width_mm)
    num_points = add_trackers(stage, "/Track/Trackers", points3d_path, frames)

    stage.Export(output_path)
    print(f"USD scene written: {output_path} ({len(frames)} frames @ {fps:g} fps, {num_points} trackers)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build a USD scene (animated camera + trackers) without Houdini")
    parser.add_argument("json_path",     help="Path to transforms_undistorted.json")
    parser.add_argument("points3d_path", help="Path to COLMAP points3D.txt")
    parser.add_argument("output_path",   help="Path for the output .usd / .usda / .usdc file")
    parser.add_argument("--fps", type=float, default=24.0, help="Frame rate of the footage (default: 24)")
    parser.add_argument("--sensor_width_mm", type=float, default=36.0,
                        help="Physical sensor width in mm (default: 36.0 full-frame)")
    args = parser.parse_args()
    build_usd_scene(args.json_path, args.points3d_path, args.output_path, args.fps, args.sensor_width_mm)
