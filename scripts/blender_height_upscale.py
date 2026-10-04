"""Build a displacement grid, upscale it with Rend, and import the STL into Blender.

    blender -b -P scripts/blender_height_upscale.py -- \
        --rend ./target/release/rend --workdir /tmp/rend-blender-upscale
"""

import argparse
import os
import subprocess
import sys
import time


def arguments():
    if "--" in sys.argv:
        raw = sys.argv[sys.argv.index("--") + 1 :]
    else:
        raw = []
    parser = argparse.ArgumentParser()
    parser.add_argument("--rend", required=True)
    parser.add_argument("--workdir", required=True)
    parser.add_argument("--width", type=int, default=128)
    parser.add_argument("--height", type=int, default=128)
    parser.add_argument("--factor", type=int, default=2)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--budget-mib", default="32")
    return parser.parse_args(raw)


def run(cmd):
    started = time.perf_counter()
    completed = subprocess.run(cmd, check=False, text=True, capture_output=True)
    elapsed = time.perf_counter() - started
    if completed.returncode != 0:
        sys.stderr.write(completed.stderr)
        raise SystemExit(completed.returncode)
    return elapsed, completed.stdout.strip()


def main():
    args = arguments()
    os.makedirs(args.workdir, exist_ok=True)
    source = os.path.join(args.workdir, "source.hgt")
    upscaled = os.path.join(args.workdir, "upscaled.hgt")
    mesh = os.path.join(args.workdir, "upscaled.stl")
    generate_s, _ = run(
        [
            args.rend,
            "mesh",
            "generate",
            "--output",
            source,
            "--width",
            str(args.width),
            "--height",
            str(args.height),
        ]
    )
    upscale_s, report = run(
        [
            args.rend,
            "mesh",
            "upscale",
            "--input",
            source,
            "--output",
            upscaled,
            "--stl",
            mesh,
            "--factor",
            str(args.factor),
            "--resident",
            "window",
            "--jobs",
            str(args.jobs),
            "--budget-mib",
            args.budget_mib,
        ]
    )
    import bpy

    before = set(bpy.data.objects)
    started = time.perf_counter()
    try:
        bpy.ops.wm.stl_import(filepath=mesh)
    except AttributeError:
        bpy.ops.import_mesh.stl(filepath=mesh)
    import_s = time.perf_counter() - started
    imported = [obj for obj in bpy.data.objects if obj not in before]
    if not imported:
        raise SystemExit("Blender did not import the STL")
    mesh_data = imported[0].data
    print(
        "BLENDER_IMPORT vertices={vertices} polygons={polygons} "
        "generate_s={generate_s:.3f} upscale_s={upscale_s:.3f} import_s={import_s:.3f}".format(
            vertices=len(mesh_data.vertices),
            polygons=len(mesh_data.polygons),
            generate_s=generate_s,
            upscale_s=upscale_s,
            import_s=import_s,
        )
    )
    print(report)


if __name__ == "__main__":
    main()
