"""Select scalar Cycles kernels from a local Blender distribution, preserving their bodies."""

import hashlib
import json
import os
import re
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEFAULT = (
    Path.home()
    / "Library/Application Support/Steam/steamapps/common/Blender/Blender.app/Contents/Resources/5.3/scripts/addons_core/cycles/source"
)
DEFAULT = Path(os.getenv("CYCLES_SOURCE", DEFAULT))
STAGES = [
    (
        "util/math_intersect",
        "ray_triangle_reciprocal ray_triangle_dot ray_triangle_cross ray_triangle_intersect",
    ),
    ("util/math_float3", "make_orthonormals"),
    ("kernel/sample/mapping", "sample_uniform_disk sample_cos_hemisphere"),
    ("kernel/closure/bsdf_diffuse", "bsdf_diffuse_eval bsdf_diffuse_sample"),
    ("kernel/closure/bsdf_transparent", "bsdf_transparent_sample"),
    ("kernel/film/write", "film_write_pass_float3 film_write_pass_float4"),
    (
        "kernel/integrator/state_flow",
        "integrator_path_init integrator_path_next integrator_path_terminate integrator_shadow_path_init integrator_shadow_path_next integrator_shadow_path_terminate",
    ),
    ("kernel/integrator/init_from_camera", "integrator_init_from_camera"),
    ("kernel/integrator/intersect_closest", "integrator_intersect_closest"),
    (
        "kernel/integrator/intersect_shadow",
        "integrate_intersect_shadow_visibility integrate_intersect_shadow_opaque integrator_intersect_shadow",
    ),
    ("kernel/integrator/shade_shadow", "integrator_shade_shadow"),
    (
        "kernel/integrator/shade_surface",
        "integrator_shade_surface_next_kernel integrator_shade_surface",
    ),
    ("kernel/integrator/shade_background", "integrator_shade_background"),
    ("kernel/integrator/megakernel", "integrator_megakernel"),
]


def digest(data):
    return hashlib.sha256(data).hexdigest()


def function(src, name):
    # Keep the scalar (last) overload of state_flow. Device functions have
    # top-level braces at column zero, and optional template declarations.
    pattern = rf"^ccl_device\w*\s+\w+\s+{name}\([^;{{]+^\{{\n.*?^\}}"
    found = list(re.finditer(pattern, src, re.MULTILINE | re.DOTALL))
    if not found:
        raise ValueError(f"Incompatible Cycles source, missing {name}")
    m = found[-1]
    pos = m.start()
    if src[:pos].rstrip().endswith(">"):
        pos = src.rindex("\ntemplate<", 0, pos) + 1
    return src[pos : m.end()]


def specialize(out, source=DEFAULT):
    out.mkdir(parents=True, exist_ok=True)
    chunks = []
    metadata = {}
    for path, names in STAGES:
        f = source / (path + ".h")
        src = f.read_text()
        chunks.append("// " + path + ".h\n" + src.split("#pragma once")[0])
        for name in names.split():
            body = function(src, name)
            metadata[name] = [path, digest(body.encode())]
            chunks.append(body)
        if path.endswith("state_flow"):
            chunks.append((HERE / "transport.hpp").read_text())
    kernel = (
        (HERE / "preamble.hpp").read_text()
        + "\n"
        + "\n\n".join(chunks)
        + "\n"
        + (HERE / "launch.cpp").read_text()
    )
    (out / "cycles.cpp").write_text(kernel)
    for license_file in ["Apache2-license.txt", "BSD-3-Clause-license.txt"]:
        shutil.copyfile(source.parent / "license" / license_file, out / license_file)
    (out / "kernels.json").write_text(json.dumps(metadata, indent=2) + "\n")
    return kernel


if __name__ == "__main__":
    import sys

    print(digest(specialize(Path(sys.argv[1])).encode()))
