"""Generate the native device patch against an unmodified Blender 5.3.1 checkout."""

from pathlib import Path
import sys, difflib, subprocess

here = Path(__file__).resolve().parent
base = Path(sys.argv[1]).resolve()
prefix = "intern/cycles/"
out = []


def change(name, *edits):
    file = prefix + name
    f = base / file
    old = f.read_text() if f.exists() else ""
    new = old
    for key, value in edits:
        if new.count(key) != 1:
            raise RuntimeError((name, key, new.count(key)))
        new = new.replace(key, value)
    if name.endswith(".py"):
        compile(new, name, "exec")
    out.extend(
        difflib.unified_diff(
            old.splitlines(True),
            new.splitlines(True),
            "a/" + file if old else "/dev/null",
            "b/" + file,
        )
    )


change("device/p150_bridge.h", ("", (here / "bridge.h").read_text()))
change(
    "device/device.h",
    ("  DEVICE_DUMMY,", "  DEVICE_P150,\n  DEVICE_DUMMY,"),
    (
        "  DEVICE_MASK_ALL =",
        "  DEVICE_MASK_P150 = (1 << DEVICE_P150),\n  DEVICE_MASK_ALL =",
    ),
)
change(
    "device/cpu/device.h",
    (
        "void device_cpu_info",
        "unique_ptr<Device> device_p150_create(const DeviceInfo &, Stats &, Profiler &, bool);\n\nvoid device_cpu_info",
    ),
)
change(
    "device/cpu/device.cpp",
    (
        "void device_cpu_info",
        """/* Shared host allocation, scene setup and film access. Render work uses the TT dispatch. */
class P150Device final : public CPUDevice {
 public:
  using CPUDevice::CPUDevice;
};

unique_ptr<Device> device_p150_create(const DeviceInfo &info, Stats &stats, Profiler &profiler, bool headless)
{
  return make_unique<P150Device>(info, stats, profiler, headless);
}

void device_cpu_info""",
    ),
)
change(
    "device/device.cpp",
    (
        '#include "device/queue.h"',
        '#include "device/queue.h"\n#include "device/p150_bridge.h"',
    ),
    (
        "    case DEVICE_CPU:",
        """    case DEVICE_P150:
      device = device_p150_create(info, stats, profiler, headless);
      break;
    case DEVICE_CPU:""",
    ),
    (
        '  if (strcmp(name, "CPU")',
        """  if (strcmp(name, "P150") == 0) {
    return DEVICE_P150;
  }
  if (strcmp(name, "CPU")""",
    ),
    (
        "  if (type == DEVICE_CPU)",
        """  if (type == DEVICE_P150) {
    return "P150";
  }
  if (type == DEVICE_CPU)""",
    ),
    (
        "  types.push_back(DEVICE_CPU);",
        """  types.push_back(DEVICE_CPU);
  if (ttdx::ready()) {
    types.push_back(DEVICE_P150);
  }""",
    ),
    (
        "  if (mask & DEVICE_MASK_CPU) {\n    if",
        """  if ((mask & DEVICE_MASK_P150) && ttdx::ready()) {
    DeviceInfo info;
    info.type = DEVICE_P150;
    info.id = "P150_BLACKHOLE_0";
    info.description = "Tenstorrent Blackhole P150 (experimental)";
    info.has_mnee_ = false;
    info.cpu_threads = 1;
    devices.push_back(info);
  }
  if (mask & DEVICE_MASK_CPU) {
    if""",
    ),
)
change(
    "blender/device.cpp",
    (
        "  COMPUTE_DEVICE_ONEAPI = 6,",
        "  COMPUTE_DEVICE_ONEAPI = 6,\n  COMPUTE_DEVICE_P150 = 7,",
    ),
    (
        "    if (compute_device == COMPUTE_DEVICE_CUDA)",
        """    if (compute_device == COMPUTE_DEVICE_P150) {
      mask = DEVICE_MASK_P150;
      preferences_device = Device::dummy_device("P150 unavailable or disabled");
    }
    else if (compute_device == COMPUTE_DEVICE_CUDA)""",
    ),
)
change(
    "blender/python.cpp",
    (
        "  mask |= DEVICE_MASK_CPU;",
        "  if (type != DEVICE_P150) {\n    mask |= DEVICE_MASK_CPU;\n  }",
    ),
    (
        '  else if (override == "ONEAPI")',
        """  else if (override == "P150" && !include_cpu) {
    BlenderSession::device_override = DEVICE_MASK_P150;
  }
  else if (override == "ONEAPI")""",
    ),
)
change(
    "blender/addon/properties.py",
    (
        '    (\'ONEAPI\', "oneAPI", "oneAPI", 6)',
        """    ('ONEAPI', "oneAPI", "oneAPI", 6),
    ('P150', "P150", "Tenstorrent Blackhole P150", 7)""",
    ),
    (
        "        if has_oneapi:",
        """        if _cycles.available_devices('P150'):
            list.append(('P150', "P150", n_("Tenstorrent P150 experimental renderer"), 7))
        if has_oneapi:""",
    ),
    ("'METAL', 'ONEAPI'}", "'METAL', 'ONEAPI', 'P150'}"),
    ("'METAL', 'ONEAPI'):", "'METAL', 'ONEAPI', 'P150'):"),
)
change(
    "integrator/path_trace.cpp",
    (
        "    case DEVICE_ONEAPI:",
        '    case DEVICE_P150:\n      return "P150";\n    case DEVICE_ONEAPI:',
    ),
)
change(
    "integrator/shader_eval.cpp",
    (
        "success = (device->info.type == DEVICE_CPU) ?",
        "success = (device->info.type == DEVICE_CPU || device->info.type == DEVICE_P150) ?",
    ),
)
change(
    "integrator/path_trace_work.cpp",
    (
        "if (device->info.type == DEVICE_CPU)",
        "if (device->info.type == DEVICE_CPU || device->info.type == DEVICE_P150)",
    ),
)
change(
    "integrator/path_trace_work_cpu.cpp",
    (
        '#include "device/device.h"',
        '#include "device/device.h"\n#include "device/p150_bridge.h"',
    ),
    (
        "DCHECK_EQ(device->info.type, DEVICE_CPU);",
        "DCHECK(device->info.type == DEVICE_CPU || device->info.type == DEVICE_P150);",
    ),
    (
        "  const int64_t total_pixels_num = image_width * image_height;",
        """  const int64_t total_pixels_num = image_width * image_height;
  if (device_->info.type == DEVICE_P150) {
    const auto &b = effective_buffer_params_;
    const auto &f = device_scene_->data.film;
    if (is_cancel_requested()) {
      return;
    }
    if (device_scene_->data.bake.use || f.pass_combined == PASS_UNUSED) {
      device_->set_error("P150 needs the Combined pass and does not support baking");
      return;
    }
    std::vector<ttdx::Pixel> tile(total_pixels_num);
    if (!ttdx::render(tile, {b.full_width, b.full_height, b.full_x, b.full_y,
                            b.width, b.height, start_sample + sample_offset, samples_num})) {
      device_->set_error("P150 device dispatch failed, check TTDX_PACKET and TTDX_DISPATCH");
      return;
    }
    float *film = buffers_->buffer.data();
    for (int y = 0; y < b.height; ++y) {
      for (int x = 0; x < b.width; ++x) {
        const auto &p = tile[y * b.width + x];
        const int64_t index = b.offset + (b.full_y + y) * b.stride + b.full_x + x;
        float *pixel = film + index * b.pass_stride;
        if (f.pass_adaptive_aux_buffer != PASS_UNUSED) {
          float *aux = pixel + f.pass_adaptive_aux_buffer;
          if (aux[3] != 0.0f) {
            continue;
          }
          for (int k = 0; k < 3; ++k) {
            aux[k] += p.aux[k];
          }
        }
        for (int k = 0; k < 3; ++k) {
          pixel[f.pass_combined + k] += p.rgb[k] * samples_num;
        }
        /* Cycles Combined.w stores transparency. This port supports opaque film. */
        if (f.pass_sample_count != PASS_UNUSED) {
          uint count = 0;
          memcpy(&count, pixel + f.pass_sample_count, sizeof(count));
          count += samples_num;
          memcpy(pixel + f.pass_sample_count, &count, sizeof(count));
        }
      }
    }
    statistics.occupancy = 1.0f;
    return;
  }""",
    ),
)
change(
    "blender/CMakeLists.txt",
    (
        "  addon/engine.py",
        "  addon/engine.py\n  addon/p150_live.py\n  addon/p150_packet.py\n  addon/p150_pack.py\n  addon/p150_frame.py",
    ),
)
change(
    "blender/addon/engine.py",
    ("'ONEAPI', or 'METAL'.", "'ONEAPI', 'METAL', or 'P150' (P150 excludes +CPU)."),
    (
        "        _cycles.render(engine.session, depsgraph.as_pointer())",
        """        import bpy
        import os
        import sys
        import tempfile
        from pathlib import Path
        prefs = bpy.context.preferences.addons["cycles"].preferences
        args = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
        override = _configure_argument_parser().parse_known_args(args)[0].cycles_device
        use_p150 = (override == 'P150' if override else
                    prefs.compute_device_type == 'P150' and depsgraph.scene_eval.cycles.device == 'GPU')
        if not use_p150:
            _cycles.render(engine.session, depsgraph.as_pointer())
            return
        if os.environ.get("TTDX_PACKET"):
            raise RuntimeError("Unset TTDX_PACKET before live export")
        from .p150_live import export
        with tempfile.TemporaryDirectory(prefix="cycles-p150-") as work:
            packet = Path(work) / "scene.npz"
            export(depsgraph, packet)
            os.environ["TTDX_PACKET"] = str(packet)
            try:
                _cycles.render(engine.session, depsgraph.as_pointer())
            finally:
                os.environ.pop("TTDX_PACKET", None)""",
    ),
)
for name, src in [
    (
        "p150_pack",
        (here.parent / "cycles_p150/pack.py").read_text().split("def save(")[0],
    ),
    (
        "p150_packet",
        (here / "packet.py").read_text().split("import sys")[0]
        + "import numpy as np\nfrom . import p150_pack as pack\n\n"
        + (here / "packet.py").read_text().split("import pack\n")[1],
    ),
    ("p150_frame", (here / "frame.py").read_text()),
    (
        "p150_live",
        (here / "live.py")
        .read_text()
        .replace("from packet import", "from .p150_packet import")
        .replace("from frame import", "from .p150_frame import"),
    ),
]:
    change("blender/addon/" + name + ".py", ("", src.rstrip() + "\n"))
patch = here / "blender-5.3.1-p150.patch"
patch.write_text("".join(out))
subprocess.run(["git", "apply", "--check", str(patch)], cwd=base, check=True)
print("Verified", patch)
