"""Exercise the actual patched add-on modules in a clean Blender process."""

from pathlib import Path
import numpy as np
import bpy
import sys
import os

f = Path(__file__).resolve().parents[6] / ".cache/tensix/native_p150"
sys.path.insert(0, str(f))
from test_addon.p150_live import export

os.environ["TTDX_SPLASH_PROXY"] = str(f / "demo.npz")
s = bpy.context.scene
# The experimental path supports an opaque full frame only.
s.render.use_border = False
s.render.film_transparent = False
s.render.resolution_x = 3840
s.render.resolution_y = 2160
s.render.resolution_percentage = 100
print(
    "INFOSET",
    s.frame_current,
    s.render.use_border,
    s.render.film_transparent,
    s.render.use_motion_blur,
    s.cycles.samples,
    s.cycles.seed,
    s.cycles.sample_offset,
    s.cycles.sampling_pattern,
    flush=True,
)
export(bpy.context.evaluated_depsgraph_get(), f / "full.npz")
with np.load(f / "full.npz") as packet:
    print("4K PACKET", packet["cam"][:4], packet["cam"][18:26], flush=True)
    assert list(packet["cam"][:4]) == [3840, 2160, 200, 5]
    assert np.array_equal(packet["cam"][:18], np.load(f / "cam4k.npy")[:18])
    assert packet["cam"][18] == 64 and abs(packet["cam"].view("f4")[19] - 0.05) < 1e-7
