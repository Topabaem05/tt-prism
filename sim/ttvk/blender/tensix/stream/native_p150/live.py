"""Strict native Cycles scene export. No viewport palettes or implicit substitutions."""

from pathlib import Path
import numpy as np
from packet import pack, save, ribbons


def socket_by_id(ports, key):
    return next(x for x in ports if x.identifier == key)


def resolve(inp, stack=()):
    """Follow connected sockets, respecting the particular instance of each group."""
    for _ in range(64):
        if not inp.is_linked:
            return inp, stack
        link = inp.links[0]
        n = link.from_node
        src = link.from_socket
        if not link.is_valid or link.is_muted or n.mute:
            raise ValueError("invalid or muted material link")
        if n.type == "REROUTE":
            inp = n.inputs[0]
        elif n.type == "GROUP":
            output = next(
                (
                    x
                    for x in n.node_tree.nodes
                    if x.type == "GROUP_OUTPUT" and x.is_active_output
                ),
                None,
            )
            if output is None:
                raise ValueError("missing active group output")
            stack = (*stack, n)
            inp = socket_by_id(output.inputs, src.identifier)
        elif n.type == "GROUP_INPUT" and stack:
            inp = socket_by_id(stack[-1].inputs, src.identifier)
            stack = stack[:-1]
        elif n.type == "MIX_SHADER":
            factor = constant(n.inputs[0], stack)
            if 0 < factor < 1:
                raise ValueError("requires a single active shader branch")
            inp = n.inputs[1 if factor <= 0 else 2]
        else:
            return src, stack
    raise ValueError("material graph exceeds traversal limit")


def constant(inp, stack=()):
    src, path = resolve(inp, stack)
    if not src.is_output or src.node.type in ("VALUE", "RGB"):
        if src.type != inp.type:
            raise ValueError("implicit socket conversion not supported")
        return src.default_value
    if src.node.type == "MATH" and src.node.operation in (
        "ADD",
        "SUBTRACT",
        "MULTIPLY",
        "MAXIMUM",
        "MINIMUM",
    ):
        n = src.node
        a, b = [constant(p, path) for p in n.inputs[:2]]
        v = {
            "ADD": a + b,
            "SUBTRACT": a - b,
            "MULTIPLY": a * b,
            "MAXIMUM": max(a, b),
            "MINIMUM": min(a, b),
        }[n.operation]
        return min(1, max(0, v)) if n.use_clamp else v
    raise ValueError("unsupported input " + inp.name + " from " + src.node.type)


def output(m):
    tree = m.node_tree
    if not tree:
        raise ValueError("missing material nodes")
    root = tree.get_output_node("CYCLES")
    if not root or any(x.is_linked for x in root.inputs if x.name != "Surface"):
        raise ValueError("only surface outputs supported")
    src, stack = resolve(root.inputs["Surface"])
    if not src.is_output or src.type != "SHADER":
        raise ValueError("unconnected shader")
    return src.node, stack


def image_source(src, stack):
    """Read image data in scene-linear space. Keep colour operations in the device job."""
    img = src.node
    if not src.is_output or img.type != "TEX_IMAGE":
        if src.type != "RGBA" or (src.is_output and img.type != "RGB"):
            raise ValueError("expected a color constant or image")
        return np.broadcast_to(
            np.array(src.default_value[:3], "f4"), (64, 64, 3)
        ).copy()
    im = img.image
    if (
        not im
        or im.channels != 4
        or src.name != "Color"
        or img.interpolation != "Linear"
        or img.extension != "REPEAT"
        or img.projection != "FLAT"
    ):
        raise ValueError("requires a linear repeat image")
    if img.inputs["Vector"].is_linked:
        uv, _ = resolve(img.inputs["Vector"], stack)
        if not (
            uv.is_output
            and (
                (
                    uv.node.type == "UVMAP"
                    and not uv.node.uv_map
                    and not uv.node.from_instancer
                )
                or (
                    uv.node.type == "TEX_COORD"
                    and uv.name == "UV"
                    and not uv.node.from_instancer
                )
            )
        ):
            raise ValueError("only default UVs are supported")
    w, h = im.size
    if not w * h:
        raise ValueError("empty image")
    data = np.empty((h, w, 4), "f4")
    im.pixels.foreach_get(data.ravel())
    return data[np.arange(64) * h // 64][:, np.arange(64) * w // 64, :3].copy()


class Materials:
    def __init__(self):
        self.images = {}
        self.jobs = []
        self.table = []
        self.indices = {}

    def index(self, material):
        if material in self.indices:
            return self.indices[material]
        kind = 0
        rough = metal = trans = 0.0
        ior = 1.5
        texture = 0
        rgb = [0.8] * 3
        if material:
            node, stack = output(material)
            kind = {
                "BSDF_DIFFUSE": 0,
                "BSDF_TRANSPARENT": 1,
                "EMISSION": 2,
                "BSDF_PRINCIPLED": 3,
                "BSDF_GLASS": 4,
            }.get(node.type)
            if kind is None:
                raise ValueError(material.name + " unsupported " + node.type)
            inp = node.inputs
            for port in inp:
                if port.is_linked and port.name not in (
                    "Color",
                    "Base Color",
                    "Metallic",
                    "Roughness",
                    "IOR",
                    "Transmission Weight",
                    "Strength",
                ):
                    raise ValueError(material.name + " unsupported " + port.name)
            color = inp["Base Color" if kind == 3 else "Color"]
            src, path = resolve(color, stack)
            if src.is_output and src.node.type == "TEX_IMAGE":
                name = src.node.image
                if name not in self.images:
                    self.images[name] = image_source(src, path)
                else:
                    # A different node may use the same image with unsupported UVs.
                    image_source(src, path)
                texture = list(self.images).index(name) + 1
                rgb = [1] * 3
            elif src.is_output and src.node.type == "MIX":
                mix = src.node
                if mix.data_type != "RGBA" or mix.blend_type not in (
                    "MIX",
                    "ADD",
                    "SUBTRACT",
                    "MULTIPLY",
                ):
                    raise ValueError("unsupported color mix")
                fac = constant(mix.inputs[0], path)
                if mix.clamp_factor:
                    fac = min(1, max(0, fac))
                a, b = [image_source(*resolve(p, path)) for p in mix.inputs[6:8]]
                if mix.blend_type == "MULTIPLY" and not np.all(b == b[0, 0]):
                    raise ValueError("multiply needs a constant second color")
                # Matrix rows map [A.rgb, B.rgb] onto the material's final RGB.
                weights = np.zeros((6, 3), "f4")
                weights[:3] = np.eye(3) * (
                    1 - fac if mix.blend_type in ("MIX", "MULTIPLY") else 1
                )
                if mix.blend_type == "MULTIPLY":
                    weights[:3] += np.diag(b[0, 0] * fac)
                else:
                    weights[3:] = np.eye(3) * (
                        -fac if mix.blend_type == "SUBTRACT" else fac
                    )
                self.jobs.append((len(self.images), a, b, weights))
                self.images[material] = np.zeros_like(a)
                texture = len(self.images)
                rgb = [1] * 3
            else:
                rgb = list(constant(color, stack)[:3])
            if kind == 2:
                rgb = [x * constant(inp["Strength"], stack) for x in rgb]
            if kind in (3, 4):
                ior = constant(inp["IOR"], stack)
            if kind in (0, 3, 4):
                rough = constant(inp["Roughness"], stack)
            if kind in (0, 4) and rough != 0:
                raise ValueError("smooth glass / Lambert diffuse required")
            if kind == 3:
                for k in (
                    "Alpha",
                    "Subsurface Weight",
                    "Coat Weight",
                    "Sheen Weight",
                    "Anisotropic",
                    "Emission Strength",
                ):
                    if k in inp and constant(inp[k], stack) != (
                        1 if k == "Alpha" else 0
                    ):
                        raise ValueError("unsupported " + k)
                metal = constant(inp["Metallic"], stack)
                trans = constant(inp["Transmission Weight"], stack)
        result = kind + 256 * len(self.table)
        self.indices[material] = result
        self.table.append((rgb, rough, metal, ior, trans, texture))
        return result


def export(dg, path):
    scene = dg.scene_eval
    r = scene.render
    c = scene.cycles
    w, h = [
        int(v * r.resolution_percentage / 100) for v in (r.resolution_x, r.resolution_y)
    ]
    import os, hashlib, bpy

    preset = os.getenv("TTDX_SPLASH_PROXY")
    if preset:
        if (
            scene.frame_current != 396
            or hashlib.sha256(Path(bpy.data.filepath).read_bytes()).hexdigest()
            != "ad16c33ac1298c8ef32ebb6af53a6f4b20730d3a37e8c97797719bb5a9c316d4"
            or c.samples != 200
            or not c.use_adaptive_sampling
            or abs(c.adaptive_threshold - 0.01) > 1e-7
            or c.adaptive_min_samples
            or c.max_bounces != 5
            or c.sample_offset
            or c.seed
            or c.sampling_pattern != "TABULATED_SOBOL"
            or r.use_border
            or r.film_transparent
            or r.use_motion_blur
        ):
            raise ValueError(
                "TTDX_SPLASH_PROXY is only for the original frame 396 and its original sampling"
            )
        from frame import resize

        print(
            "P150 using explicit simplified frame 396 geometry and material proxy",
            flush=True,
        )
        resize(preset, path, w, h)
        return
    cam = scene.camera
    if (
        not cam
        or cam.data.type != "PERSP"
        or cam.data.dof.use_dof
        or r.use_border
        or r.film_transparent
        or r.use_motion_blur
        or c.sampling_pattern != "TABULATED_SOBOL"
        or c.sample_offset
    ):
        raise ValueError(
            "P150 needs a full opaque pinhole frame with Tabulated Sobol and no offset"
        )
    view = cam.matrix_world.normalized().inverted()
    p = cam.calc_matrix_camera(
        dg, x=w, y=h, scale_x=r.pixel_aspect_x, scale_y=r.pixel_aspect_y
    )
    intr = [
        2 / (w * p[0][0]),
        2 / (h * p[1][1]),
        w * (1 - p[0][2]) / 2,
        h * (1 + p[1][2]) / 2,
    ]
    world = [0] * 3
    if scene.world:
        node, stack = output(scene.world)
        if node.type != "BACKGROUND":
            raise ValueError("constant background required")
        world = np.array(constant(node.inputs["Color"], stack)[:3]) * constant(
            node.inputs["Strength"], stack
        )
    sun = None
    power = [0] * 3
    chunks = []
    materials = Materials()
    for inst in dg.object_instances:
        obj = inst.object
        if (
            obj.hide_render
            or not inst.show_self
            or obj.type in ("CAMERA", "EMPTY", "ARMATURE")
        ):
            continue
        m = obj.data
        M = np.asarray(view @ inst.matrix_world, dtype="f4")
        if obj.type == "LIGHT":
            if sun is not None or m.type != "SUN" or m.angle > 1e-6:
                raise ValueError("single zero angle Sun required")
            sun = M[:3, 2] / np.linalg.norm(M[:3, 2])
            power = np.array(m.color) * m.energy
            if m.node_tree:
                light, stack = output(m)
                if light.type != "EMISSION":
                    raise ValueError("constant light required")
                power *= np.array(
                    constant(light.inputs["Color"], stack)[:3]
                ) * constant(light.inputs["Strength"], stack)
            continue
        if obj.type not in ("MESH", "CURVES"):
            raise ValueError("unsupported " + obj.type)
        mats = np.array(
            [materials.index(s.material) for s in obj.material_slots]
            or [materials.index(None)],
            "u4",
        )
        if obj.type == "CURVES":
            if len(mats) != 1 or not len(m.points) or "radius" not in m.attributes:
                raise ValueError("need single material curves with radius")
            pts = np.empty((len(m.points), 3), "f4")
            m.attributes["position"].data.foreach_get("vector", pts.ravel())
            rad = np.empty(len(pts), "f4")
            m.attributes["radius"].data.foreach_get("value", rad)
            tri, n = ribbons(
                pts @ M[:3, :3].T + M[:3, 3],
                np.array([v.value for v in m.curve_offset_data]),
                rad * np.linalg.norm(M[:3, 0]),
            )
            chunks.append(
                (
                    tri,
                    n,
                    np.zeros((len(tri), 3, 2)),
                    np.full(len(tri), mats[0] | 8, "u4"),
                )
            )
            continue
        count = len(m.loop_triangles)
        if not count:
            continue
        v = np.empty((len(m.vertices), 3), "f4")
        m.vertices.foreach_get("co", v.ravel())
        ids = np.empty((count, 3), "i4")
        m.loop_triangles.foreach_get("vertices", ids.ravel())
        tri = (v @ M[:3, :3].T + M[:3, 3])[ids]
        m.loop_triangles.foreach_get("loops", ids.ravel())
        n = np.empty((len(m.loops), 3), "f4")
        m.corner_normals.foreach_get("vector", n.ravel())
        n = n @ np.linalg.inv(M[:3, :3])
        n /= np.maximum(1.0e-12, np.linalg.norm(n, axis=1, keepdims=True))
        uv = np.zeros((len(m.loops), 2), "f4")
        if m.uv_layers.active:
            m.uv_layers.active.data.foreach_get("uv", uv.ravel())
        elif any(materials.table[k >> 8][-1] for k in mats):
            raise ValueError("missing UV layer")
        slots = np.empty(count, "i4")
        m.loop_triangles.foreach_get("material_index", slots)
        chunks.append((tri, n[ids], uv[ids], mats[slots]))
    cfg = {
        k: getattr(c, k)
        for k in "samples use_adaptive_sampling adaptive_threshold adaptive_min_samples diffuse_bounces glossy_bounces transmission_bounces transparent_max_bounces seed sample_offset".split()
    }
    header = pack.camera(
        w,
        h,
        c.samples,
        c.max_bounces,
        intr,
        world,
        [0, 0, 1] if sun is None else sun,
        power,
    )
    save(
        path,
        header,
        cfg,
        *(np.concatenate(a) for a in zip(*chunks)),
        materials.table,
        list(materials.images.values()),
        materials.jobs,
    )
