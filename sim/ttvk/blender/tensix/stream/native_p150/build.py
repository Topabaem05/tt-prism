"""Specialize the P150 port against Blender 5.3.1 and generate Cycles' 256 Sobol patterns."""

import sys, json, subprocess, shutil
from pathlib import Path

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent / "cycles_p150"))
import specialize as sp

root = here.parents[5]
dest = root / ".cache/tensix/native_p150"
artifact = root / "artifacts/research/blender-53/tensix/stream/native_p150"
src = sp.DEFAULT


def build():
    code = sp.specialize(dest)
    meta = json.loads((dest / "kernels.json").read_text())

    def extract(file, names):
        text = (src / (file + ".h")).read_text()
        result = text.split("#include")[0].split("#pragma once")[0] + "\n"
        for name in names.split():
            f = sp.function(text, name)
            result += f + "\n"
            meta[name] = [file, sp.digest(f.encode())]
        return result

    gen = dest / "upstream/scene/tabulated_sobol.cpp"
    if not gen.exists():
        gen.parent.mkdir(exist_ok=True, parents=True)
        subprocess.run(
            [
                "curl",
                "-fsSL",
                "https://raw.githubusercontent.com/blender/blender/v5.3.1/intern/cycles/scene/tabulated_sobol.cpp",
                "-o",
                gen,
            ],
            check=True,
        )
    host = """#include <cstdio>
using uint=unsigned;
#define ccl_device_inline inline
#define ccl_device_forceinline inline
struct float4{float x,y,z,w;};
""" + extract(
        "util/hash", "uint_to_float_excl hash_hp_uint hash_hp_seeded_uint hash_hp_float"
    )
    host += (
        gen.read_text().split("CCL_NAMESPACE_BEGIN")[1].split("CCL_NAMESPACE_END")[0]
    )
    host += """
int main(){float4 table[256];
 for(int j=0;j<256;++j){
  tabulated_sobol_generate_4D(table,256,j);
  for(auto &p:table)fwrite(&p,4,2,stdout);
 }}
"""
    (dest / "table.cpp").write_text(host)
    subprocess.run(
        ["c++", "-std=c++17", "-O2", dest / "table.cpp", "-o", dest / "table"],
        check=True,
    )
    with (dest / "table.bin").open("wb") as f:
        subprocess.run([dest / "table"], stdout=f, check=True)
    extra = """
constexpr uint NUM_TAB_SOBOL_PATTERNS=256;
inline uint count_leading_zeros(uint n){return __builtin_clz(n);}
inline uint reverse_integer_bits(uint n){
 n=((n&0x55555555u)<<1)|((n>>1)&0x55555555u);
 n=((n&0x33333333u)<<2)|((n>>2)&0x33333333u);
 n=((n&0x0f0f0f0fu)<<4)|((n>>4)&0x0f0f0f0fu);
 return __builtin_bswap32(n);
}
inline int popcount(uint v){
 v-=(v>>1)&0x55555555u;
 v=(v&0x33333333u)+((v>>2)&0x33333333u);
 return (((v+(v>>4))&0x0f0f0f0fu)*0x01010101u)>>24;
}
"""
    extra += extract("util/hash", "hash_wang_seeded_uint hash_shuffle_uint hash_iqnt2d")
    extra += extract("kernel/sample/util", "reversed_bit_owen nested_uniform_scramble")
    extra += extract(
        "kernel/sample/tabulated_sobol", "tabulated_sobol_shuffled_sample_index"
    )
    extra += extract("kernel/sample/pattern", "sample_is_class_A")

    def patch(old, new):
        nonlocal code
        if code.count(old) != 1:
            raise ValueError(old[:80])
        code = code.replace(old, new)

    patch("float3 color;uint kind;", "uint uv[3];uint kind;")
    patch(
        "struct Camera {",
        "struct Material {float3 color;float rough,metal,ior,trans;uint texture;};\nstruct Camera {",
    )
    patch(
        "uint is_inside_volume;",
        """uint is_inside_volume,min_samples;float threshold;
        uint diffuse,glossy,transmission,transparent,seed,offset,unused[6];
        Material mat[124];""",
    )
    patch(
        "miss,errors;",
        "miss,errors,principled,glass,reflection,refraction,textured,hair,converged,multi;",
    )
    patch("uint rng;", "uint rng,diffuse,glossy,transmission;")
    patch(
        "bool use_light_mis;", "bool use_light_mis;uint tabulated_sobol_sequence_size;"
    )
    patch("float film[256][4];", "float film[256][4],auxiliary[256][4];")
    patch(
        "Box tree[16384];",
        "Box tree[16384];alignas(64) float2 lut[65536];alignas(64) uint textures[32768];",
    )
    patch("sizeof(Device)<600", "sizeof(Camera)==4096 && sizeof(Device)<1200")
    patch("inline uint hash32", extra + "\ninline uint hash32")
    patch(
        "return hash32(y*kg->cam.width+x)^hash32(sample+67);",
        "return hash_iqnt2d(x+kg->cam.unused[0],y+kg->cam.unused[1])^kg->cam.seed;",
    )
    patch(
        "s->rng=seed+2u*0x9e3779b9u;",
        "s->rng=seed;s->diffuse=s->glossy=s->transmission=0;",
    )
    patch(
        "float px=sample?random01(rng):0.5f,py=sample?random01(rng):0.5f;",
        """float2 uv=sample?kg->lut[tabulated_sobol_shuffled_sample_index(kg,sample,0,rng)]:float2{0.5f,0.5f};
    float px=uv.x,py=uv.y;""",
    )
    patch("tri.kind==1", "(tri.kind&7)==1")
    patch(
        code[
            code.index("template<uint>\ninline int integrate_surface") : code.index(
                "inline bool shadow_intersections_has_remaining"
            )
        ],
        (here / "surface.hpp").read_text(),
    )
    patch((sp.HERE / "launch.cpp").read_text(), (here / "launch.cpp").read_text())
    (dest / "cycles.cpp").write_text(code)
    (dest / "kernels.json").write_text(json.dumps(meta, indent=2) + "\n")
    for f in ["worker.py", "run.sh"]:
        shutil.copy(here / f, dest)
    subprocess.run(
        ["c++", "-std=c++17", "-DCHECK_LAYOUT", "-fsyntax-only", dest / "cycles.cpp"],
        check=True,
    )


if __name__ == "__main__":
    build()
