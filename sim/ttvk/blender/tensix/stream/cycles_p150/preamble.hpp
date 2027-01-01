// Scalar Cycles device ABI for the TT-Metal data-movement RISC-V core.
// Only the selected kernels are compiled. The host build checks layout and syntax.
#ifdef CHECK_LAYOUT
#include <cstdint>
#else
#include "api/dataflow/dataflow_api.h"
#endif
namespace p150 {
using uint = uint32_t;
#define ccl_device inline
#define ccl_device_inline inline
#define ccl_device_forceinline inline
#define ccl_private
#define ccl_global
#define ccl_restrict __restrict
#define ccl_attr_maybe_unused
#define ccl_optional_struct_init {}
#define PROFILING_INIT(...)
#define INTEGRATOR_STATE(s,f,k) ((s)->f.k)
#define INTEGRATOR_STATE_WRITE INTEGRATOR_STATE
#define UNLIKELY(x) (x)
#define SHADOW_CATCHER_VISIBILITY_SHIFT(x) ((x)<<8)
#define kernel_assert(x) do { if (!(x)) __builtin_trap(); } while(0)
#ifndef FLT_EPSILON
#define FLT_EPSILON 1.192092896e-7f
#endif
constexpr float M_PI_4_F=0.7853981634f,M_PI_2_F=1.570796327f,M_1_PI_F=0.3183098862f;
struct float2 {float x,y;};
struct float3 {float x,y,z;};
struct float4 {float x,y,z,w;};
using Spectrum=float3;
inline float3 make_float3(float x,float y,float z){return {x,y,z};}
inline float3 make_spectrum(float x){return {x,x,x};}
inline float3 zero_spectrum(){return {0,0,0};}
inline float3 one_spectrum(){return {1,1,1};}
inline float2 zero_float2(){return {0,0};}
inline float3 operator+(float3 a,float3 b){return {a.x+b.x,a.y+b.y,a.z+b.z};}
inline float3 operator-(float3 a,float3 b){return {a.x-b.x,a.y-b.y,a.z-b.z};}
inline float3 operator-(float3 a){return {-a.x,-a.y,-a.z};}
inline float3 operator*(float3 a,float3 b){return {a.x*b.x,a.y*b.y,a.z*b.z};}
inline float3 operator*(float3 a,float b){return {a.x*b,a.y*b,a.z*b};}
inline float3 operator*(float b,float3 a){return a*b;}
inline float min(float a,float b){return a<b?a:b;}
inline float max(float a,float b){return a>b?a:b;}
inline float fmaxf(float a,float b){return max(a,b);}
inline float fabsf(float a){return __builtin_fabsf(a);}
inline float dot(float3 a,float3 b){return a.x*b.x+a.y*b.y+a.z*b.z;}
inline float len_squared(float2 a){return a.x*a.x+a.y*a.y;}
inline float3 cross(float3 a,float3 b){return {a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x};}
inline float inverse_root(float x){
    if(x<=0)return 0;
    union {float f;uint u;} y={x};
    y.u=0x5f375a86u-(y.u>>1);
    for(int k=0;k<3;++k)y.f*=1.5f-(0.5f*x*y.f)*y.f;
    return y.f;
}
inline float3 normalize(float3 a){return a*inverse_root(dot(a,a));}
inline float safe_sqrtf(float x){return x*inverse_root(x);}
inline float2 polar_to_cartesian(float r,float p){
    // Concentric disk sampling always lies within pi/4 of an axis.
    bool swap=p> M_PI_4_F;
    if(swap)p=M_PI_2_F-p;
    float q=p*p;
    float c=r*(1+q*(-0.5f+q*(1.0f/24+q*(-1.0f/720+q/40320))));
    float s=r*p*(1+q*(-1.0f/6+q*(1.0f/120+q*(-1.0f/5040+q/362880))));
    return swap?float2{s,c}:float2{c,s};
}
struct ShaderClosure { float3 N; };
using DiffuseBsdf=ShaderClosure;
enum DeviceKernel {
 DEVICE_KERNEL_NONE, DEVICE_KERNEL_INTEGRATOR_INIT_FROM_CAMERA,
 DEVICE_KERNEL_INTEGRATOR_INTERSECT_CLOSEST, DEVICE_KERNEL_INTEGRATOR_SHADE_BACKGROUND,
 DEVICE_KERNEL_INTEGRATOR_SHADE_SURFACE, DEVICE_KERNEL_INTEGRATOR_INTERSECT_SHADOW,
 DEVICE_KERNEL_INTEGRATOR_SHADE_SHADOW, DEVICE_KERNEL_INTEGRATOR_SHADE_LIGHT_NEE,
 DEVICE_KERNEL_INTEGRATOR_SHADOW_PATH_MNEE_PENDING, DEVICE_KERNEL_INTEGRATOR_SHADE_VOLUME,
 DEVICE_KERNEL_INTEGRATOR_SHADE_VOLUME_RAY_MARCHING, DEVICE_KERNEL_INTEGRATOR_SHADE_SURFACE_RAYTRACE,
 DEVICE_KERNEL_INTEGRATOR_SHADE_LIGHT_FORWARD, DEVICE_KERNEL_INTEGRATOR_SHADE_DEDICATED_LIGHT,
 DEVICE_KERNEL_INTEGRATOR_INTERSECT_SUBSURFACE, DEVICE_KERNEL_INTEGRATOR_INTERSECT_VOLUME_STACK,
 DEVICE_KERNEL_INTEGRATOR_INTERSECT_DEDICATED_LIGHT, DEVICE_KERNEL_INTEGRATOR_INTERSECT_MNEE
};
enum {KERNEL_FEATURE_VOLUME=4,LABEL_NONE=0,LABEL_REFLECT=1,LABEL_DIFFUSE=2,LABEL_TRANSMIT=4,LABEL_TRANSPARENT=8,
 LABEL_CACHE_MISS=16,PATH_RAY_SUBSURFACE=1,PATH_RAY_VISIBILITY_SHADOW_OPAQUE=1,
 PATH_RAY_VISIBILITY_SHADOW=1,KERNEL_FEATURE_NODE_RAYTRACE=2,KERNEL_FEATURE_NODE_MASK_SURFACE=1,
 OBJECT_NONE=-1,PRIM_NONE=-1};
using PathRayVisibility=uint;
enum ShaderEvalResult {SHADER_EVAL_OK,SHADER_EVAL_CACHE_MISS};
struct Ray {
    float3 P,D;
    float tmin,tmax;
    struct {int object,prim,light_object,light_prim;} self;
};
struct Triangle {float3 v[3];uint packed[3];float3 color;uint kind;};
struct Box {float3 lo,hi;uint escape,count;};
struct Group {Box box;uint pad[8];Triangle tri[7];};
struct Page {Group groups[8];};
static_assert(sizeof(Page)==4096 && sizeof(Box)==32);
struct Intersection {int object,prim,type;float u,v,t;Triangle tri;};
struct Path {
    uint queued_kernel,render_pixel_index,flag,visibility,bounce,packed_num_hits;
    int sample;
    Spectrum throughput;
};
struct Shadow { Path shadow_path;Ray ray;};
struct State {
    Path path;
    Ray ray;
    Intersection isect;
    Shadow shadow,ao;
    uint rng;
};
using IntegratorState=State*;
using IntegratorShadowState=Shadow*;
using ConstIntegratorShadowState=const Shadow*;
struct KernelWorkTile {int sample_offset;};
struct Camera {uint width,height,samples,bounces;float fx,fy,cx,cy;float3 world,sun,power;uint is_inside_volume;};
struct Counters {uint paths,secondary,shadow,blocked,transparent,hit,miss,errors;};
struct Device {
    alignas(64) Camera cam;
    alignas(64) Counters stats;
    uint pages,tree_count,tag; static constexpr uint kernel_features=0;
    struct {float ao_bounces_distance;bool use_light_mis;} integrator;
    State state;
    alignas(64) Page cache;
    alignas(64) float film[256][4];
    alignas(64) Box tree[16384];
};
static_assert(sizeof(Device)<600*1024);
using KernelGlobals=Device*;
#define kernel_data (*kg)
inline void write_optical_depth(KernelGlobals,IntegratorState,float*){}
