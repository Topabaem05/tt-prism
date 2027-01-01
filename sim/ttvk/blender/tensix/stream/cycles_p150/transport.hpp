// P150 scene, ray storage, constant shaders and direct sun implementation.
// No beauty, depth or material passes are supplied by the host.
inline uint hash32(uint x){
    x^=x>>16;x*=0x7feb352du;x^=x>>15;x*=0x846ca68bu;
    return x^(x>>16);
}
inline float random01(uint &seed){seed+=0x9e3779b9u;return float(hash32(seed)>>8)*0x1p-24f;}
inline uint path_rng_pixel_init(KernelGlobals kg,int sample,int x,int y){
    return hash32(y*kg->cam.width+x)^hash32(sample+67);
}
inline void path_state_init(IntegratorState s,const KernelWorkTile*,int,int){
    s->path={};s->isect.prim=PRIM_NONE;s->isect.object=OBJECT_NONE;
    s->shadow.shadow_path.queued_kernel=s->ao.shadow_path.queued_kernel=0;
}
inline void path_state_init_integrator(KernelGlobals kg,IntegratorState s,int sample,uint seed,Spectrum T){
    s->path.sample=sample;s->path.throughput=T;s->rng=seed+2u*0x9e3779b9u;
    ++kg->stats.paths;
}
inline bool is_zero(float3 a){return a.x==0 && a.y==0 && a.z==0;}
inline bool film_need_sample_pixel(KernelGlobals,IntegratorState,float*){return true;}
inline int film_write_sample(KernelGlobals,IntegratorState,float*,int sample,int offset){return sample+offset;}
inline Spectrum integrate_camera_sample(KernelGlobals kg,int sample,int x,int y,uint rng,Ray *r,int&){
    const Camera &c=kg->cam;
    float px=sample?random01(rng):0.5f,py=sample?random01(rng):0.5f;
    r->P={0,0,0};r->D=normalize({(x+px-c.cx)*c.fx,(c.cy-y-py)*c.fy,-1});
    r->tmin=0.0001f;r->tmax=1.e20f;r->self={-1,-1,-1,-1};
    return one_spectrum();
}
inline void integrator_state_write_ray(IntegratorState s,const Ray*r){s->ray=*r;}
inline void integrator_state_read_ray(IntegratorState s,Ray*r){*r=s->ray;}
inline void integrator_state_read_shadow_ray(IntegratorShadowState s,Ray*r){*r=s->ray;}
inline void integrator_state_read_shadow_ray_self(IntegratorShadowState s,Ray*r){r->self=s->ray.self;}
inline void integrator_state_write_isect(IntegratorState s,const Intersection*i){s->isect=*i;}
inline uint path_state_ray_visibility(IntegratorState){return 1;}
inline bool path_state_ao_bounce(KernelGlobals,IntegratorState){return false;}
struct Object {float ao_distance;};
#define kernel_data_fetch(t,k) Object{0.0f}
inline bool integrator_intersect_skip_lights(KernelGlobals,IntegratorState){return true;}
inline bool lights_intersect(KernelGlobals,IntegratorState,Ray*,Intersection*,int,int,int,uint,uint){return false;}

inline float reciprocal(float x){return fabsf(x)<1.e-19f?(x<0?-1.e19f:1.e19f):1.f/x;}
inline bool overlaps(const Box& b,float3 o,float3 inv,float t0,float t1){
    float3 a=(b.lo-o)*inv,c=(b.hi-o)*inv;
    float lo=max(t0,max(min(a.x,c.x),max(min(a.y,c.y),min(a.z,c.z))));
    float hi=min(t1,min(max(a.x,c.x),min(max(a.y,c.y),max(a.z,c.z))));
    return lo<=hi;
}
inline const Page& fetch_page(KernelGlobals kg,uint id){
    if(kg->tag!=id){
#ifndef CHECK_LAYOUT
        const InterleavedAddrGen<true> pages={.bank_base_address=kg->pages,.page_size=4096};
        noc_async_read(pages.get_noc_addr(id,0),reinterpret_cast<uint>(&kg->cache),4096);
        noc_async_read_barrier();
        asm volatile("" ::: "memory");
#endif
        kg->tag=id;
    }
    return kg->cache;
}
inline bool scene_intersect(KernelGlobals kg,const Ray*r,uint,Intersection*hit){
    const float3 inv={reciprocal(r->D.x),reciprocal(r->D.y),reciprocal(r->D.z)};
    float tmax=r->tmax;
    bool found=false;
    for(uint i=0;i<kg->tree_count;){
        const Box &b=kg->tree[i];
        if(!overlaps(b,r->P,inv,r->tmin,tmax)){i=b.escape;continue;}
        ++i;
        if(!b.count)continue;
        const Page &page=fetch_page(kg,b.count-1);
        for(uint g=0;g<8;++g){
            const Group&group=page.groups[g];
            if(!group.box.count||!overlaps(group.box,r->P,inv,r->tmin,tmax))continue;
            for(uint j=0;j<group.box.count;++j){
                int prim=int((b.count-1)*56+g*7+j);
                const Triangle &tri=group.tri[j];
                if(prim==r->self.prim || (!hit && tri.kind==1))continue;
                float u,v,t;
                if(!ray_triangle_intersect(r->P,r->D,r->tmin,tmax,tri.v[0],tri.v[1],tri.v[2],&u,&v,&t))continue;
                if(!hit)return true;
                *hit={0,prim,0,u,v,t,tri};tmax=t;found=true;
            }
        }
    }
    return found;
}
inline bool scene_intersect_shadow(KernelGlobals kg,const Ray*r,uint visibility){
    ++kg->stats.shadow;
    bool blocked=scene_intersect(kg,r,visibility,nullptr);
    kg->stats.blocked+=blocked;
    return blocked;
}
template<DeviceKernel current>
inline void integrator_intersect_next_kernel(KernelGlobals kg,IntegratorState s,Intersection*,float*,bool found){
    if(found)++kg->stats.hit;else ++kg->stats.miss;
    integrator_path_next(s,current,found?DEVICE_KERNEL_INTEGRATOR_SHADE_SURFACE:DEVICE_KERNEL_INTEGRATOR_SHADE_BACKGROUND);
}
inline float3 unpack(uint n){
    return {float(int(n&255)-128),float(int((n>>8)&255)-128),float(int((n>>16)&255)-128)};
}
template<uint>
inline int integrate_surface(KernelGlobals kg,IntegratorState s,float *out){
    const Intersection &h=s->isect;
    const Triangle &t=h.tri;
    const float3 wi=-s->ray.D,p=s->ray.P+s->ray.D*h.t;
    float3 ng=normalize(cross(t.v[1]-t.v[0],t.v[2]-t.v[0]));
    if(dot(ng,wi)<0)ng=-ng;
    float3 n=normalize((1-h.u-h.v)*unpack(t.packed[0])+h.u*unpack(t.packed[1])+h.v*unpack(t.packed[2]));
    if(dot(n,ng)<0)n=-n;
    if(dot(n,wi)<=0)n=ng;
    ShaderClosure sc{n};
    Spectrum weight=s->path.throughput*t.color;
    if(t.kind==2){film_write_pass_float3(out,weight);return LABEL_NONE;}
    float pdf;
    float3 eval,wo;
    int label;
    if(t.kind==1){
        ++kg->stats.transparent;
        if(++s->path.packed_num_hits>8)return LABEL_NONE;
        label=bsdf_transparent_sample(&sc,ng,wi,&eval,&wo,&pdf);
    }else{
        const float3 light=kg->cam.sun;
        const Spectrum direct=bsdf_diffuse_eval(&sc,wi,light,&pdf);
        if(pdf>0 && dot(ng,light)>0){
            Shadow *ss=integrator_shadow_path_init(kg,s,DEVICE_KERNEL_INTEGRATOR_INTERSECT_SHADOW,false);
            ss->shadow_path.throughput=weight*direct*kg->cam.power;
            ss->ray={p,light,0.0001f,1.e20f,{0,h.prim,-1,-1}};
        }
        if(s->path.bounce>=kg->cam.bounces)return LABEL_NONE;
        float2 rand={random01(s->rng),random01(s->rng)};
        label=bsdf_diffuse_sample(&sc,ng,wi,rand,&eval,&wo,&pdf);
        if(pdf<=0)return LABEL_NONE;
        ++s->path.bounce;
    }
    s->path.throughput=weight*(eval*(1.f/pdf));
    if(is_zero(s->path.throughput))return LABEL_NONE;
    s->ray.P=p;s->ray.D=wo;s->ray.tmin=0.0001f;
    ++kg->stats.secondary;
    return label;
}
inline bool shadow_intersections_has_remaining(uint n){return n!=0;}
inline void guiding_record_direct_light(KernelGlobals,IntegratorShadowState){}
inline void film_write_direct_light(KernelGlobals,IntegratorShadowState s,float*out){
    film_write_pass_float3(out,s->shadow_path.throughput);
}
inline ShaderEvalResult integrate_sun_lights(KernelGlobals,IntegratorState,float*){return SHADER_EVAL_OK;}
inline ShaderEvalResult integrate_background(KernelGlobals kg,IntegratorState s,float*out){
    film_write_pass_float3(out,s->path.throughput*kg->cam.world);return SHADER_EVAL_OK;
}
// Unsupported queues cannot silently terminate or dispatch host work.
#define UNSUPPORTED(name) template<class... A> inline void name(A...){__builtin_trap();}
UNSUPPORTED(integrator_path_cache_miss)
UNSUPPORTED(integrator_path_cache_miss_sorted)
UNSUPPORTED(integrator_shade_light_nee)
UNSUPPORTED(integrator_shade_volume)
UNSUPPORTED(integrator_shade_volume_ray_marching)
UNSUPPORTED(integrator_shade_surface_raytrace)
UNSUPPORTED(integrator_shade_light_forward)
UNSUPPORTED(integrator_shade_dedicated_light)
UNSUPPORTED(integrator_intersect_subsurface)
UNSUPPORTED(integrator_intersect_volume_stack)
UNSUPPORTED(integrator_intersect_dedicated_light)
UNSUPPORTED(integrator_intersect_mnee)
