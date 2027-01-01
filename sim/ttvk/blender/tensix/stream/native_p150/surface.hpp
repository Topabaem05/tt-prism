// Compact closures for the BRISC port. UVs are wrapped at lookup, not at vertices.
inline float3 texel(KernelGlobals kg,uint id,int x,int y){
    uint q=kg->textures[(id-1)*4096+((y&63)<<6)+(x&63)];
    return float3{float(q&255),float((q>>8)&255),float((q>>16)&255)}*(1.f/255);
}
inline float3 texture(KernelGlobals kg,const Triangle&t,const Intersection&h,uint id){
    ++kg->stats.textured;
    float x=-0.5f,y=-0.5f;
    for(int i=0;i<3;++i){
        float k=(i==0?1-h.u-h.v:(i==1?h.u:h.v))*(1.f/64);
        x+=k*float(int(t.uv[i]&65535)-32768);
        y+=k*float(int(t.uv[i]>>16)-32768);
    }
    int a=int(x)-(x<float(int(x))),b=int(y)-(y<float(int(y)));
    x-=a;y-=b;
    return (1-y)*((1-x)*texel(kg,id,a,b)+x*texel(kg,id,a+1,b))
            +y*((1-x)*texel(kg,id,a,b+1)+x*texel(kg,id,a+1,b+1));
}
inline float pow5(float a){return a*a*a*a*a;}
inline float fresnel(float cos_i,float eta,float cos_t){
    float a=(eta*cos_i-cos_t)/(eta*cos_i+cos_t);
    float b=(cos_i-eta*cos_t)/(cos_i+eta*cos_t);
    return 0.5f*(a*a+b*b);
}
inline float smith(float cosv,float a2){
    return 2*cosv/(cosv+safe_sqrtf(a2+(1-a2)*cosv*cosv));
}
inline float3 specular(float3 f0,float v){return f0+(one_spectrum()-f0)*pow5(1-min(1,v));}
template<uint>
inline int integrate_surface(KernelGlobals kg,IntegratorState s,float *out){
    const Intersection &h=s->isect;
    const Triangle &t=h.tri;
    const Material &m=kg->cam.mat[t.kind>>8];
    uint type=t.kind&7;
    if(type==3)++kg->stats.principled;
    if(t.kind&8)++kg->stats.hair;
    const float3 wi=-s->ray.D,p=s->ray.P+s->ray.D*h.t;
    float3 ng=normalize(cross(t.v[1]-t.v[0],t.v[2]-t.v[0]));
    bool inside=dot(ng,wi)<0;
    if(inside)ng=-ng;
    float3 n=normalize((1-h.u-h.v)*unpack(t.packed[0])+h.u*unpack(t.packed[1])+h.v*unpack(t.packed[2]));
    if(dot(n,ng)<0)n=-n;
    if(dot(n,wi)<=0)n=ng;
    float3 color=m.color;
    if(m.texture)color=color*texture(kg,t,h,m.texture);
    const Camera& c=kg->cam;
    if(type==2){film_write_pass_float3(out,s->path.throughput*color);return LABEL_NONE;}
    ShaderClosure sc{n};
    float3 wo,eval;
    float pdf;
    int label;
    if(type==1){
        ++kg->stats.transparent;
        if(++s->path.packed_num_hits>c.transparent)return LABEL_NONE;
        label=bsdf_transparent_sample(&sc,ng,wi,&eval,&wo,&pdf);
        s->path.throughput=s->path.throughput*color;
    }else{
        const uint dim=1+2*s->path.bounce;
        const float2 select=kg->lut[tabulated_sobol_shuffled_sample_index(kg,s->path.sample,dim,s->rng)];
        const float2 rand=kg->lut[tabulated_sobol_shuffled_sample_index(kg,s->path.sample,dim+1,s->rng)];
        float nv=min(1,max(0.00001f,dot(wi,n)));
        if(type==4 || (type==3 && select.y<m.trans*(1-m.metal))){
            ++kg->stats.glass;
            if(s->path.bounce>=c.bounces)return LABEL_NONE;
            float eta=inside?m.ior:1.f/m.ior;
            float cos2=1-eta*eta*(1-nv*nv);
            float ct=safe_sqrtf(max(0,cos2));
            if(cos2<=0 || select.x<fresnel(nv,eta,ct)){
                if(++s->glossy>c.glossy)return LABEL_NONE;
                ++kg->stats.reflection;
                wo=normalize(2*nv*n-wi);label=LABEL_REFLECT;
            }else{
                if(++s->transmission>c.transmission)return LABEL_NONE;
                ++kg->stats.refraction;
                wo=normalize((eta*nv-ct)*n-eta*wi);
                s->path.throughput=s->path.throughput*color;
                label=LABEL_TRANSMIT;
            }
        }else{
            const float3 light=c.sun;
            float nl=dot(n,light);
            float f=(m.ior-1)/(m.ior+1);
            float3 f0=m.metal*color+make_spectrum((1-m.metal)*f*f);
            float a=max(0.02f,m.rough*m.rough),a2=a*a;
            float3 kd=color;
            float prob=0;
            if(type==3){
                kd=kd*((1-m.metal)*(1-f*f));
                prob=0.15f+0.85f*m.metal;
            }
            if(nl>0 && dot(ng,light)>0){
                float3 direct=kd*bsdf_diffuse_eval(&sc,wi,light,&pdf);
                if(type==3){
                    float3 H=normalize(wi+light);
                    float nh=min(1,max(0,dot(n,H)));
                    float g=1+(a2-1)*nh*nh;
                    direct=direct+specular(f0,dot(wi,H))*(M_1_PI_F*a2*smith(nv,a2)*smith(nl,a2)/(4*nv*g*g));
                }
                Shadow *ss=integrator_shadow_path_init(kg,s,DEVICE_KERNEL_INTEGRATOR_INTERSECT_SHADOW,false);
                ss->shadow_path.throughput=s->path.throughput*direct*c.power;
                ss->ray={p,light,0.0001f,1.e20f,{0,h.prim,-1,-1}};
            }
            if(s->path.bounce>=c.bounces)return LABEL_NONE;
            if(select.x<prob){
                if(++s->glossy>c.glossy)return LABEL_NONE;
                float2 d=sample_uniform_disk(rand);
                float3 X,Y;make_orthonormals(n,&X,&Y);
                float3 H=normalize(a*(d.x*X+d.y*Y)+safe_sqrtf(max(0,1-len_squared(d)))*n);
                float vh=dot(wi,H);
                wo=normalize(2*vh*H-wi);
                float l=dot(n,wo);
                if(l<=0||vh<=0||dot(wo,ng)<=0)return LABEL_NONE;
                float scale=smith(nv,a2)*smith(l,a2)*vh/(nv*max(1e-6f,dot(n,H))*prob);
                s->path.throughput=s->path.throughput*specular(f0,vh)*scale;
                label=LABEL_REFLECT;
                ++kg->stats.reflection;
            }else{
                if(++s->diffuse>c.diffuse)return LABEL_NONE;
                label=bsdf_diffuse_sample(&sc,ng,wi,rand,&eval,&wo,&pdf);
                if(pdf<=0)return LABEL_NONE;
                s->path.throughput=s->path.throughput*kd*eval*(1.f/((1-prob)*pdf));
            }
        }
        if(++s->path.bounce>1)++kg->stats.multi;
    }
    if(is_zero(s->path.throughput))return LABEL_NONE;
    s->ray.P=p;s->ray.D=wo;s->ray.tmin=0.0001f;
    ++kg->stats.secondary;
    return label;
}
