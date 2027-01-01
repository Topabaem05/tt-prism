#ifndef CHECK_LAYOUT
void launch(){
    uint worker=get_arg_val<uint>(0),workers=get_arg_val<uint>(1);
    const InterleavedAddrGen<true> src={.bank_base_address=get_arg_val<uint>(2),.page_size=4096};
    const InterleavedAddrGen<true> out={.bank_base_address=get_arg_val<uint>(4),.page_size=4096};
    const InterleavedAddrGen<true> stats={.bank_base_address=get_arg_val<uint>(5),.page_size=64};
    Device *kg=reinterpret_cast<Device*>(get_write_ptr(0));
    kg->pages=get_arg_val<uint>(3);
    kg->tag=~0u;
    kg->tree_count=get_arg_val<uint>(6);
    kg->stats={};
    noc_async_read(src.get_noc_addr(0,0),reinterpret_cast<uint>(&kg->cam),sizeof(Camera));
    for(uint i=0;i<(kg->tree_count+127)/128;++i){
        noc_async_read(src.get_noc_addr(i+1,0),reinterpret_cast<uint>(&kg->tree[i*128]),4096);
        if((i&15)==15)noc_async_read_barrier();
    }
    noc_async_read_barrier();
    asm volatile("" ::: "memory");
    kg->integrator={0,false,256};
    for(uint i=0;i<160;++i){
        uint base=i<128?reinterpret_cast<uint>(kg->lut):reinterpret_cast<uint>(kg->textures)-128*4096;
        noc_async_read(src.get_noc_addr(i+1+(kg->tree_count+127)/128,0),base+i*4096,4096);
        if((i&15)==15)noc_async_read_barrier();
    }
    asm volatile("" ::: "memory");
    const Camera& c=kg->cam;
    uint total=c.width*c.height;
    KernelWorkTile tile={int(c.offset)};
    for(uint page=worker;page*256<total;page+=workers){
        for(uint j=0;j<256;j++){
            uint pixel=page*256+j;
            float *f=kg->film[j];
            f[0]=f[1]=f[2]=f[3]=0;
            if(pixel>=total)continue;
            float aux[3]={};
            uint taken=0;
            for(uint sample=0;sample<c.samples;++sample){
                float before[3]={f[0],f[1],f[2]};
                if(integrator_init_from_camera(kg,&kg->state,&tile,f,pixel%c.width,pixel/c.width,sample)){
                    integrator_megakernel(kg,&kg->state,f);
                    film_write_pass_float4(f,{0,0,0,1});
                }else ++kg->stats.errors;
                taken=sample+1;
                if(sample_is_class_A(0,sample+c.offset)){
                    for(int k=0;k<3;++k)aux[k]+=2*(f[k]-before[k]);
                }
                if(c.threshold>0 && sample>c.min_samples && !(taken&15)){
                    float intensity=(f[0]+f[1]+f[2])/taken;
                    float error=(fabsf(f[0]-aux[0])+fabsf(f[1]-aux[1])+fabsf(f[2]-aux[2]))/taken;
                    if(error<c.threshold*(0.0001f+(intensity<1?safe_sqrtf(intensity):intensity))){
                        ++kg->stats.converged;break;
                    }
                }
            }
            for(int k=0;k<3;++k){
                kg->auxiliary[j][k]=aux[k];f[k]/=float(taken);
            }
            kg->auxiliary[j][3]=0;
        }
        asm volatile("" ::: "memory");
        noc_async_write(reinterpret_cast<uint>(kg->film),out.get_noc_addr(page,0),4096);
        noc_async_write(reinterpret_cast<uint>(kg->auxiliary),out.get_noc_addr(page+(total+255)/256,0),4096);
        noc_async_write_barrier();
    }
    asm volatile("" ::: "memory");
    noc_async_write(reinterpret_cast<uint>(&kg->stats),stats.get_noc_addr(worker,0),64);
    noc_async_write_barrier();
}
#endif
}
#ifndef CHECK_LAYOUT
void kernel_main(){p150::launch();}
#endif
