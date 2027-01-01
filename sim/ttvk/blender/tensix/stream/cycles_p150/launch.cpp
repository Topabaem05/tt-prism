#ifndef CHECK_LAYOUT
void launch(){
    uint worker=get_arg_val<uint>(0),workers=get_arg_val<uint>(1);
    const InterleavedAddrGen<true> src={.bank_base_address=get_arg_val<uint>(2),.page_size=4096};
    const InterleavedAddrGen<true> out={.bank_base_address=get_arg_val<uint>(4),.page_size=4096};
    const InterleavedAddrGen<true> stats={.bank_base_address=get_arg_val<uint>(5),.page_size=32};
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
    kg->integrator={0,false};
    const Camera& c=kg->cam;
    uint total=c.width*c.height;
    KernelWorkTile tile={0};
    for(uint page=worker;page*256<total;page+=workers){
        for(uint j=0;j<256;j++){
            uint pixel=page*256+j;
            float *f=kg->film[j];
            f[0]=f[1]=f[2]=f[3]=0;
            if(pixel>=total)continue;
            for(uint sample=0;sample<c.samples;++sample){
                if(integrator_init_from_camera(kg,&kg->state,&tile,f,pixel%c.width,pixel/c.width,sample)){
                    integrator_megakernel(kg,&kg->state,f);
                    film_write_pass_float4(f,{0,0,0,1});
                }else ++kg->stats.errors;
            }
            for(int k=0;k<4;++k)f[k]/=float(c.samples);
        }
        asm volatile("" ::: "memory");
        noc_async_write(reinterpret_cast<uint>(kg->film),out.get_noc_addr(page,0),4096);
        noc_async_write_barrier();
    }
    asm volatile("" ::: "memory");
    noc_async_write(reinterpret_cast<uint>(&kg->stats),stats.get_noc_addr(worker,0),32);
    noc_async_write_barrier();
}
#endif
}
#ifndef CHECK_LAYOUT
void kernel_main(){p150::launch();}
#endif
