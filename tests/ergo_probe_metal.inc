#include "ergo_probe.h"

static id<MTLComputePipelineState> ergo_probe_pipeline(NSString *name) {
    static id<MTLLibrary> library;
    if (!library) {
        NSError *error = nil;
        NSString *source = [NSString stringWithContentsOfFile:@"tests/ergo_probe.metal"
            encoding:NSUTF8StringEncoding error:&error];
        if (!source) { fprintf(stderr,"Ergo source: %s\n",error.description.UTF8String); return nil; }
        MTLCompileOptions *options = [MTLCompileOptions new];
        options.mathMode = MTLMathModeSafe;
        library = [g_device newLibraryWithSource:source options:options error:&error];
        if (!library) { fprintf(stderr,"Ergo shader: %s\n",error.description.UTF8String); return nil; }
    }
    NSError *error = nil;
    id<MTLComputePipelineState> pipeline = [g_device newComputePipelineStateWithFunction:
        [library newFunctionWithName:name] error:&error];
    if (!pipeline) fprintf(stderr,"Ergo pipeline: %s\n",error.description.UTF8String);
    return pipeline;
}
static int ergo_probe_buffer(const ds4_gpu_tensor *t,uint64_t bytes) {
    return t && ds4_gpu_tensor_buffer(t) && ds4_gpu_tensor_bytes(t)>=bytes;
}
static void ergo_probe_bind(id<MTLComputeCommandEncoder> enc,const ds4_gpu_tensor *t,uint32_t index) {
    [enc setBuffer:ds4_gpu_tensor_buffer(t) offset:ds4_gpu_tensor_offset(t) atIndex:index];
}
int ds4_gpu_ergo_relu2(ds4_gpu_tensor *out,const ds4_gpu_tensor *x,uint32_t n) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!n || !ergo_probe_buffer(out,(uint64_t)n*4) || !ergo_probe_buffer(x,(uint64_t)n*4)) return 0;
    static id<MTLComputePipelineState> p; if (!p) p=ergo_probe_pipeline(@"ergo_relu2"); if (!p) return 0;
    int owned=0; id<MTLCommandBuffer> cb=ds4_gpu_command_buffer(&owned); if (!cb) return 0;
    id<MTLComputeCommandEncoder> enc=ds4_gpu_compute_encoder(cb);
    [enc setComputePipelineState:p]; ergo_probe_bind(enc,x,0);ergo_probe_bind(enc,out,1);
    [enc setBytes:&n length:sizeof(n) atIndex:2];
    [enc dispatchThreads:MTLSizeMake(n,1,1) threadsPerThreadgroup:MTLSizeMake(MIN(n,256u),1,1)];
    ds4_gpu_end_compute_encoder(cb,enc);
    return ds4_gpu_finish_command_buffer(cb,owned,"Ergo ReLU2");
}
int ds4_gpu_ergo_residual(ds4_gpu_tensor *out,const ds4_gpu_tensor *branch,
        const ds4_gpu_tensor *residual,const ds4_gpu_tensor *gate,uint32_t n) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!n || !ergo_probe_buffer(out,(uint64_t)n*4) || !ergo_probe_buffer(branch,(uint64_t)n*4) ||
        !ergo_probe_buffer(residual,(uint64_t)n*4) || !ergo_probe_buffer(gate,(uint64_t)n*4)) return 0;
    static id<MTLComputePipelineState> p; if (!p) p=ergo_probe_pipeline(@"ergo_residual"); if (!p) return 0;
    int owned=0; id<MTLCommandBuffer> cb=ds4_gpu_command_buffer(&owned); if (!cb) return 0;
    id<MTLComputeCommandEncoder> enc=ds4_gpu_compute_encoder(cb);
    [enc setComputePipelineState:p];ergo_probe_bind(enc,branch,0);ergo_probe_bind(enc,residual,1);
    ergo_probe_bind(enc,gate,2);ergo_probe_bind(enc,out,3);[enc setBytes:&n length:sizeof(n) atIndex:4];
    [enc dispatchThreads:MTLSizeMake(n,1,1) threadsPerThreadgroup:MTLSizeMake(MIN(n,256u),1,1)];
    ds4_gpu_end_compute_encoder(cb,enc);
    return ds4_gpu_finish_command_buffer(cb,owned,"Ergo residual mix");
}
int ds4_gpu_ergo_attention(ds4_gpu_tensor *out,const ds4_gpu_tensor *qkv,
        const ds4_gpu_tensor *qn,const ds4_gpu_tensor *kn,ds4_gpu_tensor *q,
        ds4_gpu_tensor *kc,ds4_gpu_tensor *vc,uint32_t heads,uint32_t kv_heads,
        uint32_t dim,uint32_t pos,uint32_t capacity,uint32_t window,float eps,float theta) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!heads || !kv_heads || heads%kv_heads || !dim || dim%2 || dim>256 ||
        !capacity || pos==UINT32_MAX || (window ? capacity!=window : pos>=capacity) ||
        !(eps>0) || !(theta>0)) return 0;
    uint64_t qbytes=(uint64_t)heads*dim*4,kvbytes=(uint64_t)capacity*kv_heads*dim*4;
    if (!ergo_probe_buffer(out,qbytes) || !ergo_probe_buffer(q,qbytes) ||
        !ergo_probe_buffer(qkv,(uint64_t)(heads+2*kv_heads)*dim*4) ||
        !ergo_probe_buffer(qn,dim*4) || !ergo_probe_buffer(kn,dim*4) ||
        !ergo_probe_buffer(kc,kvbytes) || !ergo_probe_buffer(vc,kvbytes)) return 0;
    static id<MTLComputePipelineState> prep,attn;
    if (!prep) prep=ergo_probe_pipeline(@"ergo_prepare_qkv");
    if (!attn) attn=ergo_probe_pipeline(@"ergo_attention");
    if (!prep || !attn) return 0;
    struct { uint32_t heads,kv_heads,dim,pos,capacity,window; float eps; }
        args={heads,kv_heads,dim,pos,capacity,window,eps};
    float rope[256];
    for (uint32_t i=0;i<dim/2;i++) {
        // Match the reference's FP32 inverse frequencies and FP64 angles.
        float inv=1.0f/powf(theta,(float)(2*i)/(float)dim);
        double angle=(double)pos*inv;
        rope[2*i]=(float)cos(angle);rope[2*i+1]=(float)sin(angle);
    }
    int owned=0; id<MTLCommandBuffer> cb=ds4_gpu_command_buffer(&owned); if (!cb) return 0;
    id<MTLComputeCommandEncoder> enc=ds4_gpu_compute_encoder(cb);
    [enc setComputePipelineState:prep]; [enc setBytes:&args length:sizeof(args) atIndex:0];
    ergo_probe_bind(enc,qkv,1);ergo_probe_bind(enc,qn,2);ergo_probe_bind(enc,kn,3);
    [enc setBytes:rope length:dim*4 atIndex:4];
    ergo_probe_bind(enc,q,5);ergo_probe_bind(enc,kc,6);ergo_probe_bind(enc,vc,7);
    uint32_t count=(heads+kv_heads)*dim;
    [enc dispatchThreads:MTLSizeMake(count,1,1) threadsPerThreadgroup:MTLSizeMake(MIN(count,256u),1,1)];
    ds4_gpu_end_compute_encoder(cb,enc);
    enc=ds4_gpu_compute_encoder(cb);
    [enc setComputePipelineState:attn]; [enc setBytes:&args length:sizeof(args) atIndex:0];
    ergo_probe_bind(enc,q,1);ergo_probe_bind(enc,kc,2);ergo_probe_bind(enc,vc,3);ergo_probe_bind(enc,out,4);
    count=heads*dim;
    [enc dispatchThreads:MTLSizeMake(count,1,1) threadsPerThreadgroup:MTLSizeMake(MIN(count,256u),1,1)];
    ds4_gpu_end_compute_encoder(cb,enc);
    return ds4_gpu_finish_command_buffer(cb,owned,"Ergo GQA attention");
}
