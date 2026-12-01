#include "ds4_ergo_gpu.h"

static int ergo_buffer(const ds4_gpu_tensor *t,uint64_t bytes) {
    return t && ds4_gpu_tensor_buffer(t) && ds4_gpu_tensor_bytes(t)>=bytes;
}
static void ergo_bind(id<MTLComputeCommandEncoder> enc,const ds4_gpu_tensor *t,uint32_t index) {
    [enc setBuffer:ds4_gpu_tensor_buffer(t) offset:ds4_gpu_tensor_offset(t) atIndex:index];
}
int ds4_gpu_ergo_round_bf16(ds4_gpu_tensor *tensor, uint32_t n) {
    if ((!g_initialized && !ds4_gpu_init()) || !n ||
        !ergo_buffer(tensor, (uint64_t)n * sizeof(float))) return 0;
    id<MTLComputePipelineState> pipeline = ds4_gpu_get_pipeline("ergo_round_bf16");
    if (!pipeline) return 0;
    int owned = 0;
    id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
    if (!cb) return 0;
    id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
    [enc setComputePipelineState:pipeline];
    ergo_bind(enc, tensor, 0);
    [enc setBytes:&n length:sizeof(n) atIndex:1];
    [enc dispatchThreads:MTLSizeMake(n, 1, 1)
      threadsPerThreadgroup:MTLSizeMake(MIN(n, 256u), 1, 1)];
    ds4_gpu_end_compute_encoder(cb, enc);
    return ds4_gpu_finish_command_buffer(cb, owned, "Ergo BF16 rounding");
}

int ds4_gpu_ergo_relu2(ds4_gpu_tensor *out,const ds4_gpu_tensor *x,uint32_t n) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!n || !ergo_buffer(out,(uint64_t)n*4) || !ergo_buffer(x,(uint64_t)n*4)) return 0;
    id<MTLComputePipelineState> p = ds4_gpu_get_pipeline("ergo_relu2");
    if (!p) return 0;
    int owned=0; id<MTLCommandBuffer> cb=ds4_gpu_command_buffer(&owned); if (!cb) return 0;
    id<MTLComputeCommandEncoder> enc=ds4_gpu_compute_encoder(cb);
    [enc setComputePipelineState:p]; ergo_bind(enc,x,0);ergo_bind(enc,out,1);
    [enc setBytes:&n length:sizeof(n) atIndex:2];
    [enc dispatchThreads:MTLSizeMake(n,1,1) threadsPerThreadgroup:MTLSizeMake(MIN(n,256u),1,1)];
    ds4_gpu_end_compute_encoder(cb,enc);
    return ds4_gpu_finish_command_buffer(cb,owned,"Ergo ReLU2");
}
int ds4_gpu_ergo_residual(ds4_gpu_tensor *out,const ds4_gpu_tensor *branch,
        const ds4_gpu_tensor *residual,const ds4_gpu_tensor *gate,uint32_t n) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!n || !ergo_buffer(out,(uint64_t)n*4) || !ergo_buffer(branch,(uint64_t)n*4) ||
        !ergo_buffer(residual,(uint64_t)n*4) || !ergo_buffer(gate,(uint64_t)n*4)) return 0;
    id<MTLComputePipelineState> p = ds4_gpu_get_pipeline("ergo_residual");
    if (!p) return 0;
    int owned=0; id<MTLCommandBuffer> cb=ds4_gpu_command_buffer(&owned); if (!cb) return 0;
    id<MTLComputeCommandEncoder> enc=ds4_gpu_compute_encoder(cb);
    [enc setComputePipelineState:p];ergo_bind(enc,branch,0);ergo_bind(enc,residual,1);
    ergo_bind(enc,gate,2);ergo_bind(enc,out,3);[enc setBytes:&n length:sizeof(n) atIndex:4];
    [enc dispatchThreads:MTLSizeMake(n,1,1) threadsPerThreadgroup:MTLSizeMake(MIN(n,256u),1,1)];
    ds4_gpu_end_compute_encoder(cb,enc);
    return ds4_gpu_finish_command_buffer(cb,owned,"Ergo residual mix");
}
int ds4_gpu_ergo_attention(ds4_gpu_tensor *out,const ds4_gpu_tensor *qkv,
        const ds4_gpu_tensor *qn,const ds4_gpu_tensor *kn,ds4_gpu_tensor *q,
        ds4_gpu_tensor *kc,ds4_gpu_tensor *vc,uint32_t heads,uint32_t kv_heads,
        uint32_t dim,uint32_t pos,uint32_t capacity,uint32_t window,float eps,float theta,bool bf16) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!heads || !kv_heads || heads%kv_heads || !dim || dim%2 || dim>256 ||
        !capacity || pos==UINT32_MAX || (window ? capacity!=window : pos>=capacity) ||
        !(eps>0) || !(theta>0)) return 0;
    uint64_t qbytes=(uint64_t)heads*dim*4,kvbytes=(uint64_t)capacity*kv_heads*dim*(bf16 ? 2u : 4u);
    if (!ergo_buffer(out,qbytes) || !ergo_buffer(q,qbytes) ||
        !ergo_buffer(qkv,(uint64_t)(heads+2*kv_heads)*dim*4) ||
        !ergo_buffer(qn,dim*4) || !ergo_buffer(kn,dim*4) ||
        !ergo_buffer(kc,kvbytes) || !ergo_buffer(vc,kvbytes)) return 0;
    id<MTLComputePipelineState> prep = ds4_gpu_get_pipeline("ergo_prepare_qkv");
    id<MTLComputePipelineState> attn = ds4_gpu_get_pipeline("ergo_attention");
    if (!prep || !attn) return 0;
    struct { uint32_t heads,kv_heads,dim,pos,capacity,window; float eps; uint32_t bf16; }
        args={heads,kv_heads,dim,pos,capacity,window,eps,bf16};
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
    ergo_bind(enc,qkv,1);ergo_bind(enc,qn,2);ergo_bind(enc,kn,3);
    [enc setBytes:rope length:dim*4 atIndex:4];
    ergo_bind(enc,q,5);ergo_bind(enc,kc,6);ergo_bind(enc,vc,7);
    uint32_t count=(heads+kv_heads)*dim;
    [enc dispatchThreads:MTLSizeMake(count,1,1) threadsPerThreadgroup:MTLSizeMake(MIN(count,256u),1,1)];
    ds4_gpu_end_compute_encoder(cb,enc);
    enc=ds4_gpu_compute_encoder(cb);
    [enc setComputePipelineState:attn]; [enc setBytes:&args length:sizeof(args) atIndex:0];
    ergo_bind(enc,q,1);ergo_bind(enc,kc,2);ergo_bind(enc,vc,3);ergo_bind(enc,out,4);
    [enc dispatchThreadgroups:MTLSizeMake(heads, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    ds4_gpu_end_compute_encoder(cb,enc);
    return ds4_gpu_finish_command_buffer(cb,owned,"Ergo GQA attention");
}

int ds4_gpu_ergo_encode_expert(const void *arena, uint64_t arena_bytes,
    uint64_t up, uint64_t down, uint32_t down_type, uint32_t hidden, uint32_t intermediate,
    const ds4_gpu_tensor *input, ds4_gpu_tensor *mid, ds4_gpu_tensor *output, bool bf16) {
    const uint32_t mxfp4 = 39;
    if (!g_batch_cb) return 0;
    return ds4_gpu_qwen4_multi_gemv_tensor(input, 1, hidden, 1, &mid,
                 arena, arena_bytes, &up, &mxfp4, &intermediate) &&
             (!bf16 || ds4_gpu_ergo_round_bf16(mid, intermediate)) &&
             ds4_gpu_ergo_relu2(mid, mid, intermediate) &&
             (!bf16 || ds4_gpu_ergo_round_bf16(mid, intermediate)) &&
             ds4_gpu_qwen4_multi_gemv_tensor(mid, 1, intermediate, 1, &output,
                 arena, arena_bytes, &down, &down_type, &hidden) &&
             (!bf16 || ds4_gpu_ergo_round_bf16(output, hidden));
}

int ds4_gpu_ergo_cached_expert(ds4_ergo_cache *cache,
    const void *arena, uint64_t arena_bytes, const ds4_ergo_expert_weights *weights,
    uint32_t layer, uint32_t expert, uint32_t hidden, uint32_t intermediate,
    const ds4_gpu_tensor *input, ds4_gpu_tensor *mid, ds4_gpu_tensor *output, bool bf16) {
    if (!weights || !arena || !hidden || !intermediate || hidden % 32 ||
        intermediate % 32 || weights->up.shape[1] != intermediate ||
        weights->up.shape[2] != hidden / 2 ||
        weights->down.shape[1] != hidden ||
        weights->down.shape[2] != intermediate / 2) return 0;

    /* A miss can overwrite a slot used by a previous command buffer. */
    if (g_batch_cb || !ds4_gpu_synchronize()) return 0;
    uint64_t up, down;
    if (!ds4_ergo_cache_get(cache, layer, expert, &weights->up,
                            &weights->up_scales, &weights->down,
                            &weights->down_scales, &up, &down)) return 0;
    if (!ds4_gpu_begin_commands()) return 0;
    int ok = ds4_gpu_ergo_encode_expert(arena, arena_bytes, up, down, 39, hidden,
                                         intermediate, input, mid, output, bf16);
    return ds4_gpu_end_commands() && ok;
}
