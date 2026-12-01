#define _DARWIN_C_SOURCE
#include "ds4_ergo_gpu.h"
#include <fcntl.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

enum { D=32, H=64, T=9, E=4, K=2, QH=4, KH=2, HD=8 };
static ds4_gpu_tensor *pool[4096];
static size_t npool;
static struct { char name[160]; uint64_t offset, count; } entries[80];
static size_t nentries;
static void *model;
static uint64_t model_bytes;
static int model_fd;
static float resident_output[4][T*D];
#define CHECK(expr) do { if (!(expr)) { fprintf(stderr,"FAIL %s:%d: %s\n",__FILE__,__LINE__,#expr); exit(1); } } while(0)
static ds4_gpu_tensor *alloc(uint64_t count) {
    CHECK(npool < sizeof(pool)/sizeof(pool[0]));
    ds4_gpu_tensor *p=ds4_gpu_tensor_alloc(count*4); CHECK(p); pool[npool++]=p; return p;
}
static ds4_gpu_tensor *view(ds4_gpu_tensor *p, uint64_t off, uint64_t count) {
    CHECK(npool < sizeof(pool)/sizeof(pool[0]));
    ds4_gpu_tensor *v=ds4_gpu_tensor_view(p,off*4,count*4); CHECK(v); pool[npool++]=v; return v;
}
static size_t entry(const char *name) {
    for(size_t i=0;i<nentries;i++) if(!strcmp(entries[i].name,name)) return i;
    fprintf(stderr,"missing fixture tensor %s\n",name); exit(1);
}
static uint64_t offset(const char *name) { return entries[entry(name)].offset; }
static float *values(const char *name) { return (float *)((char *)model+offset(name)); }
static ds4_gpu_tensor *load(const char *name) {
    size_t i=entry(name); ds4_gpu_tensor *p=alloc(entries[i].count);
    CHECK(ds4_gpu_tensor_write(p,0,values(name),entries[i].count*4)); return p;
}
static int compare(const char *name, ds4_gpu_tensor *p) {
    size_t count=entries[entry(name)].count;
    float *got=malloc(count*4), *ref=values(name); CHECK(got);
    CHECK(ds4_gpu_tensor_read(p,0,got,count*4));
    float worst=0;
    for(size_t i=0;i<count;i++) {
        CHECK(isfinite(got[i]));
        float diff=fabsf(got[i]-ref[i]); if(diff>worst) worst=diff;
        if(diff>3e-4f+3e-4f*fabsf(ref[i])) {
            fprintf(stderr,"FAIL %s[%zu]: %.9g vs %.9g\n",name,i,got[i],ref[i]); free(got); return 0;
        }
    }
    printf("  %s max_abs_error=%.9g PASS\n",name,worst); free(got); return 1;
}
static void mat(ds4_gpu_tensor *out, const char *name, ds4_gpu_tensor *in, int cols,int rows) {
    CHECK(ds4_gpu_matmul_f32_tensor(out,model,model_bytes,offset(name),cols,rows,in,1));
}
static void norm(ds4_gpu_tensor *out, const char *name,ds4_gpu_tensor *in,int n) {
    CHECK(ds4_gpu_rms_norm_weight_tensor(out,in,model,model_bytes,offset(name),n,1e-12f));
}
static void read_exact(int fd,void *dst,size_t n,uint64_t off) {
    size_t done=0; while(done<n) { ssize_t r=pread(fd,(char *)dst+done,n-done,off+done); CHECK(r>0); done+=(size_t)r; }
}
static void block_case(int layer, int streamed) {
    char path[256]; snprintf(path,sizeof(path),"tests/test-vectors/ergo/layer%d.txt",layer);
    FILE *f=fopen(path,"r"); CHECK(f); nentries=0;
    while(nentries<80 && fscanf(f,"%159s %llu %llu",entries[nentries].name,
          (unsigned long long *)&entries[nentries].offset,(unsigned long long *)&entries[nentries].count)==3) nentries++;
    CHECK(!ferror(f)); fclose(f);
    snprintf(path,sizeof(path),"tests/test-vectors/ergo/layer%d.bin",layer);
    model_fd=open(path,O_RDONLY); CHECK(model_fd>=0); struct stat st; CHECK(!fstat(model_fd,&st)); model_bytes=st.st_size;
    model=mmap(NULL,model_bytes,PROT_READ,MAP_PRIVATE,model_fd,0); CHECK(model!=MAP_FAILED);
    CHECK(ds4_gpu_set_model_map(model,model_bytes));
    uint64_t staging_bytes=(2*D*H+D)*4;
    void *stage=mmap(NULL,staging_bytes,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANON,-1,0); CHECK(stage!=MAP_FAILED);
    if(streamed) CHECK(ds4_gpu_set_model_map_range(stage,staging_bytes,0,staging_bytes,D*H*4));
    ds4_gpu_tensor *input=load("input"), *output=alloc(T*D), *attention=alloc(T*D);
    ds4_gpu_tensor *after_attn=alloc(T*D),*ffnin=alloc(T*D),*ffnout=alloc(T*D);
    ds4_gpu_tensor *qkv=alloc((QH+2*KH)*HD),*q=alloc(D),*heads=alloc(D);
    uint32_t capacity=layer==3?T:4;
    ds4_gpu_tensor *kc=alloc(capacity*KH*HD),*vc=alloc(capacity*KH*HD);
    CHECK(ds4_gpu_tensor_fill_f32(kc,NAN,capacity*KH*HD));
    CHECK(ds4_gpu_tensor_fill_f32(vc,NAN,capacity*KH*HD));
    ds4_gpu_tensor *qn=load("self_attn.q_norm.weight"),*kn=load("self_attn.k_norm.weight");
    ds4_gpu_tensor *ag=load("attention_residual_gate.weight"),*fg=load("feedforward_residual_gate.weight");
    ds4_gpu_tensor *tmp=alloc(D),*mid=alloc(H),*raw=alloc(D);
    ds4_gpu_tensor *logits=alloc(E),*ids=alloc(K),*weights=alloc(K),*probs=alloc(E);
    ds4_gpu_tensor *parts=alloc((K+1)*D),*mixweights=alloc(K+1);
    printf("Ergo layer %d (%s), local ring=%u global=%d\n",layer,streamed?"one-expert explicit pread staging":"resident",capacity,layer==3);
    for(uint32_t t=0;t<T;t++) {
        ds4_gpu_tensor *x=view(input,t*D,D),*a=view(attention,t*D,D),*r=view(after_attn,t*D,D);
        ds4_gpu_tensor *fi=view(ffnin,t*D,D),*fo=view(ffnout,t*D,D),*o=view(output,t*D,D);
        norm(tmp,"input_layernorm.weight",x,D);
        mat(qkv,"self_attn.qkv_proj.weight",tmp,D,(QH+2*KH)*HD);
        CHECK(ds4_gpu_ergo_attention(heads,qkv,qn,kn,q,kc,vc,QH,KH,HD,t,capacity,layer==3?0:4,1e-12f,1e6f,false));
        mat(a,"self_attn.o_proj.weight",heads,D,D);
        norm(tmp,"post_attention_layernorm.weight",a,D);
        CHECK(ds4_gpu_ergo_residual(r,tmp,x,ag,D));
        norm(fi,"pre_feedforward_layernorm.weight",r,D);
        if(!layer) {
            mat(mid,"mlp.up_proj.weight",fi,D,H); CHECK(ds4_gpu_ergo_relu2(mid,mid,H));
            mat(fo,"mlp.down_proj.weight",mid,H,D);
        } else {
            mat(logits,"mlp.gate.linear.weight",fi,D,E);
            CHECK(ds4_gpu_glm_router_select_tensor(ids,weights,probs,model,model_bytes,
                offset("mlp.gate.e_score_correction_bias"),logits,E,K,sqrtf(8.0f)));
            int32_t selected[K]; float w[K+1];
            CHECK(ds4_gpu_tensor_read(ids,0,selected,sizeof(selected)));
            CHECK(ds4_gpu_tensor_read(weights,0,w,K*4)); w[K]=1;
            CHECK(ds4_gpu_tensor_write(mixweights,0,w,sizeof(w)));
            for(int s=0;s<K;s++) {
                CHECK(selected[s]>=0 && selected[s]<E);
                int e=selected[s], order=selected[0]<selected[1]?s:1-s;
                CHECK((float)e==values("expected.ids")[t*K+order]);
                CHECK(fabsf(w[s]-values("expected.weights")[t*K+order])<1e-5f);
                uint64_t up=offset("mlp.experts.up_proj")+e*D*H*4;
                uint64_t down=offset("mlp.experts.down_proj")+e*D*H*4;
                uint64_t scale=offset("mlp.experts.post_expert_norm.weight")+e*D*4;
                ds4_gpu_tensor *part=view(parts,s*D,D);
                const void *map=model; uint64_t bytes=model_bytes;
                if(streamed) {
                    // tensor_read above waited for GPU completion. The single slot
                    // is overwritten only after the previous expert has completed.
                    CHECK(ds4_gpu_synchronize());
                    read_exact(model_fd,stage,D*H*4,up);
                    read_exact(model_fd,(char *)stage+D*H*4,D*H*4,down);
                    read_exact(model_fd,(char *)stage+2*D*H*4,D*4,scale);
                    up=0; down=D*H*4; scale=2*D*H*4; map=stage; bytes=staging_bytes;
                }
                CHECK(ds4_gpu_matmul_f32_tensor(mid,map,bytes,up,D,H,fi,1));
                CHECK(ds4_gpu_ergo_relu2(mid,mid,H));
                CHECK(ds4_gpu_matmul_f32_tensor(raw,map,bytes,down,H,D,mid,1));
                CHECK(ds4_gpu_rms_norm_weight_tensor(part,raw,map,bytes,scale,D,1e-12f));
            }
            mat(mid,"mlp.shared_experts.up_proj.weight",fi,D,H); CHECK(ds4_gpu_ergo_relu2(mid,mid,H));
            mat(raw,"mlp.shared_experts.down_proj.weight",mid,H,D);
            norm(view(parts,K*D,D),"mlp.shared_experts.norm.weight",raw,D);
            CHECK(ds4_gpu_hc_weighted_sum_tensor(fo,parts,mixweights,D,K+1));
        }
        norm(tmp,"post_feedforward_layernorm.weight",fo,D);
        CHECK(ds4_gpu_ergo_residual(o,tmp,r,fg,D));
    }
    CHECK(compare("expected.self_attn",attention));
    CHECK(compare("expected.attention_residual_gate",after_attn));
    CHECK(compare("expected.pre_feedforward_layernorm",ffnin));
    CHECK(compare("expected.mlp",ffnout));
    CHECK(compare("expected.output",output));
    float output_values[T*D]; CHECK(ds4_gpu_tensor_read(output,0,output_values,sizeof(output_values)));
    if(streamed) { CHECK(!memcmp(output_values,resident_output[layer],sizeof(output_values)));puts("  streamed/resident block output: bit-identical PASS"); }
    else memcpy(resident_output[layer],output_values,sizeof(output_values));
    CHECK(ds4_gpu_synchronize()); while(npool) ds4_gpu_tensor_free(pool[--npool]);
    ds4_gpu_cleanup(); munmap(stage,staging_bytes);munmap(model,model_bytes);close(model_fd);
}
static void attention_case(void) {
    FILE *f=fopen("tests/test-vectors/ergo/attention.txt","r"); CHECK(f);nentries=0;
    while(nentries<80 && fscanf(f,"%159s %llu %llu",entries[nentries].name,
          (unsigned long long *)&entries[nentries].offset,(unsigned long long *)&entries[nentries].count)==3) nentries++;
    fclose(f);model_fd=open("tests/test-vectors/ergo/attention.bin",O_RDONLY);CHECK(model_fd>=0);
    struct stat st;CHECK(!fstat(model_fd,&st));model_bytes=st.st_size;
    model=mmap(NULL,model_bytes,PROT_READ,MAP_PRIVATE,model_fd,0);CHECK(model!=MAP_FAILED);
    ds4_gpu_tensor *input=load("qkv"),*qn=load("qn"),*kn=load("kn"),*q=alloc(2048);
    for(int kind=0;kind<3;kind++) {
        uint32_t capacity=kind==2?9:4,start=kind==1?1048567:0;
        ds4_gpu_tensor *kc=alloc(capacity*256),*vc=alloc(capacity*256),*out=alloc(9*2048);
        CHECK(ds4_gpu_tensor_fill_f32(kc,NAN,capacity*256));CHECK(ds4_gpu_tensor_fill_f32(vc,NAN,capacity*256));
        for(uint32_t t=0;t<9;t++) CHECK(ds4_gpu_ergo_attention(view(out,t*2048,2048),view(input,t*2560,2560),
            qn,kn,q,kc,vc,16,2,128,start+t,capacity,kind==2?0:4,1e-12f,1e6f,false));
        printf("Ergo attention head_dim=128, start=%u, %s\n",start,kind==2?"NoPE":"interleaved RoPE");
        CHECK(compare(kind==2?"expected.global":kind==1?"expected.long":"expected.local",view(out,3*2048,6*2048)));
    }
    CHECK(ds4_gpu_synchronize());while(npool)ds4_gpu_tensor_free(pool[--npool]);ds4_gpu_cleanup();
    munmap(model,model_bytes);close(model_fd);
}
/* Reconstruct the original adjacent-nibble source from the verified packed
 * fixture so the cache exercises file reads, conversion, and Metal together. */
static void write_source_matrix(FILE *file, const uint8_t *packed, uint32_t rows,
                                uint32_t cols, ds4_ergo_tensor *codes,
                                ds4_ergo_tensor *scales) {
    uint64_t blocks = (uint64_t)rows * cols / 32;
    uint64_t start = (uint64_t)ftello(file);
    *codes = (ds4_ergo_tensor){fileno(file), DS4_ERGO_U8, 3,
        {1, rows, cols / 2}, start, blocks * 16};
    *scales = (ds4_ergo_tensor){fileno(file), DS4_ERGO_U8, 3,
        {1, rows, cols / 32}, start + blocks * 16, blocks};
    for (uint64_t b = 0; b < blocks; b++) {
        uint8_t adjacent[16];
        const uint8_t *v = packed + b * 17 + 1;
        for (unsigned i = 0; i < 8; i++) {
            adjacent[i] = (v[2*i] & 15) | ((v[2*i+1] & 15) << 4);
            adjacent[i+8] = (v[2*i] >> 4) | (v[2*i+1] & 240);
        }
        CHECK(fwrite(adjacent, 1, sizeof(adjacent), file) == sizeof(adjacent));
    }
    for (uint64_t b = 0; b < blocks; b++) CHECK(fputc(packed[b*17], file) != EOF);
}

static void real_expert(const char *base) {
    char path[1024]; snprintf(path,sizeof(path),"%s.txt",base);
    FILE *f=fopen(path,"r"); CHECK(f); nentries=0;
    while(nentries<80 && fscanf(f,"%159s %llu %llu",entries[nentries].name,
          (unsigned long long *)&entries[nentries].offset,(unsigned long long *)&entries[nentries].count)==3) {
        // Extractor manifests count bytes; comparison helpers count FP32 values.
        entries[nentries].count/=4; nentries++;
    }
    fclose(f); snprintf(path,sizeof(path),"%s.bin",base);
    model_fd=open(path,O_RDONLY); CHECK(model_fd>=0); struct stat st;
    CHECK(!fstat(model_fd,&st));model_bytes=st.st_size;
    model=mmap(NULL,model_bytes,PROT_READ,MAP_PRIVATE,model_fd,0);CHECK(model!=MAP_FAILED);
    CHECK(ds4_gpu_set_model_map(model,model_bytes));
    const uint32_t d=8192,h=4096;
    const uint64_t matrix=(uint64_t)d*h/32*17, bytes=2*matrix+d*4;
    CHECK(entries[entry("input")].count==d && entries[entry("up")].count*4==matrix &&
          entries[entry("down")].count*4==matrix && entries[entry("norm")].count==d);
    void *stage=mmap(NULL,bytes,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANON,-1,0);CHECK(stage!=MAP_FAILED);
    CHECK(ds4_gpu_set_model_map_range(stage,bytes,0,bytes,matrix));
    ds4_gpu_tensor *x=load("input"),*mid=alloc(h),*raw=alloc(d),*out=alloc(d);
    float *resident=malloc(d*4),*actual=malloc(d*4);CHECK(resident && actual);
    FILE *source = tmpfile();
    CHECK(source);
    ds4_ergo_expert_weights weights;
    write_source_matrix(source, (const uint8_t *)model + offset("up"), h, d,
                        &weights.up, &weights.up_scales);
    write_source_matrix(source, (const uint8_t *)model + offset("down"), d, h,
                        &weights.down, &weights.down_scales);
    CHECK(fflush(source) == 0);
    ds4_ergo_cache *cache = ds4_ergo_cache_create(stage, 2 * matrix, matrix);
    CHECK(cache);
    uint64_t up = offset("up"), down = offset("down");
    const uint32_t type = 39;
    CHECK(ds4_gpu_qwen4_multi_gemv_tensor(x, 1, d, 1, &mid, model, model_bytes, &up, &type, &h));
    CHECK(ds4_gpu_ergo_relu2(mid, mid, h));
    CHECK(ds4_gpu_qwen4_multi_gemv_tensor(mid, 1, h, 1, &raw, model, model_bytes, &down, &type, &d));
    CHECK(ds4_gpu_rms_norm_weight_tensor(out, raw, model, model_bytes, offset("norm"), d, 1e-12f));
    CHECK(ds4_gpu_tensor_read(out, 0, resident, d*4));
    for (uint32_t layer = 0; layer < 3; layer++) {
        CHECK(ds4_gpu_ergo_cached_expert(cache, stage, bytes, &weights, layer, 0, d, h, x, mid, raw, false));
        CHECK(ds4_gpu_ergo_cached_expert(cache, stage, bytes, &weights, layer, 0, d, h, x, mid, raw, false));
        CHECK(compare("expected.mid", mid));
        CHECK(compare("expected.raw", raw));
        CHECK(ds4_gpu_rms_norm_weight_tensor(out, raw, model, model_bytes, offset("norm"), d, 1e-12f));
        CHECK(compare("expected.output", out));
        CHECK(ds4_gpu_tensor_read(out, 0, actual, d*4));
        CHECK(!memcmp(actual, resident, d*4));
    }
    puts("Real Ergo expert Metal residency, hits and eviction: bit-identical PASS");
    ds4_ergo_cache_free(cache);
    fclose(source);
    free(resident);free(actual);
    CHECK(ds4_gpu_synchronize());while(npool) ds4_gpu_tensor_free(pool[--npool]);
    ds4_gpu_cleanup();munmap(stage,bytes);munmap(model,model_bytes);close(model_fd);
}
static void check_bf16_rounding(void) {
    const float input[] = {1.00390625f, 1.01171875f, -1.01171875f, 0.0f};
    const float expected[] = {1.0f, 1.015625f, -1.015625f, 0.0f};
    float actual[4];
    ds4_gpu_tensor *t = ds4_gpu_tensor_alloc(sizeof(input));
    CHECK(t && ds4_gpu_tensor_write(t, 0, input, sizeof(input)));
    CHECK(ds4_gpu_ergo_round_bf16(t, 4));
    CHECK(ds4_gpu_tensor_read(t, 0, actual, sizeof(actual)));
    CHECK(!memcmp(actual, expected, sizeof(expected)));
    ds4_gpu_tensor_free(t);
    puts("Ergo BF16 round-to-nearest-even: PASS");
}

static void check_bf16_kv(void) {
    const float qkv[] = {0, 0, 0, 0, 1.015625f, -2.0f};
    const float scale[] = {1, 1};
    ds4_gpu_tensor *input = alloc(6), *norm = alloc(2), *q = alloc(2), *out = alloc(2);
    ds4_gpu_tensor *k = ds4_gpu_tensor_alloc(4), *v = ds4_gpu_tensor_alloc(4);
    CHECK(k && v && ds4_gpu_tensor_write(input, 0, qkv, sizeof(qkv)));
    CHECK(ds4_gpu_tensor_write(norm, 0, scale, sizeof(scale)));
    CHECK(ds4_gpu_ergo_attention(out, input, norm, norm, q, k, v, 1, 1, 2, 0,
                                 1, 0, 1e-12f, 1e6f, true));
    float values[2];
    uint16_t encoded[2];
    CHECK(ds4_gpu_tensor_read(out, 0, values, sizeof(values)));
    CHECK(ds4_gpu_tensor_read(v, 0, encoded, sizeof(encoded)));
    CHECK(!memcmp(values, qkv + 4, sizeof(values)));
    CHECK(encoded[0] == 0x3f82 && encoded[1] == 0xc000);
    ds4_gpu_tensor_free(k);
    ds4_gpu_tensor_free(v);
    puts("Ergo BF16 KV uses two bytes per value: PASS");
}

static void check_full_attention_window(uint32_t window, uint32_t position) {
    enum { dim = 128, heads = 2 };
    uint32_t capacity = window ? window : position + 1;
    uint32_t first = position + 1 - capacity;
    float *values = calloc((size_t)capacity * dim, sizeof(*values));
    CHECK(values);
    for (uint32_t pos = first; pos < position; pos++)
        for (unsigned j = 0; j < dim; j++)
            values[(pos % capacity) * dim + j] = (float)(pos + j);
    float qkv[(heads + 2) * dim] = {0}, scale[dim], result[heads * dim];
    for (unsigned j = 0; j < dim; j++) {
        scale[j] = 1.0f;
        qkv[(heads + 1) * dim + j] = (float)(position + j);
    }
    ds4_gpu_tensor *input = alloc((heads + 2) * dim), *norm = alloc(dim);
    ds4_gpu_tensor *query = alloc(heads * dim), *output = alloc(heads * dim);
    ds4_gpu_tensor *key = alloc(capacity * dim), *value = alloc(capacity * dim);
    CHECK(ds4_gpu_tensor_write(input, 0, qkv, sizeof(qkv)));
    CHECK(ds4_gpu_tensor_write(norm, 0, scale, sizeof(scale)));
    CHECK(ds4_gpu_tensor_fill_f32(key, 0, (uint64_t)capacity * dim));
    CHECK(ds4_gpu_tensor_write(value, 0, values, (uint64_t)capacity * dim * sizeof(float)));
    CHECK(ds4_gpu_ergo_attention(output, input, norm, norm, query, key, value,
                                 heads, 1, dim, position, capacity, window, 1e-12f, 1e6f, false));
    CHECK(ds4_gpu_tensor_read(output, 0, result, sizeof(result)));
    for (unsigned j = 0; j < heads * dim; j++)
        CHECK(result[j] == (float)(first + position) * 0.5f + (float)(j % dim));
    free(values);
    printf("Ergo aligned GQA window=%u position=%u: PASS\n", window, position);
}

int main(int argc,char **argv) {
    if(argc==3 && !strcmp(argv[1],"--expert")) { real_expert(argv[2]);return 0; }
    CHECK(argc==1);
    check_bf16_rounding();
    check_bf16_kv();
    check_full_attention_window(512, 758);
    check_full_attention_window(0, 2047);

    float x[]={-2,-0.25f,0,3},got[4]; ds4_gpu_tensor *a=alloc(4),*b=alloc(4);
    CHECK(ds4_gpu_tensor_write(a,0,x,sizeof(x)));
    CHECK(ds4_gpu_ergo_relu2(b,a,4)); CHECK(ds4_gpu_tensor_read(b,0,got,sizeof(got)));
    CHECK(got[0]==0 && got[1]==0 && got[2]==0 && got[3]==9);
    puts("Ergo ReLU squared: PASS");
    while(npool) ds4_gpu_tensor_free(pool[--npool]); ds4_gpu_cleanup();
    for(int layer=0;layer<4;layer++) if(layer!=2) block_case(layer,0);
    block_case(1,1); block_case(3,1); attention_case();
    puts("Ergo FP32 block/reference and explicit streaming parity: PASS"); return 0;
}
