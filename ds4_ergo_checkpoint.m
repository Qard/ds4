#import <Foundation/Foundation.h>
#include "ds4_ergo_checkpoint.h"
#include "ds4_ergo_weights.h"
#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <sys/stat.h>
#include <unistd.h>
#if defined(__aarch64__)
#include <arm_neon.h>
#endif

struct ds4_ergo_checkpoint {
    CFMutableDictionaryRef tensors;
    CFMutableArrayRef files;
    CFDictionaryRef config;
};

bool ds4_ergo_tensor_read(const ds4_ergo_tensor *tensor, uint64_t offset,
                          void *dst, size_t bytes) {
    if (!tensor || offset > tensor->bytes || bytes > tensor->bytes - offset ||
        tensor->offset > INT64_MAX || offset > INT64_MAX - tensor->offset ||
        bytes > INT64_MAX - tensor->offset - offset) return false;
    size_t done = 0;
    while (done < bytes) {
        // Darwin limits individual reads. The FP32 embedding alone is 8 GiB.
        size_t request = MIN(bytes - done, (size_t)64 * 1024 * 1024);
        ssize_t n = pread(tensor->fd, (char *)dst + done, request,
                          (off_t)(tensor->offset + offset + done));
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) return false;
        done += (size_t)n;
    }
    return true;
}

static NSDictionary *object_json(NSData *data) {
    if (!data) return nil;
    id object = [NSJSONSerialization JSONObjectWithData:data options:0 error:NULL];
    return [object isKindOfClass:NSDictionary.class] ? object : nil;
}

static bool number_u64(id value, uint64_t *out) {
    if (![value isKindOfClass:NSNumber.class] ||
        CFGetTypeID((__bridge CFTypeRef)value) == CFBooleanGetTypeID()) return false;
    const char *str = [value stringValue].UTF8String;
    if (!str || !*str || strspn(str, "0123456789") != strlen(str)) return false;
    errno = 0;
    *out = strtoull(str, NULL, 10);
    return errno != ERANGE;
}

static NSDictionary *shard_header(int fd, uint64_t *base, uint64_t *file_bytes) {
    struct stat st;
    if (fstat(fd, &st) || !S_ISREG(st.st_mode) || st.st_size < 8) return nil;
    *file_bytes = (uint64_t)st.st_size;
    ds4_ergo_tensor source = {.fd = fd, .offset = 0, .bytes = *file_bytes};
    uint8_t prefix[8];
    if (!ds4_ergo_tensor_read(&source, 0, prefix, sizeof(prefix))) return nil;
    uint64_t length = 0;
    for (unsigned i = 0; i < 8; i++) length |= (uint64_t)prefix[i] << (8 * i);
    if (length > 16 * 1024 * 1024 || length > *file_bytes - 8) return nil;
    NSMutableData *data = [NSMutableData dataWithLength:(NSUInteger)length];
    if (!ds4_ergo_tensor_read(&source, 8, data.mutableBytes, data.length)) return nil;
    *base = length + 8;
    return object_json(data);
}

static bool parse_tensor(id entry, uint64_t base, uint64_t file_bytes,
                         ds4_ergo_tensor *out) {
    if (![entry isKindOfClass:NSDictionary.class]) return false;
    NSString *dtype = entry[@"dtype"];
    if (![dtype isKindOfClass:NSString.class]) return false;
    uint64_t width;
    if ([dtype isEqualToString:@"U8"]) {
        out->dtype = DS4_ERGO_U8;
        width = 1;
    } else if ([dtype isEqualToString:@"BF16"]) {
        out->dtype = DS4_ERGO_BF16;
        width = 2;
    } else if ([dtype isEqualToString:@"F32"]) {
        out->dtype = DS4_ERGO_F32;
        width = 4;
    } else return false;
    NSArray *shape = entry[@"shape"];
    NSArray *offsets = entry[@"data_offsets"];
    if (![shape isKindOfClass:NSArray.class] || !shape.count || shape.count > 4 ||
        ![offsets isKindOfClass:NSArray.class] || offsets.count != 2) return false;
    out->rank = (uint32_t)shape.count;
    uint64_t size = width;
    for (uint32_t i = 0; i < out->rank; i++) {
        uint64_t dim;
        if (!number_u64(shape[i], &dim) || !dim || size > UINT64_MAX / dim) return false;
        out->shape[i] = dim;
        size *= dim;
    }
    uint64_t start, end;
    if (!number_u64(offsets[0], &start) || !number_u64(offsets[1], &end) ||
        end < start || end > file_bytes - base || end - start != size) return false;
    out->offset = base + start;
    out->bytes = size;
    return true;
}

void ds4_ergo_checkpoint_close(ds4_ergo_checkpoint *checkpoint) {
    if (!checkpoint) return;
    NSArray *files = CFBridgingRelease(checkpoint->files);
    for (NSNumber *fd in files) close(fd.intValue);
    CFRelease(checkpoint->tensors);
    if (checkpoint->config) CFRelease(checkpoint->config);
    free(checkpoint);
}

static bool load_index(ds4_ergo_checkpoint *model, NSString *root, NSString *__strong *problem) {
    NSDictionary *config = object_json([NSData dataWithContentsOfFile:
        [root stringByAppendingPathComponent:@"config.json"]]);
    if (![@"ergo" isEqual:config[@"model_type"]]) {
        *problem = @"expected an Ergo config.json";
        return false;
    }
    model->config = CFBridgingRetain(config);
    NSDictionary *index = object_json([NSData dataWithContentsOfFile:
        [root stringByAppendingPathComponent:@"model.safetensors.index.json"]]);
    NSDictionary *weights = index[@"weight_map"];
    if (![weights isKindOfClass:NSDictionary.class] || !weights.count) {
        *problem = @"missing or invalid model.safetensors.index.json";
        return false;
    }
    NSMutableDictionary<NSString *, NSMutableArray<NSString *> *> *groups =
        [NSMutableDictionary dictionary];
    for (NSString *name in weights) {
        NSString *shard = weights[name];
        if (![shard isKindOfClass:NSString.class] ||
            ![shard isEqualToString:shard.lastPathComponent] ||
            ![shard hasSuffix:@".safetensors"]) {
            *problem = @"invalid shard name in checkpoint index";
            return false;
        }
        if (!groups[shard]) groups[shard] = [NSMutableArray array];
        [groups[shard] addObject:name];
    }
    for (NSString *shard in groups) {
        @autoreleasepool {
            NSString *path = [root stringByAppendingPathComponent:shard];
            int fd = open(path.fileSystemRepresentation, O_RDONLY | O_CLOEXEC);
            if (fd < 0) {
                *problem = [NSString stringWithFormat:@"cannot open shard %@", shard];
                return false;
            }
            CFArrayAppendValue(model->files, (__bridge CFNumberRef)@(fd));
            // Resident Metal buffers and the expert arena already own the
            // useful pages. Avoid retaining a second copy in the file cache.
            (void)fcntl(fd, F_NOCACHE, 1);
            uint64_t base = 0, size = 0;
            NSDictionary *header = shard_header(fd, &base, &size);
            if (!header) {
                *problem = [NSString stringWithFormat:@"invalid shard header %@", shard];
                return false;
            }
            for (NSString *name in groups[shard]) {
                ds4_ergo_tensor tensor = {.fd = fd};
                if (!parse_tensor(header[name], base, size, &tensor)) {
                    *problem = [NSString stringWithFormat:@"invalid tensor %@ in %@", name, shard];
                    return false;
                }
                NSData *value = [NSData dataWithBytes:&tensor length:sizeof(tensor)];
                CFDictionarySetValue(model->tensors, (__bridge CFStringRef)name,
                                      (__bridge CFDataRef)value);
            }
        }
    }
    return true;
}

ds4_ergo_checkpoint *ds4_ergo_checkpoint_open(const char *directory,
                                             char *err, size_t errlen) {
    @autoreleasepool {
        NSString *root = directory ? [NSString stringWithUTF8String:directory] : nil;
        if (!root.length) {
            snprintf(err, errlen, "Ergo: invalid snapshot path");
            return NULL;
        }
        ds4_ergo_checkpoint *model = calloc(1, sizeof(*model));
        if (!model) {
            snprintf(err, errlen, "Ergo: cannot allocate checkpoint directory");
            return NULL;
        }
        model->files = CFArrayCreateMutable(NULL, 0, &kCFTypeArrayCallBacks);
        model->tensors = CFDictionaryCreateMutable(NULL, 0, &kCFTypeDictionaryKeyCallBacks,
                                                   &kCFTypeDictionaryValueCallBacks);
        NSString *problem = nil;
        if (load_index(model, root, &problem)) return model;
        snprintf(err, errlen, "Ergo: %s", problem.UTF8String);
        ds4_ergo_checkpoint_close(model);
        return NULL;
    }
}

bool ds4_ergo_checkpoint_validate_config(const ds4_ergo_checkpoint *checkpoint,
                                         char *err, size_t errlen) {
    if (!checkpoint || !checkpoint->config) return false;
    @autoreleasepool {
        NSDictionary *config = (__bridge NSDictionary *)checkpoint->config;
        NSDictionary *required = @{
            @"hidden_size": @(DS4_ERGO_HIDDEN),
            @"vocab_size": @(DS4_ERGO_VOCAB),
            @"num_hidden_layers": @(DS4_ERGO_LAYERS),
            @"num_attention_heads": @(DS4_ERGO_HEADS),
            @"num_key_value_heads": @(DS4_ERGO_KV_HEADS),
            @"head_dim": @(DS4_ERGO_HEAD_DIM),
            @"local_attention_window": @(DS4_ERGO_WINDOW),
            @"global_attention_every_n_layers": @4,
            @"global_attention_scale": NSNull.null,
            @"max_position_embeddings": @1048576,
            @"rope_theta": @1000000,
            @"rms_norm_eps": @1e-12,
            @"num_dense_blocks": @1,
            @"first_dense_intermediate_size": @(DS4_ERGO_DENSE),
            @"shared_intermediate_size": @(DS4_ERGO_SHARED),
            @"moe_intermediate_size": @(DS4_ERGO_INTERMEDIATE),
            @"moe_latent_size": @0,
            @"num_experts": @(DS4_ERGO_EXPERTS),
            @"num_experts_per_tok": @(DS4_ERGO_TOP_K),
            @"moe_expert_output_rms_norm": @YES,
            @"moe_routing_method": @"sigmoid_topk",
            @"moe_load_balance_strategy": @"deepseek",
            @"moe_routed_scaling_factor": @2.8284271247461903,
            @"tie_word_embeddings": @NO,
            @"source_tp_size": @1,
            @"torch_dtype": @"bfloat16",
            @"bos_token_id": @2,
            @"eos_token_id": @1
        };
        for (NSString *key in required) {
            if (![required[key] isEqual:config[key]]) {
                snprintf(err, errlen, "Ergo: incompatible config field %s", key.UTF8String);
                return false;
            }
        }
        id quantization = config[@"quantization_config"];
        if (![quantization isKindOfClass:NSDictionary.class] ||
            ![@"mxfp4" isEqual:quantization[@"quant_method"]]) {
            snprintf(err, errlen, "Ergo: expected MXFP4 checkpoint quantization");
            return false;
        }
        return true;
    }
}

bool ds4_ergo_checkpoint_tensor(const ds4_ergo_checkpoint *checkpoint,
                                const char *name, ds4_ergo_tensor *out) {
    if (!checkpoint || !name || !out) return false;
    @autoreleasepool {
        NSString *key = [NSString stringWithUTF8String:name];
        if (!key) return false;
        CFDataRef data = CFDictionaryGetValue(checkpoint->tensors, (__bridge CFStringRef)key);
        if (!data) return false;
        memcpy(out, CFDataGetBytePtr(data), sizeof(*out));
        return true;
    }
}

bool ds4_ergo_read_mxfp4(const ds4_ergo_tensor *codes,
                        const ds4_ergo_tensor *scales, uint32_t expert,
                        void *dst, size_t bytes) {
    if (!codes || !scales || !dst || codes->dtype != DS4_ERGO_U8 ||
        scales->dtype != DS4_ERGO_U8 || codes->rank != 3 || scales->rank != 3 ||
        codes->shape[0] != scales->shape[0] || codes->shape[1] != scales->shape[1] ||
        codes->shape[2] % 16 || codes->shape[2] / 16 != scales->shape[2] ||
        expert >= codes->shape[0]) return false;

    uint64_t blocks = scales->bytes / scales->shape[0];
    if (!blocks || blocks > SIZE_MAX / 17 || bytes != blocks * 17 ||
        codes->bytes % codes->shape[0] ||
        codes->bytes / codes->shape[0] != blocks * 16 ||
        scales->bytes % scales->shape[0]) return false;

    uint8_t *exponents = malloc((size_t)blocks);
    if (!exponents) return false;
    uint8_t *out = dst;
    uint64_t first = (uint64_t)expert * blocks;
    bool read_ok = ds4_ergo_tensor_read(codes, first * 16, out, (size_t)blocks * 16) &&
                   ds4_ergo_tensor_read(scales, first, exponents, (size_t)blocks);
    if (!read_ok) {
        free(exponents);
        return false;
    }

    // Expand from the end so the 16-byte source block never overwrites an
    // earlier unread block while inserting its exponent.
    for (size_t j = (size_t)blocks; j-- > 0;) {
        uint8_t *block = out + j * 17;
#if defined(__aarch64__)
        uint8x16_t raw = vld1q_u8(out + j * 16);
        uint8x8_t first_half = vget_low_u8(raw), second_half = vget_high_u8(raw);
        uint8x8_t even = vorr_u8(vand_u8(first_half, vdup_n_u8(15)),
                                 vshl_n_u8(second_half, 4));
        uint8x8_t odd = vorr_u8(vshr_n_u8(first_half, 4),
                                vand_u8(second_half, vdup_n_u8(240)));
        uint8x8x2_t paired = vzip_u8(even, odd);
        vst1q_u8(block + 1, vcombine_u8(paired.val[0], paired.val[1]));
#else
        uint8_t raw[16];
        memcpy(raw, out + j * 16, sizeof(raw));
        for (unsigned k = 0; k < 8; k++) {
            block[1 + 2*k] = (raw[k] & 15) | ((raw[k+8] & 15) << 4);
            block[2 + 2*k] = (raw[k] >> 4) | (raw[k+8] & 240);
        }
#endif
        block[0] = exponents[j];
    }
    free(exponents);
    return true;
}
