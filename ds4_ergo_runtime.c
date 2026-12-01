#define _DARWIN_C_SOURCE
#include "ds4_ergo_runtime.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>

bool ds4_ergo_plan_memory(uint64_t physical, uint64_t metal_limit,
                          uint64_t resident, uint32_t context,
                          uint64_t expert_limit, ds4_ergo_memory_plan *out) {
    const uint64_t reserve = UINT64_C(16) << 30;
    const uint64_t scratch = UINT64_C(256) << 20;
    const uint64_t slot_bytes = (uint64_t)DS4_ERGO_HIDDEN *
                                DS4_ERGO_INTERMEDIATE / 32 * 17 * 2;
    if (!out || !context || context > 1048576 || physical <= reserve || !metal_limit)
        return false;
    uint64_t limit = physical - reserve;
    if (metal_limit < limit) limit = metal_limit;
    const uint32_t local = context < DS4_ERGO_WINDOW ? context : DS4_ERGO_WINDOW;
    const uint64_t rows = (uint64_t)(DS4_ERGO_LAYERS / 4) * context +
                          (DS4_ERGO_LAYERS * 3 / 4) * local;
    const uint64_t kv = rows * 2 * DS4_ERGO_KV_HEADS * DS4_ERGO_HEAD_DIM * sizeof(float);
    if (kv + scratch > limit || resident > limit - kv - scratch) return false;
    uint64_t available = limit - kv - scratch - resident;
    if (expert_limit && expert_limit < available) available = expert_limit;
    uint64_t slots = available / slot_bytes;
    const uint64_t max_slots = (DS4_ERGO_LAYERS - 1) * DS4_ERGO_EXPERTS;
    if (!slots) return false;
    if (slots > max_slots) slots = max_slots;
    *out = (ds4_ergo_memory_plan){limit, resident, kv, scratch,
                                  slots * slot_bytes, (uint32_t)slots};
    return true;
}

/* Every resident tensor starts on a 32-byte boundary. The released layout
 * already has 32-byte tensor extents, so the binding's byte total is exact. */
static bool load_tensor(ds4_ergo_resident *resident, uint64_t *cursor,
                        const ds4_ergo_tensor *tensor, uint64_t *offset,
                        uint64_t *largest, bool transpose_router) {
    if (*cursor % 32 || tensor->bytes % 32 ||
        *cursor > resident->bytes || tensor->bytes > resident->bytes - *cursor)
        return false;
    void *destination = (unsigned char *)resident->arena + *cursor;
    if (transpose_router) {
        uint16_t *source = malloc(tensor->bytes);
        if (!source) return false;
        bool ok = ds4_ergo_tensor_read(tensor, 0, source, tensor->bytes);
        if (ok) {
            uint16_t *target = destination;
            for (uint64_t row = 0; row < tensor->shape[0]; row++)
                for (uint64_t col = 0; col < tensor->shape[1]; col++)
                    target[col * tensor->shape[0] + row] =
                        source[row * tensor->shape[1] + col];
        }
        free(source);
        if (!ok) return false;
    } else if (!ds4_ergo_tensor_read(tensor, 0, destination, tensor->bytes)) {
        return false;
    }
    if (tensor->bytes > *largest) *largest = tensor->bytes;
    *offset = *cursor;
    *cursor += tensor->bytes;
    return true;
}

void ds4_ergo_resident_free(ds4_ergo_resident *resident) {
    if (resident && resident->arena) {
        munmap(resident->arena, resident->bytes);
        memset(resident, 0, sizeof(*resident));
    }
}

bool ds4_ergo_resident_load(const ds4_ergo_weights *weights,
                            ds4_ergo_resident *out, char *err, size_t errlen) {
    if (!weights || !out || !weights->resident_bytes ||
        weights->resident_bytes > SIZE_MAX) return false;
    ds4_ergo_resident resident = {.bytes = weights->resident_bytes};
    resident.arena = mmap(NULL, resident.bytes, PROT_READ | PROT_WRITE,
                          MAP_PRIVATE | MAP_ANON, -1, 0);
    if (resident.arena == MAP_FAILED) {
        snprintf(err, errlen, "Ergo: cannot allocate resident weight arena");
        return false;
    }
    uint64_t cursor = 0, largest = 0;
    const char *field = "";
    unsigned layer = 0;
#define LOAD(src, dst, transpose) do { \
    field = #src; \
    if (!load_tensor(&resident, &cursor, &(src), &(dst), &largest, transpose)) goto fail; \
} while (0)
    LOAD(weights->embedding, resident.embedding, false);
    LOAD(weights->output, resident.output, false);
    LOAD(weights->output_norm, resident.output_norm, false);
    for (; layer < DS4_ERGO_LAYERS; layer++) {
        const ds4_ergo_layer *source = &weights->layers[layer];
        ds4_ergo_resident_layer *target = &resident.layers[layer];
#define COPY(member) LOAD(source->member, target->member, false)
        COPY(qkv);
        COPY(attention_output);
        COPY(query_norm);
        COPY(key_norm);
        COPY(attention_norm);
        COPY(post_attention_norm);
        COPY(attention_gate);
        COPY(ffn_norm);
        COPY(post_ffn_norm);
        COPY(ffn_gate);
        COPY(up);
        COPY(down);
        if (layer) {
            COPY(shared_norm);
            COPY(expert_norm);
            COPY(router_bias);
            LOAD(source->router, target->router, true);
        }
#undef COPY
    }
#undef LOAD
    field = "Metal model views";
    if (cursor != resident.bytes ||
        !ds4_gpu_set_model_map_range(resident.arena, resident.bytes, 0,
                                     resident.bytes, largest)) goto fail;
    *out = resident;
    return true;
fail:
    snprintf(err, errlen, "Ergo: resident load failed at layer %u (%s)", layer, field);
    ds4_ergo_resident_free(&resident);
    return false;
}
