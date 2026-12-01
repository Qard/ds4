#include "ds4_ergo_cache.h"
#include <stdlib.h>
#include <dispatch/dispatch.h>

typedef struct {
    uint32_t layer, expert;
    uint64_t touched;
} ergo_slot;

struct ds4_ergo_cache {
    unsigned char *arena;
    size_t matrix_bytes, matrix_stride, slot_count;
    uint64_t clock;
    ds4_ergo_cache_stats stats;
    ergo_slot slots[];
};

ds4_ergo_cache *ds4_ergo_cache_create(void *arena, size_t arena_bytes,
                                      size_t matrix_bytes) {
    if (!arena || !matrix_bytes || matrix_bytes > SIZE_MAX / 2 - 31) return NULL;
    size_t stride = (matrix_bytes + 31) & ~(size_t)31;
    size_t count = arena_bytes / (2 * stride);
    if (!count || count > (SIZE_MAX - sizeof(ds4_ergo_cache)) / sizeof(ergo_slot))
        return NULL;
    ds4_ergo_cache *cache = calloc(1, sizeof(*cache) + count * sizeof(ergo_slot));
    if (cache) {
        cache->arena = arena;
        cache->matrix_bytes = matrix_bytes;
        cache->matrix_stride = stride;
        cache->slot_count = count;
    }
    return cache;
}

void ds4_ergo_cache_free(ds4_ergo_cache *cache) {
    free(cache);
}

typedef struct {
    const ds4_ergo_tensor *codes, *scales;
    unsigned char *dst;
    size_t bytes;
    uint32_t expert;
    bool ok;
} ergo_read;

static void ergo_fill(void *context, size_t index) {
    ergo_read *read = (ergo_read *)context + index;
    read->ok = ds4_ergo_read_mxfp4(read->codes, read->scales, read->expert,
                                   read->dst, read->bytes);
}

size_t ds4_ergo_cache_capacity(const ds4_ergo_cache *cache) {
    return cache ? cache->slot_count : 0;
}

bool ds4_ergo_cache_get_batch(ds4_ergo_cache *cache, uint32_t layer,
    const uint32_t *experts, size_t count, const ds4_ergo_tensor *up,
    const ds4_ergo_tensor *up_scales, const ds4_ergo_tensor *down,
    const ds4_ergo_tensor *down_scales, uint64_t *up_offsets, uint64_t *down_offsets) {
    if (!cache || !experts || !count || count > cache->slot_count ||
        count > DS4_ERGO_CACHE_BATCH_MAX || !up_offsets || !down_offsets) return false;
    for (size_t i = 0; i < count; i++)
        for (size_t j = 0; j < i; j++)
            if (experts[i] == experts[j]) return false;

    const uint64_t prior = cache->clock;
    size_t slots[DS4_ERGO_CACHE_BATCH_MAX], misses[DS4_ERGO_CACHE_BATCH_MAX], nmiss = 0;
    for (size_t i = 0; i < count; i++) {
        slots[i] = cache->slot_count;
        for (size_t j = 0; j < cache->slot_count; j++) {
            ergo_slot *slot = &cache->slots[j];
            if (slot->touched && slot->layer == layer && slot->expert == experts[i]) {
                slots[i] = j;
                slot->touched = ++cache->clock;
                cache->stats.hits++;
                break;
            }
        }
    }
    ergo_read reads[2 * DS4_ERGO_CACHE_BATCH_MAX];
    for (size_t i = 0; i < count; i++) {
        if (slots[i] == cache->slot_count) {
            size_t oldest = cache->slot_count;
            for (size_t j = 0; j < cache->slot_count; j++) {
                const uint64_t age = cache->slots[j].touched;
                if (age <= prior && (oldest == cache->slot_count ||
                                     age < cache->slots[oldest].touched)) oldest = j;
            }
            slots[i] = oldest;
            cache->slots[oldest] = (ergo_slot){layer, experts[i], ++cache->clock};
            cache->stats.misses++;
            const size_t first = oldest * 2 * cache->matrix_stride;
            reads[2 * nmiss] = (ergo_read){up, up_scales, cache->arena + first,
                                           cache->matrix_bytes, experts[i], false};
            reads[2 * nmiss + 1] = (ergo_read){down, down_scales,
                cache->arena + first + cache->matrix_stride, cache->matrix_bytes, experts[i], false};
            misses[nmiss++] = oldest;
        }
        up_offsets[i] = slots[i] * 2 * cache->matrix_stride;
        down_offsets[i] = up_offsets[i] + cache->matrix_stride;
    }
    if (nmiss) dispatch_apply_f(2 * nmiss, DISPATCH_APPLY_AUTO, reads, ergo_fill);
    bool ok = true;
    for (size_t i = 0; i < nmiss; i++) {
        if (reads[2 * i].ok && reads[2 * i + 1].ok) cache->stats.fills++;
        else {
            cache->slots[misses[i]].touched = 0;
            ok = false;
        }
    }
    return ok;
}

bool ds4_ergo_cache_get(ds4_ergo_cache *cache, uint32_t layer, uint32_t expert,
                       const ds4_ergo_tensor *up, const ds4_ergo_tensor *up_scales,
                       const ds4_ergo_tensor *down, const ds4_ergo_tensor *down_scales,
                       uint64_t *up_offset, uint64_t *down_offset) {
    return ds4_ergo_cache_get_batch(cache, layer, &expert, 1, up, up_scales,
        down, down_scales, up_offset, down_offset);
}

ds4_ergo_cache_stats ds4_ergo_cache_get_stats(const ds4_ergo_cache *cache) {
    return cache ? cache->stats : (ds4_ergo_cache_stats){0};
}
