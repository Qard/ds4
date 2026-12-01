#include "ds4_ergo_cache.h"
#include <stdlib.h>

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

bool ds4_ergo_cache_get(ds4_ergo_cache *cache, uint32_t layer, uint32_t expert,
                       const ds4_ergo_tensor *up, const ds4_ergo_tensor *up_scales,
                       const ds4_ergo_tensor *down, const ds4_ergo_tensor *down_scales,
                       uint64_t *up_offset, uint64_t *down_offset) {
    if (!cache || !up_offset || !down_offset) return false;
    size_t slot = 0;
    bool hit = false;
    for (size_t i = 0; i < cache->slot_count; i++) {
        const ergo_slot *entry = &cache->slots[i];
        if (entry->touched && entry->layer == layer && entry->expert == expert) {
            slot = i;
            hit = true;
            break;
        }
        if (entry->touched < cache->slots[slot].touched) slot = i;
    }
    size_t first = slot * 2 * cache->matrix_stride;
    size_t second = first + cache->matrix_stride;
    if (!hit) {
        cache->stats.misses++;
        cache->slots[slot].touched = 0;
        if (!ds4_ergo_read_mxfp4(up, up_scales, expert, cache->arena + first,
                                 cache->matrix_bytes) ||
            !ds4_ergo_read_mxfp4(down, down_scales, expert, cache->arena + second,
                                 cache->matrix_bytes)) return false;
        cache->slots[slot].layer = layer;
        cache->slots[slot].expert = expert;
        cache->stats.fills++;
    } else cache->stats.hits++;
    cache->slots[slot].touched = ++cache->clock;
    *up_offset = first;
    *down_offset = second;
    return true;
}


ds4_ergo_cache_stats ds4_ergo_cache_get_stats(const ds4_ergo_cache *cache) {
    return cache ? cache->stats : (ds4_ergo_cache_stats){0};
}
