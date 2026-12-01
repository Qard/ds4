#ifndef DS4_ERGO_CACHE_H
#define DS4_ERGO_CACHE_H
#include "ds4_ergo_checkpoint.h"

typedef struct ds4_ergo_cache ds4_ergo_cache;

/* A fixed-size shared arena supplied by the caller. Finish any GPU work using
 * its slots before requesting another expert that may evict those slots. */
ds4_ergo_cache *ds4_ergo_cache_create(void *arena, size_t arena_bytes,
                                      size_t matrix_bytes);
ds4_ergo_cache *ds4_ergo_cache_create_sized(void *arena, size_t arena_bytes,
                                            size_t up_bytes, size_t down_bytes);
bool ds4_ergo_cache_set_q2_dir(ds4_ergo_cache *cache, const char *path);
void ds4_ergo_cache_free(ds4_ergo_cache *cache);

/* The cache borrows immutable tensor descriptors. A failed read leaves the
 * destination slot invalid. Offsets are relative to the supplied arena. */
bool ds4_ergo_cache_get(ds4_ergo_cache *cache, uint32_t layer, uint32_t expert,
                       const ds4_ergo_tensor *up, const ds4_ergo_tensor *up_scales,
                       const ds4_ergo_tensor *down, const ds4_ergo_tensor *down_scales,
                       uint64_t *up_offset, uint64_t *down_offset);
/* Hold all requested routes until the next cache access. IDs must be distinct. */
enum { DS4_ERGO_CACHE_BATCH_MAX = 8 };
bool ds4_ergo_cache_get_batch(ds4_ergo_cache *cache, uint32_t layer,
    const uint32_t *experts, size_t count, const ds4_ergo_tensor *up,
    const ds4_ergo_tensor *up_scales, const ds4_ergo_tensor *down,
    const ds4_ergo_tensor *down_scales, uint64_t *up_offsets, uint64_t *down_offsets);
size_t ds4_ergo_cache_capacity(const ds4_ergo_cache *cache);
typedef struct { uint64_t hits, misses, fills, sidecar_hits, conversions; } ds4_ergo_cache_stats;
ds4_ergo_cache_stats ds4_ergo_cache_get_stats(const ds4_ergo_cache *cache);
#endif
