#define _DARWIN_C_SOURCE
#include "ds4_ergo_cache.h"
#include "gguf-tools/quants.h"
#include <fcntl.h>
#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>
#include <stdlib.h>
#include <dispatch/dispatch.h>

typedef struct {
    uint32_t layer, expert;
    uint64_t touched;
} ergo_slot;

struct ds4_ergo_cache {
    unsigned char *arena;
    size_t up_bytes, down_bytes, up_stride, slot_stride, slot_count;
    char *q2_dir;
    uint64_t clock;
    ds4_ergo_cache_stats stats;
    ergo_slot slots[];
};

ds4_ergo_cache *ds4_ergo_cache_create_sized(void *arena, size_t arena_bytes,
                                            size_t up_bytes, size_t down_bytes) {
    if (!arena || !up_bytes || !down_bytes ||
        up_bytes > SIZE_MAX / 2 - 31 || down_bytes > SIZE_MAX / 2 - 31) return NULL;
    const size_t up_stride = (up_bytes + 31) & ~(size_t)31;
    const size_t slot_stride = up_stride + ((down_bytes + 31) & ~(size_t)31);
    const size_t count = arena_bytes / slot_stride;
    if (!count || count > (SIZE_MAX - sizeof(ds4_ergo_cache)) / sizeof(ergo_slot))
        return NULL;
    ds4_ergo_cache *cache = calloc(1, sizeof(*cache) + count * sizeof(ergo_slot));
    if (cache) {
        cache->arena = arena;
        cache->up_bytes = up_bytes;
        cache->down_bytes = down_bytes;
        cache->up_stride = up_stride;
        cache->slot_stride = slot_stride;
        cache->slot_count = count;
    }
    return cache;
}

ds4_ergo_cache *ds4_ergo_cache_create(void *arena, size_t arena_bytes,
                                      size_t matrix_bytes) {
    return ds4_ergo_cache_create_sized(arena, arena_bytes, matrix_bytes, matrix_bytes);
}

bool ds4_ergo_cache_set_q2_dir(ds4_ergo_cache *cache, const char *path) {
    struct stat st;
    if (!cache || cache->clock || cache->q2_dir || !path ||
        stat(path, &st) || !S_ISDIR(st.st_mode)) return false;
    cache->q2_dir = strdup(path);
    return cache->q2_dir != NULL;
}

void ds4_ergo_cache_free(ds4_ergo_cache *cache) {
    if (!cache) return;
    free(cache->q2_dir);
    free(cache);
}

typedef struct {
    const ds4_ergo_tensor *codes, *scales;
    unsigned char *dst;
    size_t bytes;
    uint32_t expert;
    bool ok, sidecar_hit, converted;
    const char *q2_dir;
} ergo_read;

static bool ergo_convert_q2(const ergo_read *read) {
    const size_t columns = read->codes->shape[2] * 2;
    const size_t rows = read->codes->shape[1];
    if (!columns || columns % 256 || rows * columns / 256 * 84 != read->bytes)
        return false;
    const size_t raw_bytes = rows * columns / 32 * 17;
    unsigned char *raw = malloc(raw_bytes);
    if (!raw) return false;
    if (!ds4_ergo_read_mxfp4(read->codes, read->scales, read->expert, raw, raw_bytes)) {
        free(raw);
        return false;
    }
    static const float values[] = {0, .5f, 1, 1.5f, 2, 3, 4, 6,
                                  0, -.5f, -1, -1.5f, -2, -3, -4, -6};
    float block[256];
    for (size_t b = 0; b < raw_bytes / (8 * 17); b++) {
        for (size_t i = 0; i < 8; i++) {
            const unsigned char *src = raw + (b * 8 + i) * 17;
            const float scale = ldexpf(1.0f, (int)src[0] - 127);
            for (size_t j = 0; j < 16; j++) {
                block[i * 32 + j] = values[src[1 + j] & 15] * scale;
                block[i * 32 + 16 + j] = values[src[1 + j] >> 4] * scale;
            }
        }
        ds4q_quantize_chunk(DS4Q_TYPE_Q2_K, block, read->dst + b * 84, 0, 1, 256, NULL);
    }
    free(raw);
    return true;
}

static bool ergo_read_q2(ergo_read *read) {
    struct stat st;
    if (fstat(read->codes->fd, &st)) return false;
    char path[PATH_MAX], temp[PATH_MAX];
    int n = snprintf(path, sizeof(path), "%s/q2-v1-%llu-%llu-%lld-%ld-%llu-%u",
        read->q2_dir, (unsigned long long)st.st_dev, (unsigned long long)st.st_ino,
        (long long)st.st_mtimespec.tv_sec, st.st_mtimespec.tv_nsec,
        (unsigned long long)read->codes->offset, read->expert);
    if (n < 0 || (size_t)n + sizeof(".XXXXXX") > sizeof(path)) return false;
    int fd = open(path, O_RDONLY | O_CLOEXEC | O_NOFOLLOW);
    if (fd >= 0) {
        struct stat stored;
        ds4_ergo_tensor blob = {.fd = fd, .bytes = read->bytes};
        (void)fcntl(fd, F_NOCACHE, 1);
        read->sidecar_hit = !fstat(fd, &stored) && S_ISREG(stored.st_mode) &&
            stored.st_size == (off_t)read->bytes &&
            ds4_ergo_tensor_read(&blob, 0, read->dst, read->bytes);
        close(fd);
        if (read->sidecar_hit) return true;
    }
    if (!ergo_convert_q2(read)) return false;
    read->converted = true;
    snprintf(temp, sizeof(temp), "%s.XXXXXX", path);
    fd = mkstemp(temp);
    if (fd >= 0) {
        (void)fcntl(fd, F_NOCACHE, 1);
        size_t done = 0;
        while (done < read->bytes) {
            ssize_t written = write(fd, read->dst + done, read->bytes - done);
            if (written <= 0) break;
            done += (size_t)written;
        }
        const int closed = close(fd);
        if (done != read->bytes || closed || rename(temp, path)) unlink(temp);
    }
    return true;
}

static void ergo_fill(void *context, size_t index) {
    ergo_read *read = (ergo_read *)context + index;
    read->ok = read->q2_dir ? ergo_read_q2(read) : ds4_ergo_read_mxfp4(read->codes, read->scales, read->expert,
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
            const size_t first = oldest * cache->slot_stride;
            reads[2 * nmiss] = (ergo_read){up, up_scales, cache->arena + first,
                                           cache->up_bytes, experts[i], false, false, false, NULL};
            reads[2 * nmiss + 1] = (ergo_read){down, down_scales,
                cache->arena + first + cache->up_stride, cache->down_bytes, experts[i], false, false, false, cache->q2_dir};
            misses[nmiss++] = oldest;
        }
        up_offsets[i] = slots[i] * cache->slot_stride;
        down_offsets[i] = up_offsets[i] + cache->up_stride;
    }
    if (nmiss) dispatch_apply_f(2 * nmiss, DISPATCH_APPLY_AUTO, reads, ergo_fill);
    bool ok = true;
    for (size_t i = 0; i < nmiss; i++) {
        cache->stats.sidecar_hits += reads[2 * i + 1].sidecar_hit;
        cache->stats.conversions += reads[2 * i + 1].converted;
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
