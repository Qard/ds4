#define _DARWIN_C_SOURCE
#include "ds4_ergo_checkpoint.h"
#include "ds4_ergo_cache.h"
#include "ds4_ergo_weights.h"
#include "ds4_ergo_runtime.h"
#include <assert.h>
#include <dirent.h>
#include <stdlib.h>
#include <unistd.h>
#include <stdio.h>
#include <string.h>

static void test_q2_sidecar(void) {
    char directory[] = "/tmp/ds4-ergo-q2-test.XXXXXX";
    assert(mkdtemp(directory));
    FILE *source = tmpfile();
    assert(source);
    unsigned char raw[136];
    memset(raw, 0x21, 128);
    memset(raw + 128, 127, 8);
    assert(fwrite(raw, 1, sizeof(raw), source) == sizeof(raw) && !fflush(source));
    ds4_ergo_tensor codes = {.fd = fileno(source), .dtype = DS4_ERGO_U8,
        .rank = 3, .shape = {1, 1, 128}, .bytes = 128};
    ds4_ergo_tensor scales = {.fd = fileno(source), .dtype = DS4_ERGO_U8,
        .rank = 3, .shape = {1, 1, 8}, .offset = 128, .bytes = 8};
    unsigned char arena[256], expected[84];
    for (int pass = 0; pass < 2; pass++) {
        ds4_ergo_cache *cache = ds4_ergo_cache_create_sized(arena, sizeof(arena), 136, 84);
        assert(cache && ds4_ergo_cache_set_q2_dir(cache, directory));
        uint64_t up, down;
        assert(ds4_ergo_cache_get(cache, 1, 0, &codes, &scales, &codes, &scales, &up, &down));
        assert(up == 0 && down == 160);
        const ds4_ergo_cache_stats stats = ds4_ergo_cache_get_stats(cache);
        assert(stats.conversions == !pass && stats.sidecar_hits == (unsigned)pass);
        if (pass) assert(!memcmp(expected, arena + down, sizeof(expected)));
        else memcpy(expected, arena + down, sizeof(expected));
        ds4_ergo_cache_free(cache);
    }
    DIR *dir = opendir(directory);
    assert(dir);
    struct dirent *entry;
    while ((entry = readdir(dir))) {
        if (entry->d_name[0] == '.') continue;
        assert(!unlinkat(dirfd(dir), entry->d_name, 0));
    }
    assert(!closedir(dir) && !rmdir(directory));
    fclose(source);
}

int main(int argc, char **argv) {
    test_q2_sidecar();
    const uint64_t gib = UINT64_C(1) << 30;
    ds4_ergo_memory_plan plan;
    assert(ds4_ergo_plan_memory(128*gib, 120*gib, 48*gib, 32768, 8*gib, &plan));
    assert(plan.limit == 112*gib && plan.expert_arena <= 8*gib);
    assert(plan.kv == ((uint64_t)16 * 32768 + 48 * 512) * 4096);
    assert(plan.weights + plan.kv + plan.scratch + plan.expert_arena <= plan.limit);
    assert(!ds4_ergo_plan_memory(128*gib, 50*gib, 48*gib, 32768, 0, &plan));
    assert(!ds4_ergo_plan_memory(128*gib, 120*gib, 48*gib, 0, 0, &plan));
    assert(argc == 2);
    char error[256];
    ds4_ergo_checkpoint *model = ds4_ergo_checkpoint_open(argv[1], error, sizeof(error));
    if (!model) {
        fprintf(stderr, "%s\n", error);
        return 1;
    }
    ds4_ergo_weights weights;
    assert(!ds4_ergo_weights_bind(model, &weights, error, sizeof(error)));
    assert(strstr(error, "tok_embeddings.weight"));
    ds4_ergo_tensor t;
    assert(ds4_ergo_checkpoint_tensor(model, "norm.weight", &t));
    assert(t.dtype == DS4_ERGO_F32 && t.rank == 1 && t.shape[0] == 2);
    unsigned char bytes[8];
    assert(ds4_ergo_tensor_read(&t, 0, bytes, sizeof(bytes)));
    assert(memcmp(bytes, "12345678", sizeof(bytes)) == 0);
    assert(!ds4_ergo_tensor_read(&t, 1, bytes, sizeof(bytes)));
    assert(!ds4_ergo_checkpoint_tensor(model, "missing", &t));
    ds4_ergo_tensor codes, scales;
    assert(ds4_ergo_checkpoint_tensor(model, "up", &codes));
    assert(ds4_ergo_checkpoint_tensor(model, "up_scale", &scales));
    unsigned char packed[17];
    assert(ds4_ergo_read_mxfp4(&codes, &scales, 1, packed, sizeof(packed)));
    assert(packed[0] == 129);
    for (unsigned i = 0; i < 16; i++) assert(packed[i + 1] == (i % 2 ? 0x44 : 0x33));
    assert(!ds4_ergo_read_mxfp4(&codes, &scales, 2, packed, sizeof(packed)));
    unsigned char arena[64];
    ds4_ergo_cache *cache = ds4_ergo_cache_create(arena, sizeof(arena), 17);
    assert(cache);
    uint64_t up, down;
    assert(ds4_ergo_cache_get(cache, 1, 1, &codes, &scales, &codes, &scales, &up, &down));
    assert(up == 0 && down == 32);
    assert(!memcmp(arena + up, packed, sizeof(packed)));
    assert(!memcmp(arena + down, packed, sizeof(packed)));
    ds4_ergo_tensor broken = codes;
    broken.fd = -1;
    assert(ds4_ergo_cache_get(cache, 1, 1, &broken, &scales, &broken, &scales, &up, &down));
    assert(!ds4_ergo_cache_get(cache, 1, 0, &codes, &scales, &broken, &scales, &up, &down));
    assert(!ds4_ergo_cache_get(cache, 1, 1, &broken, &scales, &broken, &scales, &up, &down));
    assert(ds4_ergo_cache_get(cache, 1, 0, &codes, &scales, &codes, &scales, &up, &down));
    assert(arena[up] == 127 && arena[down] == 127);
    ds4_ergo_cache_stats stats = ds4_ergo_cache_get_stats(cache);
    assert(stats.hits == 1 && stats.misses == 4 && stats.fills == 2);
    ds4_ergo_cache_free(cache);
    unsigned char mixed_arena[192];
    cache = ds4_ergo_cache_create_sized(mixed_arena, sizeof(mixed_arena), 17, 33);
    assert(cache && ds4_ergo_cache_capacity(cache) == 2);
    ds4_ergo_cache_free(cache);
    unsigned char batch_arena[128];
    cache = ds4_ergo_cache_create(batch_arena, sizeof(batch_arena), 17);
    assert(cache);
    assert(ds4_ergo_cache_get(cache, 1, 1, &codes, &scales, &codes, &scales, &up, &down));
    assert(ds4_ergo_cache_get(cache, 2, 1, &codes, &scales, &codes, &scales, &up, &down));
    const uint32_t experts[] = {0, 1};
    uint64_t ups[2], downs[2];
    assert(ds4_ergo_cache_get_batch(cache, 1, experts, 2, &codes, &scales,
                                   &codes, &scales, ups, downs));
    assert(ups[0] != ups[1] && batch_arena[ups[0]] == 127 && batch_arena[downs[1]] == 129);
    stats = ds4_ergo_cache_get_stats(cache);
    assert(stats.hits == 1 && stats.misses == 3 && stats.fills == 3);
    ds4_ergo_cache_free(cache);
    ds4_ergo_checkpoint_close(model);
    puts("Ergo snapshot tensor lookup and bounded reads: PASS");
    return 0;
}
