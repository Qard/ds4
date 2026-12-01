#include "ds4_ergo_checkpoint.h"
#include "ds4_ergo_cache.h"
#include "ds4_ergo_weights.h"
#include <assert.h>
#include <stdio.h>
#include <string.h>

int main(int argc, char **argv) {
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
    ds4_ergo_cache_free(cache);
    ds4_ergo_checkpoint_close(model);
    puts("Ergo snapshot tensor lookup and bounded reads: PASS");
    return 0;
}
