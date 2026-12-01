#define _DARWIN_C_SOURCE
#include "ds4_ergo_runtime.h"
#include <stdio.h>
#include <inttypes.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>

static uint64_t ergo_expert_matrix_bytes(bool q2) {
    const uint64_t weights = (uint64_t)DS4_ERGO_HIDDEN * DS4_ERGO_INTERMEDIATE;
    return q2 ? weights / 256 * 84 : weights / 32 * 17;
}

uint64_t ds4_ergo_expert_slot_bytes(void) {
    return ergo_expert_matrix_bytes(false) +
           ergo_expert_matrix_bytes(getenv("DS4_ERGO_Q2_DOWN_DIR") != NULL);
}

bool ds4_ergo_plan_memory(uint64_t physical, uint64_t metal_limit,
                          uint64_t resident, uint32_t context,
                          uint64_t expert_limit, ds4_ergo_memory_plan *out) {
    const uint64_t reserve = UINT64_C(16) << 30;
    const uint64_t scratch = UINT64_C(256) << 20;
    const uint64_t slot_bytes = ds4_ergo_expert_slot_bytes();
    if (!out || !context || context > 1048576 || physical <= reserve || !metal_limit)
        return false;
    uint64_t limit = physical - reserve;
    if (metal_limit < limit) limit = metal_limit;
    const uint32_t local = context < DS4_ERGO_WINDOW ? context : DS4_ERGO_WINDOW;
    const uint64_t rows = (uint64_t)(DS4_ERGO_LAYERS / 4) * context +
                          (DS4_ERGO_LAYERS * 3 / 4) * local;
    const uint64_t kv = rows * 2 * DS4_ERGO_KV_HEADS * DS4_ERGO_HEAD_DIM * sizeof(uint16_t);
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
                        uint64_t *largest, bool transpose) {
    if (*cursor % 32 || tensor->bytes % 32 ||
        *cursor > resident->bytes || tensor->bytes > resident->bytes - *cursor)
        return false;
    void *destination = (unsigned char *)resident->arena + *cursor;
    if (transpose) {
        uint16_t *source = malloc(tensor->bytes);
        if (!source) return false;
        bool ok = ds4_ergo_tensor_read(tensor, 0, source, tensor->bytes);
        if (ok) {
            uint16_t *target = destination;
            const uint64_t rows = tensor->shape[0], cols = tensor->shape[1];
            const uint64_t tile = 32;
            for (uint64_t r = 0; r < rows; r += tile) {
                const uint64_t row_end = r + tile < rows ? r + tile : rows;
                for (uint64_t c = 0; c < cols; c += tile) {
                    const uint64_t col_end = c + tile < cols ? c + tile : cols;
                    for (uint64_t col = c; col < col_end; col++)
                        for (uint64_t row = r; row < row_end; row++)
                            target[col * rows + row] = source[row * cols + col];
                }
            }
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

bool ds4_ergo_resident_map(const ds4_ergo_resident *resident) {
    if (!resident || !resident->arena || resident->gpu_offset >= resident->bytes)
        return false;
    ds4_gpu_set_ssd_streaming(true);
    return ds4_gpu_set_model_map_range(resident->arena, resident->bytes,
        resident->gpu_offset, resident->bytes - resident->gpu_offset,
        resident->gpu_max_tensor_bytes);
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
    // Token lookup reads the embedding row on the CPU. Excluding the table
    // from the Metal views also keeps the overlap bound at the output size.
    resident.gpu_offset = cursor;
    largest = 0;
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
        /* Routed layers store the shared MLP matrices in input-major order. */
        LOAD(source->up, target->up, layer != 0);
        LOAD(source->down, target->down, layer != 0);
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
    resident.gpu_max_tensor_bytes = largest;
    if (cursor != resident.bytes || !ds4_ergo_resident_map(&resident)) goto fail;
    *out = resident;
    return true;
fail:
    snprintf(err, errlen, "Ergo: resident load failed at layer %u (%s)", layer, field);
    ds4_ergo_resident_free(&resident);
    return false;
}

struct ds4_ergo_decoder {
    const ds4_ergo_weights *weights;
    const ds4_ergo_resident *resident;
    ds4_ergo_cache *cache;
    bool q2_down;
    void *arena;
    uint64_t arena_bytes;
    ds4_gpu_tensor *k[DS4_ERGO_LAYERS], *v[DS4_ERGO_LAYERS];
    ds4_gpu_tensor *state, *norm, *branch, *mixed, *qkv, *q, *attention;
    ds4_gpu_tensor *mid, *expert_raw, *router, *ids, *probabilities;
    ds4_gpu_tensor *route_weights, *routes, *route[DS4_ERGO_TOP_K + 1];
    ds4_gpu_tensor *logits;
    uint32_t context, position;
    bool failed;
};

static uint32_t ergo_capacity(uint32_t layer, uint32_t context) {
    return (layer + 1) % 4 == 0 || context < DS4_ERGO_WINDOW ?
           context : DS4_ERGO_WINDOW;
}

void ds4_ergo_decoder_free(ds4_ergo_decoder *d) {
    if (!d) return;
    ds4_gpu_synchronize();
    if (d->cache && getenv("DS4_ERGO_MEMORY_REPORT")) {
        ds4_ergo_cache_stats stats = ds4_ergo_cache_get_stats(d->cache);
        fprintf(stderr, "ds4: Ergo expert cache hits=%" PRIu64 " misses=%" PRIu64
                        " fills=%" PRIu64 "\n", stats.hits, stats.misses, stats.fills);
        if (d->q2_down)
            fprintf(stderr, "ds4: Ergo Q2_K sidecar hits=%" PRIu64 " conversions=%" PRIu64 "\n",
                    stats.sidecar_hits, stats.conversions);
        ds4_gpu_print_memory_report("Ergo decoder at teardown");
    }
    for (unsigned i = 0; i < DS4_ERGO_LAYERS; i++) {
        ds4_gpu_tensor_free(d->k[i]);
        ds4_gpu_tensor_free(d->v[i]);
    }
    for (unsigned i = 0; i <= DS4_ERGO_TOP_K; i++) ds4_gpu_tensor_free(d->route[i]);
    ds4_gpu_tensor *scratch[] = {
        d->state, d->norm, d->branch, d->mixed, d->qkv, d->q, d->attention,
        d->mid, d->expert_raw, d->router, d->ids, d->probabilities,
        d->route_weights, d->routes, d->logits
    };
    for (size_t i = 0; i < sizeof(scratch) / sizeof(scratch[0]); i++)
        ds4_gpu_tensor_free(scratch[i]);
    ds4_ergo_cache_free(d->cache);
    if (d->arena && d->arena != MAP_FAILED) {
        /* The engine owns one decoder and tears down Metal before unmapping
         * the model and expert arenas. */
        ds4_gpu_cleanup();
        munmap(d->arena, d->arena_bytes);
    }
    free(d);
}

ds4_ergo_decoder *ds4_ergo_decoder_create(const ds4_ergo_weights *weights,
    const ds4_ergo_resident *resident, const ds4_ergo_memory_plan *memory,
    uint32_t context, char *err, size_t errlen) {
    const char *q2_dir = getenv("DS4_ERGO_Q2_DOWN_DIR");
    const uint64_t matrix = ergo_expert_matrix_bytes(false);
    if (!weights || !resident || !memory || !context || !memory->expert_arena) {
        snprintf(err, errlen, "Ergo: invalid decoder memory plan");
        return NULL;
    }
    ds4_ergo_decoder *d = calloc(1, sizeof(*d));
    if (!d) return NULL;
    d->weights = weights;
    d->resident = resident;
    d->context = context;
    d->arena_bytes = memory->expert_arena;
    d->arena = mmap(NULL, d->arena_bytes, PROT_READ | PROT_WRITE,
                    MAP_PRIVATE | MAP_ANON, -1, 0);
    if (d->arena == MAP_FAILED) goto fail;
    d->q2_down = q2_dir != NULL;
    d->cache = ds4_ergo_cache_create_sized(d->arena, d->arena_bytes, matrix,
                                         ergo_expert_matrix_bytes(d->q2_down));
    if (!d->cache) goto fail;
    if (q2_dir && !ds4_ergo_cache_set_q2_dir(d->cache, q2_dir)) {
        snprintf(err, errlen, "Ergo: DS4_ERGO_Q2_DOWN_DIR must name an existing directory");
        ds4_ergo_decoder_free(d);
        return NULL;
    }
    for (unsigned i = 0; i < DS4_ERGO_LAYERS; i++) {
        uint64_t bytes = (uint64_t)ergo_capacity(i, context) *
                         DS4_ERGO_KV_HEADS * DS4_ERGO_HEAD_DIM * sizeof(uint16_t);
        d->k[i] = ds4_gpu_tensor_alloc(bytes);
        d->v[i] = ds4_gpu_tensor_alloc(bytes);
        if (!d->k[i] || !d->v[i]) goto fail;
    }
#define ALLOC(field, elements) do { \
    d->field = ds4_gpu_tensor_alloc((uint64_t)(elements) * sizeof(float)); \
    if (!d->field) goto fail; \
} while (0)
    ALLOC(state, DS4_ERGO_HIDDEN);
    ALLOC(norm, DS4_ERGO_HIDDEN);
    ALLOC(branch, DS4_ERGO_HIDDEN);
    ALLOC(mixed, DS4_ERGO_HIDDEN);
    ALLOC(qkv, (DS4_ERGO_HEADS + 2 * DS4_ERGO_KV_HEADS) * DS4_ERGO_HEAD_DIM);
    ALLOC(q, DS4_ERGO_HIDDEN);
    ALLOC(attention, DS4_ERGO_HIDDEN);
    ALLOC(mid, DS4_ERGO_DENSE);
    ALLOC(expert_raw, DS4_ERGO_HIDDEN);
    ALLOC(router, DS4_ERGO_EXPERTS);
    ALLOC(ids, DS4_ERGO_TOP_K);
    ALLOC(probabilities, DS4_ERGO_EXPERTS);
    ALLOC(route_weights, DS4_ERGO_TOP_K + 1);
    ALLOC(routes, DS4_ERGO_HIDDEN * (DS4_ERGO_TOP_K + 1));
    ALLOC(logits, DS4_ERGO_VOCAB);
#undef ALLOC
    for (unsigned i = 0; i <= DS4_ERGO_TOP_K; i++) {
        uint64_t bytes = DS4_ERGO_HIDDEN * sizeof(float);
        d->route[i] = ds4_gpu_tensor_view(d->routes, bytes * i, bytes);
        if (!d->route[i]) goto fail;
    }
    if (!ds4_gpu_set_model_map_range(d->arena, d->arena_bytes, 0,
                                     d->arena_bytes, matrix)) goto fail;
    if (getenv("DS4_ERGO_MEMORY_REPORT")) {
        const double gib = (double)(UINT64_C(1) << 30);
        fprintf(stderr, "ds4: Ergo memory limit=%.2f GiB weights=%.2f GiB "
                        "KV=%.2f GiB experts=%.2f GiB (%u slots) scratch=%.2f GiB\n",
                memory->limit / gib, memory->weights / gib, memory->kv / gib,
                memory->expert_arena / gib, memory->expert_slots, memory->scratch / gib);
        ds4_gpu_print_memory_report("Ergo decoder at startup");
    }
    return d;
fail:
    snprintf(err, errlen, "Ergo: cannot allocate decoder buffers");
    ds4_ergo_decoder_free(d);
    return NULL;
}

void ds4_ergo_decoder_reset(ds4_ergo_decoder *d) {
    if (!d) return;
    d->position = 0;
    d->failed = false;
}

static bool ergo_norm(ds4_ergo_decoder *d, ds4_gpu_tensor *output,
                       const ds4_gpu_tensor *input, uint64_t offset) {
    return ds4_gpu_rms_norm_weight_tensor(output, input, d->resident->arena,
        d->resident->bytes, offset, DS4_ERGO_HIDDEN, 1e-12f);
}

static bool ergo_mat(ds4_ergo_decoder *d, ds4_gpu_tensor *output,
    const ds4_gpu_tensor *input, uint64_t offset, uint32_t cols, uint32_t rows) {
    const uint32_t bf16 = 30;
    return ds4_gpu_qwen4_multi_gemv_tensor(input, 1, cols, 1, &output,
        d->resident->arena, d->resident->bytes, &offset, &bf16, &rows);
}

static ds4_gpu_tensor *ergo_small_weight(ds4_ergo_decoder *d, uint64_t offset,
                                         uint32_t count) {
    uint64_t bytes = (uint64_t)count * sizeof(float);
    ds4_gpu_tensor *t = ds4_gpu_tensor_alloc(bytes);
    if (t && ds4_gpu_tensor_write(t, 0,
            (const char *)d->resident->arena + offset, bytes)) return t;
    ds4_gpu_tensor_free(t);
    return NULL;
}

static bool ergo_attention_step(ds4_ergo_decoder *d, unsigned layer) {
    const ds4_ergo_resident_layer *w = &d->resident->layers[layer];
    const uint32_t hidden = DS4_ERGO_HIDDEN;
    const uint32_t qkv = (DS4_ERGO_HEADS + 2 * DS4_ERGO_KV_HEADS) * DS4_ERGO_HEAD_DIM;
    const bool local = (layer + 1) % 4 != 0;
    uint32_t capacity = ergo_capacity(layer, d->context);
    ds4_gpu_tensor *qn = ergo_small_weight(d, w->query_norm, DS4_ERGO_HEAD_DIM);
    ds4_gpu_tensor *kn = ergo_small_weight(d, w->key_norm, DS4_ERGO_HEAD_DIM);
    bool ok = qn && kn && ergo_norm(d, d->norm, d->state, w->attention_norm) &&
        ds4_gpu_ergo_round_bf16(d->norm, hidden) &&
        ergo_mat(d, d->qkv, d->norm, w->qkv, hidden, qkv) &&
        ds4_gpu_ergo_round_bf16(d->qkv, qkv) &&
        ds4_gpu_ergo_attention(d->attention, d->qkv, qn, kn, d->q,
            d->k[layer], d->v[layer], DS4_ERGO_HEADS, DS4_ERGO_KV_HEADS,
            DS4_ERGO_HEAD_DIM, d->position, capacity, local ? capacity : 0,
            1e-12f, 1e6f, true) &&
        ergo_mat(d, d->branch, d->attention, w->attention_output, hidden, hidden) &&
        ds4_gpu_ergo_round_bf16(d->branch, hidden);
    ds4_gpu_tensor_free(qn);
    ds4_gpu_tensor_free(kn);
    return ok;
}

static bool ergo_residual_step(ds4_ergo_decoder *d, uint64_t norm, uint64_t gate) {
    ds4_gpu_tensor *g = ergo_small_weight(d, gate, DS4_ERGO_HIDDEN);
    bool ok = g && ergo_norm(d, d->norm, d->branch, norm) &&
        ds4_gpu_ergo_residual(d->mixed, d->norm, d->state, g, DS4_ERGO_HIDDEN);
    ds4_gpu_tensor_free(g);
    if (ok) {
        ds4_gpu_tensor *previous = d->state;
        d->state = d->mixed;
        d->mixed = previous;
    }
    return ok;
}

static bool ergo_ffn_step(ds4_ergo_decoder *d, unsigned layer) {
    const ds4_ergo_resident_layer *w = &d->resident->layers[layer];
    const uint32_t hidden = DS4_ERGO_HIDDEN;
    uint32_t width = layer ? DS4_ERGO_SHARED : DS4_ERGO_DENSE;
    if (!ergo_norm(d, d->norm, d->state, w->ffn_norm) ||
        !ds4_gpu_ergo_round_bf16(d->norm, hidden) ||
        !ergo_mat(d, d->mid, d->norm, w->up, hidden, width) ||
        !ds4_gpu_ergo_round_bf16(d->mid, width) ||
        !ds4_gpu_ergo_relu2(d->mid, d->mid, width) ||
        !ds4_gpu_ergo_round_bf16(d->mid, width) ||
        !ergo_mat(d, d->branch, d->mid, w->down, width, hidden) ||
        !ds4_gpu_ergo_round_bf16(d->branch, hidden)) return false;
    if (!layer) return true;
    if (!ergo_norm(d, d->route[DS4_ERGO_TOP_K], d->branch, w->shared_norm) ||
        !ds4_gpu_ergo_round_bf16(d->route[DS4_ERGO_TOP_K], hidden) ||
        !ergo_mat(d, d->router, d->norm, w->router, hidden, DS4_ERGO_EXPERTS) ||
        !ds4_gpu_glm_router_select_tensor(d->ids, d->route_weights, d->probabilities,
            d->resident->arena, d->resident->bytes, w->router_bias, d->router,
            DS4_ERGO_EXPERTS, DS4_ERGO_TOP_K, 2.8284271247461903f) ||
        !ds4_gpu_ergo_round_bf16(d->route_weights, DS4_ERGO_TOP_K)) return false;
    uint32_t ids[DS4_ERGO_TOP_K];
    if (!ds4_gpu_tensor_read(d->ids, 0, ids, sizeof(ids))) return false;
    for (unsigned i = 0; i < DS4_ERGO_TOP_K; i++)
        if (ids[i] >= DS4_ERGO_EXPERTS) return false;
    const ds4_ergo_expert_weights *experts = &d->weights->layers[layer].experts;
    for (size_t first = 0; first < DS4_ERGO_TOP_K;) {
        size_t count = ds4_ergo_cache_capacity(d->cache);
        if (count > DS4_ERGO_TOP_K - first) count = DS4_ERGO_TOP_K - first;
        uint64_t up[DS4_ERGO_TOP_K], down[DS4_ERGO_TOP_K];
        if (!ds4_ergo_cache_get_batch(d->cache, layer, ids + first, count,
                &experts->up, &experts->up_scales, &experts->down,
                &experts->down_scales, up, down) || !ds4_gpu_begin_commands()) return false;
        bool ok = true;
        for (size_t i = 0; ok && i < count; i++) {
            const size_t route = first + i;
            ok = ds4_gpu_ergo_encode_expert(d->arena, d->arena_bytes, up[i],
                    down[i], d->q2_down ? 10 : 39, hidden, DS4_ERGO_INTERMEDIATE, d->norm, d->mid,
                    d->expert_raw, true) &&
                 ergo_norm(d, d->route[route], d->expert_raw,
                    w->expert_norm + (uint64_t)ids[route] * hidden * sizeof(float)) &&
                 ds4_gpu_ergo_round_bf16(d->route[route], hidden);
        }
        if (!ds4_gpu_end_commands() || !ok) return false;
        first += count;
    }
    return ds4_gpu_hc_weighted_sum_bf16_tensor(d->expert_raw, d->routes,
                                               d->route_weights, hidden, DS4_ERGO_TOP_K) &&
           ds4_gpu_add_tensor(d->branch, d->expert_raw, d->route[DS4_ERGO_TOP_K], hidden) &&
           ds4_gpu_ergo_round_bf16(d->branch, hidden);
}

bool ds4_ergo_decoder_eval(ds4_ergo_decoder *d, uint32_t token,
                           float *logits, char *err, size_t errlen) {
    if (!d || d->failed || token >= DS4_ERGO_VOCAB || d->position >= d->context) {
        snprintf(err, errlen, "Ergo: invalid token, exhausted context, or invalid KV state");
        return false;
    }
    const uint64_t row = DS4_ERGO_HIDDEN * sizeof(float);
    const char *embedding = (const char *)d->resident->arena + d->resident->embedding;
    unsigned layer = 0;
    if (!ds4_gpu_tensor_write(d->state, 0, embedding + token * row, row)) goto fail;
    for (; layer < DS4_ERGO_LAYERS; layer++) {
        const ds4_ergo_resident_layer *w = &d->resident->layers[layer];
        if (!ergo_attention_step(d, layer) ||
            !ergo_residual_step(d, w->post_attention_norm, w->attention_gate) ||
            !ergo_ffn_step(d, layer) ||
            !ergo_residual_step(d, w->post_ffn_norm, w->ffn_gate)) goto fail;
    }
    if (logits && (!ergo_norm(d, d->norm, d->state, d->resident->output_norm) ||
        !ds4_gpu_ergo_round_bf16(d->norm, DS4_ERGO_HIDDEN) ||
        !ergo_mat(d, d->logits, d->norm, d->resident->output,
                   DS4_ERGO_HIDDEN, DS4_ERGO_VOCAB) ||
        !ds4_gpu_tensor_read(d->logits, 0, logits, DS4_ERGO_VOCAB * sizeof(float)))) goto fail;
    d->position++;
    return true;
fail:
    d->failed = true;
    snprintf(err, errlen, "Ergo: Metal forward failed at position %u, layer %u",
             d->position, layer);
    return false;
}
