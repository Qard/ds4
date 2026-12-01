static inline float ergo_bf16(float x) {
    uint bits = as_type<uint>(x);
    if ((bits & 0x7f800000u) == 0x7f800000u)
        return (bits & 0x007fffffu) ? as_type<float>(bits | 0x00400000u) : x;
    bits += 0x7fffu + ((bits >> 16) & 1u);
    return as_type<float>(bits & 0xffff0000u);
}

kernel void ergo_round_bf16(device float *value, constant uint &count,
                             uint i [[thread_position_in_grid]]) {
    if (i < count) value[i] = ergo_bf16(value[i]);
}

kernel void ergo_relu2(device const float *x, device float *y,
                      constant uint &n, uint i [[thread_position_in_grid]]) {
    if (i < n) { float v = max(x[i], 0.0f); y[i] = v * v; }
}

kernel void ergo_residual(device const float *branch, device const float *residual,
        device const float *gate, device float *out, constant uint &n,
        uint i [[thread_position_in_grid]]) {
    if (i >= n) return;
    float g = 1.0f / (1.0f + exp(-gate[i]));
    // sqrt(1+g) * exp(-softplus(w)/2) == sqrt(1-g*g).
    // Use a stable sigmoid(-w) to avoid cancellation for large positive gates.
    float rg = sqrt((1.0f + g) / (1.0f + exp(gate[i])));
    out[i] = g * branch[i] + rg * residual[i];
}

struct ergo_attn_args { uint heads, kv_heads, dim, pos, capacity, window; float eps; uint bf16; };

kernel void ergo_prepare_qkv(constant ergo_attn_args &a,
        device const float *qkv, device const float *qn, device const float *kn,
        device const float *rope, device float *q, device uchar *kc, device uchar *vc,
        uint i [[thread_position_in_grid]]) {
    uint head = i / a.dim, d = i % a.dim;
    if (head >= a.heads + a.kv_heads) return;
    bool is_q = head < a.heads;
    uint h = is_q ? head : head - a.heads;
    uint start = head * a.dim;
    float sum = 0;
    for (uint j = 0; j < a.dim; ++j) sum += qkv[start+j] * qkv[start+j];
    float inv = rsqrt(sum / float(a.dim) + a.eps);
    device const float *norm = is_q ? qn : kn;
    float v = qkv[start+d] * inv * norm[d];
    if (a.bf16) v = ergo_bf16(v);
    if (a.window) {
        uint pair = d ^ 1;
        float other = qkv[start+pair] * inv * norm[pair];
        if (a.bf16) other = ergo_bf16(other);
        v = v * rope[(d/2)*2] + (d%2 ? other : -other) * rope[(d/2)*2+1];
        if (a.bf16) v = ergo_bf16(v);
    }
    if (is_q) q[h*a.dim+d] = v;
    else {
        uint idx = ((a.pos % a.capacity) * a.kv_heads + h) * a.dim+d;
        float value = qkv[(a.heads+a.kv_heads+h)*a.dim+d];
        if (a.bf16) {
            ((device ushort *)kc)[idx] = ushort(as_type<uint>(v) >> 16);
            ((device ushort *)vc)[idx] = ushort(as_type<uint>(value) >> 16);
        } else {
            ((device float *)kc)[idx] = v;
            ((device float *)vc)[idx] = value;
        }
    }
}

static inline float ergo_cache_at(device const uchar *cache, uint i, uint bf16) {
    return bf16 ? as_type<float>(uint(((device const ushort *)cache)[i]) << 16) :
                  ((device const float *)cache)[i];
}

// A SIMD group owns one head. Each lane holds up to eight output channels
// and shares the score reduction, so K is read only once per query head.
kernel void ergo_attention(constant ergo_attn_args &a, device const float *q,
        device const uchar *kc, device const uchar *vc, device float *out,
        uint head [[threadgroup_position_in_grid]],
        ushort lane [[thread_index_in_simdgroup]]) {
    uint kv = head / (a.heads / a.kv_heads);
    uint first = a.window && a.pos + 1 > a.window ? a.pos + 1 - a.window : 0;
    uint width = (a.dim + 31) / 32;
    float query[8], values[8] = {};
    for (uint i = 0; i < width; i++) {
        uint channel = lane + 32 * i;
        query[i] = channel < a.dim ? q[head * a.dim + channel] : 0.0f;
    }
    float max_score = -INFINITY, denominator = 0.0f;
    for (uint t = first; t <= a.pos; t++) {
        uint row = a.window ? t % a.capacity : t;
        uint offset = (row * a.kv_heads + kv) * a.dim;
        float partial = 0.0f;
        for (uint i = 0; i < width; i++) {
            uint channel = lane + 32 * i;
            if (channel < a.dim)
                partial += query[i] * ergo_cache_at(kc, offset + channel, a.bf16);
        }
        float score = simd_sum(partial) * rsqrt(float(a.dim));
        float next = max(max_score, score);
        float previous = exp(max_score - next), weight = exp(score - next);
        denominator = denominator * previous + weight;
        for (uint i = 0; i < width; i++) {
            uint channel = lane + 32 * i;
            if (channel < a.dim)
                values[i] = values[i] * previous +
                            weight * ergo_cache_at(vc, offset + channel, a.bf16);
        }
        max_score = next;
    }
    for (uint i = 0; i < width; i++) {
        uint channel = lane + 32 * i;
        if (channel < a.dim) {
            float result = values[i] / denominator;
            out[head * a.dim + channel] = a.bf16 ? ergo_bf16(result) : result;
        }
    }
}
