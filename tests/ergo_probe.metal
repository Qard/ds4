#include <metal_stdlib>
using namespace metal;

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

struct ergo_attn_args { uint heads, kv_heads, dim, pos, capacity, window; float eps; };

kernel void ergo_prepare_qkv(constant ergo_attn_args &a,
        device const float *qkv, device const float *qn, device const float *kn,
        device const float *rope, device float *q, device float *kc, device float *vc,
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
    if (a.window) {
        uint pair = d ^ 1;
        float other = qkv[start+pair] * inv * norm[pair];
        v = v * rope[(d/2)*2] + (d%2 ? other : -other) * rope[(d/2)*2+1];
    }
    if (is_q) q[h*a.dim+d] = v;
    else {
        uint idx = ((a.pos % a.capacity) * a.kv_heads + h) * a.dim+d;
        kc[idx] = v;
        vc[idx] = qkv[(a.heads+a.kv_heads+h)*a.dim+d];
    }
}

// Deliberately simple exact-attention oracle for the prototype, not a long-
// context production kernel. Uses a bounded ring only for local layers.
kernel void ergo_attention(constant ergo_attn_args &a, device const float *q,
        device const float *kc, device const float *vc, device float *out,
        uint i [[thread_position_in_grid]]) {
    uint head = i / a.dim, d = i % a.dim;
    if (head >= a.heads) return;
    uint kv = head / (a.heads / a.kv_heads);
    uint first = a.window && a.pos+1 > a.window ? a.pos+1-a.window : 0;
    float max_score = -INFINITY, denom = 0, value = 0;
    for (uint t = first; t <= a.pos; ++t) {
        uint off = ((t % a.capacity) * a.kv_heads+kv)*a.dim;
        float dot = 0;
        for (uint j = 0; j < a.dim; ++j) dot += q[head*a.dim+j] * kc[off+j];
        float score = dot * rsqrt(float(a.dim));
        // Online stable softmax avoids a context-sized score allocation.
        float next = max(max_score, score), old = exp(max_score-next), w = exp(score-next);
        denom = denom*old+w; value = value*old+w*vc[off+d]; max_score = next;
    }
    out[i] = value/denom;
}
