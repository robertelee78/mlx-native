#include <metal_stdlib>
using namespace metal;

// 256 threads = eight SIMD groups. All projected activations are T; explicit
// T(...) conversions between operations are part of the BF16 contract.
struct GroupedDeltaParams {
    uint rows, first, end, width, flags;
};

inline bool gd_active(constant GroupedDeltaParams &p, uint row) {
    return row >= p.first && row < p.end;
}
inline float gd_sigmoid(float x) { return 1.0f / (1.0f + precise::exp(-x)); }
inline float gd_sum(float part, threadgroup float *scratch, uint tid) {
    float s = simd_sum(part);
    if ((tid & 31) == 0) scratch[tid / 32] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint lane = tid & 31;
    float result = simd_sum(lane < 8 ? scratch[lane] : 0.0f);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return result;
}

template<typename T>
inline float gd_rms(device const T *x, uint h, threadgroup float *scratch, uint tid) {
    float sum = 0;
    for (uint i = tid; i < h; i += 256) {
        float v = float(x[i]);
        sum += v * v;
    }
    return rsqrt(gd_sum(sum, scratch, tid) / float(h) + 1e-6f);
}

template<typename T>
kernel void gd_norm(constant GroupedDeltaParams &p [[buffer(0)]],
                    device const T *x [[buffer(1)]], device const T *w [[buffer(2)]],
                    device T *out [[buffer(3)]], uint2 g [[threadgroup_position_in_grid]],
                    uint tid [[thread_index_in_threadgroup]]) {
    if (g.y >= p.rows || g.x >= 4) return;
    threadgroup float scratch[8];
    uint h = p.width, base = (g.y * 4 + g.x) * h;
    bool live = gd_active(p, g.y);
    float inv = live ? gd_rms(x + base, h, scratch, tid) : 0.0f;
    for (uint i = tid; i < h; i += 256)
        out[base+i] = T(live ? float(x[base+i]) * inv * (1.0f + float(w[g.x*h+i])) : 0.0f);
}

template<typename T>
kernel void gd_down(constant GroupedDeltaParams &p [[buffer(0)]],
                    device const T *x [[buffer(1)]], device const T *down [[buffer(2)]],
                    device const T *inject [[buffer(3)]], device T *low [[buffer(4)]],
                    device T *coeff [[buffer(5)]], uint2 g [[threadgroup_position_in_grid]],
                    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    uint rank = p.width == 2048 ? 256 : 4, n = 4 * p.width;
    uint j = g.x * 8 + sg;
    if (g.y >= p.rows || j >= rank + 4 * p.flags) return;
    device const T *w = j < rank ? down + j*n : inject + (j-rank)*n;
    bool live = gd_active(p, g.y);
    float dot = 0;
    if (live) {
        // Expose independent loads without changing the lane's ordered sum
        // or the SIMD reduction. The reduced-width control uses the tail.
        uint i = lane;
        for (; i + 7*32 < n; i += 8*32) {
            #pragma unroll
            for (uint a = 0; a < 8; ++a)
                dot += float(x[g.y*n+i+32*a]) * float(w[i+32*a]);
        }
        for (; i < n; i += 32) dot += float(x[g.y*n+i]) * float(w[i]);
    }
    float z = float(T(float(T(simd_sum(dot))) * 0.25f));
    if (lane == 0) {
        if (j < rank) low[g.y*rank+j] = T(z * gd_sigmoid(z));
        else coeff[g.y*4+j-rank] = T(live ? 2.0f * float(T(gd_sigmoid(z))) : 0.0f);
    }
}

template<typename T>
kernel void gd_read(constant GroupedDeltaParams &p [[buffer(0)]],
                    device const T *x [[buffer(1)]], device const T *low [[buffer(2)]],
                    device const T *up [[buffer(3)]], device T *mixed [[buffer(4)]],
                    uint2 g [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
                    uint sg [[simdgroup_index_in_threadgroup]]) {
    uint h = p.width, rank = h == 2048 ? 256 : 4, i = g.x * 8 + sg;
    if (g.y >= p.rows || i >= h) return;
    if (!gd_active(p, g.y)) {
        if (lane == 0) mixed[g.y*h+i] = T(0.0f);
        return;
    }
    float4 dot = 0.0f;
    for (uint k = lane; k < rank; k += 32) {
        float v = float(low[g.y*rank+k]);
        for (uint s = 0; s < 4; ++s) dot[s] += v * float(up[(s*h+i)*rank+k]);
    }
    dot = simd_sum(dot);
    if (lane == 0) {
        float acc = 0;
        for (uint s = 0; s < 4; ++s) {
            float gate = float(T(gd_sigmoid(float(T(dot[s])))));
            acc += float(T(gate * float(x[(g.y*4+s)*h+i])));
        }
        mixed[g.y*h+i] = T(acc * 0.25f);
    }
}

template<typename T>
kernel void gd_write(constant GroupedDeltaParams &p [[buffer(0)]],
                     device const T *x [[buffer(1)]], device const T *coeff [[buffer(2)]],
                     device const T *y [[buffer(3)]], device T *out [[buffer(4)]],
                     uint2 pos [[thread_position_in_grid]]) {
    uint h = p.width, i = pos.x, t = pos.y;
    if (i >= 4*h || t >= p.rows) return;
    uint j = t*4*h+i;
    if (!gd_active(p,t)) { out[j] = T(0.0f); return; }
    float branch = float(T(float(y[t*h+i%h]) * float(coeff[t*4+i/h])));
    out[j] = T(float(x[j]) + branch);
}

template<typename T>
kernel void gd_ple(constant GroupedDeltaParams &p [[buffer(0)]],
                   device const T *key [[buffer(1)]], device const T *query [[buffer(2)]],
                   device const T *value [[buffer(3)]], device const T *wk [[buffer(4)]],
                   device const T *wq [[buffer(5)]], device const T *wc [[buffer(6)]],
                   device T *gated [[buffer(7)]], device T *norm [[buffer(8)]],
                   uint2 g [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    if (g.y >= p.rows || g.x >= 4) return;
    uint h = p.width, base = (g.y*4+g.x)*h, offset = g.x*h;
    if (!gd_active(p,g.y)) {
        for (uint i = tid; i < h; i += 256) {
            gated[base+i] = T(0.0f);
            norm[base+i] = T(0.0f);
        }
        return;
    }
    threadgroup float scratch[8];
    float ik = gd_rms(key+base, h, scratch, tid);
    float iq = gd_rms(query+base, h, scratch, tid);
    float dot = 0;
    for (uint i = tid; i < h; i += 256) {
        float k = float(T(float(key[base+i]) * ik * (1.0f + float(wk[offset+i]))));
        float q = float(T(float(query[base+i]) * iq * (1.0f + float(wq[offset+i]))));
        dot += float(T(k * q));
    }
    float r = float(T(float(T(gd_sum(dot, scratch, tid))) / sqrt(float(h))));
    float magnitude = float(T(sqrt(max(abs(r), float(T(1e-6f))))));
    float gate = float(T(gd_sigmoid(sign(r)*magnitude)));
    float sum = 0;
    float vals[8];
    for (uint i = tid; i < h; i += 256) {
        float v = float(T(gate * float(value[g.y*h+i])));
        vals[i/256] = v;
        gated[base+i] = T(v);
        sum += v*v;
    }
    float inv = rsqrt(gd_sum(sum, scratch, tid) / float(h) + 1e-6f);
    for (uint i = tid; i < h; i += 256)
        norm[base+i] = T(vals[i/256] * inv * (1.0f + float(wc[offset+i])));
}

template<typename T,bool Accumulate=false>
kernel void gd_conv(constant GroupedDeltaParams &p [[buffer(0)]],
                    device const T *x [[buffer(1)]], device const T *w [[buffer(2)]],
                    device const T *add [[buffer(3)]], device const T *history [[buffer(4)]],
                    device T *next [[buffer(5)]], device T *out [[buffer(6)]],
                    uint2 pos [[thread_position_in_grid]]) {
    uint i = pos.x, t = pos.y, c = p.width, keep = p.flags;
    if (i >= c || t >= p.rows) return;
    // Logical concatenation [history | live rows], no materialized prefix.
    for (uint j = t; j < keep; j += p.rows) {
        uint src = j + (p.end-p.first);
        next[i*keep+j] = src < keep ? history[i*keep+src] : x[(p.first+src-keep)*c+i];
    }
    if (!gd_active(p,t)) { out[t*c+i] = T(0.0f); return; }
    uint dilation = keep == 9 ? 3 : 1;
    float y = 0;
    for (uint tap = 0; tap < 4; ++tap) {
        uint src = keep + (t-p.first) - (3-tap)*dilation;
        float v = src < keep ? float(history[i*keep+src]) : float(x[(p.first+src-keep)*c+i]);
        y += v * float(w[i*4+tap]);
    }
    y = float(T(y));
    float activated = float(T(y * gd_sigmoid(y)));
    // Rounding here is observable before addition to the hidden stream.
    T delta=T(keep == 9 ? activated + float(add[t*c+i]) : activated);
    if constexpr(Accumulate) out[t*c+i]=T(float(out[t*c+i])+float(delta));
    else out[t*c+i]=delta;
}

template<typename T>
kernel void gd_gates(constant GroupedDeltaParams &p [[buffer(0)]],
                     device const T *a [[buffer(1)]], device const T *b [[buffer(2)]],
                     device const T *a_log [[buffer(3)]], device const T *bias [[buffer(4)]],
                     device float *log_decay [[buffer(5)]], device float *beta [[buffer(6)]],
                     uint i [[thread_position_in_grid]]) {
    if (i >= p.rows*32) return;
    if (!gd_active(p,i/32)) { log_decay[i] = 0; beta[i] = 0; return; }
    float x = float(a[i]) + float(bias[i%32]);
    // Compensate for cancellation in log(1 + exp(x)) for small exp(x).
    float v = precise::exp(-abs(x)), u = 1.0f + v;
    float correction = u == 1.0f ? v : precise::log(u) * (v / (u-1.0f));
    float softplus = x > 20.0f ? x : max(x,0.0f) + correction;
    log_decay[i] = -precise::exp(float(a_log[i%32])) * softplus;
    beta[i] = float(T(gd_sigmoid(float(b[i]))));
}

// One SIMD group owns four contiguous V columns. Each lane retains four K
// rows across the whole window. The physical state is [head,K,V], not [V,K].
template<typename T, uint Groups=8, bool Full=false>
kernel void gd_scan(constant GroupedDeltaParams &p [[buffer(0)]],
                    device const T *q [[buffer(1)]], device const T *k [[buffer(2)]],
                    device const T *v [[buffer(3)]], device const float *log_decay [[buffer(4)]],
                    device const float *beta [[buffer(5)]], device const packed_float4 *initial [[buffer(6)]],
                    device packed_float4 *state [[buffer(7)]], device T *out [[buffer(8)]],
                    device packed_float4 *capture [[buffer(9)]], uint2 g [[threadgroup_position_in_grid]],
                    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    uint head = g.y, col = g.x*Groups+sg;
    if (head >= 32 || col >= 32) return;
    uint base = (head*128+lane*4)*32+col;
    float4 s[4];
    for (uint i = 0; i < 4; ++i) s[i] = float4(initial[base+i*32]);
    bool packed = Full || (p.flags & 1) != 0;
    for (uint t = 0; t < p.rows; ++t) {
        uint dst = (t*32+head)*128 + col*4;
        float4 y = 0.0f;
        if (Full || gd_active(p,t)) {
            uint qi = t*(packed ? 8192 : 2048) + (head/2)*128 + lane*4;
            uint ki = qi + (packed ? 2048 : 0);
            uint vi = dst + (packed ? (t+1)*4096 : 0);
            float4 qt, kt;
            for (uint i = 0; i < 4; ++i) { qt[i] = float(q[qi+i]); kt[i] = float(k[ki+i]); }
            float2 ss = simd_sum(float2(dot(qt,qt), dot(kt,kt)));
            qt = (qt * rsqrt(ss.x + 1e-6f)) / sqrt(128.0f);
            kt *= rsqrt(ss.y + 1e-6f);
            float decay = precise::exp(log_decay[t*32+head]);
            float4 pred = 0.0f;
            for (uint i = 0; i < 4; ++i) {
                s[i] *= decay;
                pred += kt[i] * s[i];
            }
            float4 vt = float4(float(v[vi]), float(v[vi+1]), float(v[vi+2]), float(v[vi+3]));
            float4 delta = (vt - simd_sum(pred)) * beta[t*32+head];
            for (uint i = 0; i < 4; ++i) {
                s[i] += kt[i] * delta;
                y += qt[i] * s[i];
            }
            y = simd_sum(y);
        }
        if (lane == 0) for (uint j = 0; j < 4; ++j) out[dst+j] = T(y[j]);
        if (!Full && (p.flags & 2)) for (uint i = 0; i < 4; ++i)
            capture[t*131072+base+i*32] = packed_float4(s[i]);
    }
    for (uint i = 0; i < 4; ++i) state[base+i*32] = packed_float4(s[i]);
}

template<typename T>
kernel void gd_gate(constant GroupedDeltaParams &p [[buffer(0)]],
                    device const T *x [[buffer(1)]], device const T *z [[buffer(2)]],
                    device const T *w [[buffer(3)]], device T *out [[buffer(4)]],
                    uint tid [[thread_position_in_grid]]) {
    uint row = tid/32;
    if (row >= p.rows) return;
    uint lane = tid%32;
    float sum = 0;
    for (uint i = lane; i < 128; i += 32) {
        float v = float(x[row*128+i]);
        sum += v*v;
    }
    float inv = rsqrt(simd_sum(sum) / 128.0f + 1e-6f);
    for (uint i = lane; i < 128; i += 32) {
        uint j = row*128+i;
        float normalized = float(T(float(x[j]) * inv));
        float scaled = float(T(normalized * float(w[i])));
        out[j] = T(scaled * gd_sigmoid(float(z[j])));
    }
}

// Preserve the same K=lane+32*i scalar order and SIMD reduction as gd_down.
// Each SIMD handles several independent token rows for one output channel.
template<uint R>
kernel void gd_down_rows(constant GroupedDeltaParams &p [[buffer(0)]],
    device const bfloat *x [[buffer(1)]], device const bfloat *down [[buffer(2)]],
    device const bfloat *inject [[buffer(3)]], device bfloat *low [[buffer(4)]],
    device bfloat *coeff [[buffer(5)]], uint2 g [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    uint j=g.x*8+sg, row=g.y*R;
    if (j>=256+4*p.flags || row>=p.rows) return;
    device const bfloat *w=j<256 ? down+j*8192 : inject+(j-256)*8192;
    float dot[R]={};
    for(uint k=0;k<8192;k+=256) {
        #pragma unroll
        for(uint b=0;b<8;++b) {
            uint z=k+b*32+lane;
            float weight=float(w[z]);
            #pragma unroll
            for(uint r=0;r<R;++r) {
                uint t=min(row+r,p.rows-1);
                dot[r]+=float(x[t*8192+z])*weight;
            }
        }
    }
    #pragma unroll
    for(uint r=0;r<R;++r) {
        float z=float(bfloat(float(bfloat(simd_sum(dot[r])))*0.25f));
        uint t=row+r;
        if(lane==0 && t<p.rows) {
            bool live=t>=p.first && t<p.end;
            float sig=1.0f/(1.0f+precise::exp(-z));
            if(j<256)low[t*256+j]=live?bfloat(z*sig):0.0bf;
            else coeff[t*4+j-256]=live?bfloat(2.0f*float(bfloat(sig))):0.0bf;
        }
    }
}

template<uint R>
kernel void gd_read_rows(constant GroupedDeltaParams &p [[buffer(0)]],
    device const bfloat *x [[buffer(1)]],device const bfloat *low [[buffer(2)]],
    device const bfloat *up [[buffer(3)]],device bfloat *out [[buffer(4)]],
    uint2 g [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    uint i=g.x*8+sg, row=g.y*R;
    if (i>=2048 || row>=p.rows) return;
    float4 dots[R]={};
    #pragma unroll
    for(uint z=0;z<8;++z) {
        uint k=z*32+lane;
        float4 w;
        #pragma unroll
        for(uint s=0;s<4;++s)w[s]=float(up[(s*2048+i)*256+k]);
        #pragma unroll
        for(uint r=0;r<R;++r)dots[r]+=float(low[min(row+r,p.rows-1)*256+k])*w;
    }
    #pragma unroll
    for(uint r=0;r<R;++r){
        float4 dot=simd_sum(dots[r]);
        uint t=row+r;
        if(lane==0 && t<p.rows){
            float acc=0;
            #pragma unroll
            for(uint s=0;s<4;++s){
                float sig=1.0f/(1.0f+precise::exp(-float(bfloat(dot[s]))));
                acc+=float(bfloat(float(bfloat(sig))*float(x[(t*4+s)*2048+i])));
            }
            out[t*2048+i]=t>=p.first && t<p.end?bfloat(acc*0.25f):0.0bf;
        }
    }
}
template [[host_name("grouped_delta_down_rows_bf16")]] kernel decltype(gd_down_rows<4>) gd_down_rows<4>;
template [[host_name("grouped_delta_read_rows_bf16")]] kernel decltype(gd_read_rows<4>) gd_read_rows<4>;
template [[host_name("grouped_delta_down_fixed_bf16")]] kernel decltype(gd_down_rows<1>) gd_down_rows<1>;
template [[host_name("grouped_delta_read_fixed_bf16")]] kernel decltype(gd_read_rows<1>) gd_read_rows<1>;

template [[host_name("grouped_delta_norm_f32")]] kernel decltype(gd_norm<float>) gd_norm<float>;
template [[host_name("grouped_delta_norm_bf16")]] kernel decltype(gd_norm<bfloat>) gd_norm<bfloat>;
template [[host_name("grouped_delta_down_f32")]] kernel decltype(gd_down<float>) gd_down<float>;
template [[host_name("grouped_delta_down_bf16")]] kernel decltype(gd_down<bfloat>) gd_down<bfloat>;
template [[host_name("grouped_delta_read_f32")]] kernel decltype(gd_read<float>) gd_read<float>;
template [[host_name("grouped_delta_read_bf16")]] kernel decltype(gd_read<bfloat>) gd_read<bfloat>;
template [[host_name("grouped_delta_write_f32")]] kernel decltype(gd_write<float>) gd_write<float>;
template [[host_name("grouped_delta_write_bf16")]] kernel decltype(gd_write<bfloat>) gd_write<bfloat>;
template [[host_name("grouped_delta_ple_f32")]] kernel decltype(gd_ple<float>) gd_ple<float>;
template [[host_name("grouped_delta_ple_bf16")]] kernel decltype(gd_ple<bfloat>) gd_ple<bfloat>;
template [[host_name("grouped_delta_conv_f32")]] kernel decltype(gd_conv<float>) gd_conv<float>;
template [[host_name("grouped_delta_conv_bf16")]] kernel decltype(gd_conv<bfloat>) gd_conv<bfloat>;
template [[host_name("grouped_delta_ple_add_bf16")]] kernel decltype(gd_conv<bfloat,true>) gd_conv<bfloat,true>;
template [[host_name("grouped_delta_gates_f32")]] kernel decltype(gd_gates<float>) gd_gates<float>;
template [[host_name("grouped_delta_gates_bf16")]] kernel decltype(gd_gates<bfloat>) gd_gates<bfloat>;
template [[host_name("grouped_delta_scan_f32")]] kernel decltype(gd_scan<float>) gd_scan<float>;
template [[host_name("grouped_delta_scan_bf16")]] kernel decltype(gd_scan<bfloat>) gd_scan<bfloat>;
template [[host_name("grouped_delta_scan_wide")]] kernel decltype(gd_scan<bfloat,2,true>) gd_scan<bfloat,2,true>;
template [[host_name("grouped_delta_scan_short")]] kernel decltype(gd_scan<bfloat,4,true>) gd_scan<bfloat,4,true>;
template [[host_name("grouped_delta_gate_f32")]] kernel decltype(gd_gate<float>) gd_gate<float>;
template [[host_name("grouped_delta_gate_bf16")]] kernel decltype(gd_gate<bfloat>) gd_gate<bfloat>;

// Normalize the rounded stream value; both raw and normalized planes stay live.
kernel void grouped_delta_write_norm_bf16(constant GroupedDeltaParams &p [[buffer(0)]],
    device const bfloat *x [[buffer(1)]], device const bfloat *coeff [[buffer(2)]],
    device const bfloat *y [[buffer(3)]], device bfloat *out [[buffer(4)]],
    device const bfloat *w [[buffer(5)]], device bfloat *norm [[buffer(6)]],
    uint2 g [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    if (g.y >= p.rows || g.x >= 4) return;
    uint origin = (g.y*4+g.x)*2048+tid;
    if (!gd_active(p,g.y)) {
        for (uint j=0; j<8; ++j) out[origin+j*256] = norm[origin+j*256] = 0.0bf;
        return;
    }
    float scale = float(coeff[g.y*4+g.x]);
    float values[8], sum = 0;
    #pragma unroll
    for (uint j=0; j<8; ++j) {
        float branch = float(bfloat(float(y[g.y*2048+tid+j*256])*scale));
        bfloat v = bfloat(float(x[origin+j*256])+branch);
        out[origin+j*256] = v;
        values[j] = float(v);
        sum += values[j]*values[j];
    }
    threadgroup float scratch[8];
    float inv = rsqrt(gd_sum(sum,scratch,tid)/2048.0f+1e-6f);
    #pragma unroll
    for (uint j=0; j<8; ++j)
        norm[origin+j*256] = bfloat(values[j]*inv*(1.0f+float(w[g.x*2048+tid+j*256])));
}

