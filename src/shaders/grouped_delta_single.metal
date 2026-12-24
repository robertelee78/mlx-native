// Preserve the K=32 MPP accumulation sequence, but write rounded BF16
// directly into the next consumer. All projections are N by K, untransposed.
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

static inline void project(device bfloat *w, device bfloat *x, device bfloat *out,
                           int col, int n, int k, int rows = 1) {
    auto a = tensor(x, dextents<int,2>(k,rows), array<int,2>({1,k}));
    auto b = tensor(w, dextents<int,2>(k,n), array<int,2>({1,k}));
    matmul2d<matmul2d_descriptor(16,16,32,false,true,true,
        matmul2d_descriptor::mode::multiply_accumulate),execution_simdgroups<1>> op;
    auto sum = op.template get_destination_cooperative_tensor<decltype(a),decltype(b),float>();
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < sum.get_capacity(); ++i) sum[i] = 0.0f;
    for (int base = 0; base < k; base += 32) {
        auto left = a.slice(base,0);
        auto right = b.slice(base,col);
        op.run(left,right,sum);
    }
    for (short i = 0; i < sum.get_capacity(); i++) {
        if (!sum.is_valid_element(i)) continue;
        auto ij = sum.get_multidimensional_index(i);
        if (ij[1] < rows && col + ij[0] < n) out[ij[1]*n + col + ij[0]] = bfloat(sum[i]);
    }
}

kernel void grouped_delta_single_project(constant uint2 &nk [[buffer(0)]],
    device bfloat *w [[buffer(1)]], device bfloat *x [[buffer(2)]],
    device bfloat *out [[buffer(3)]], uint group [[threadgroup_position_in_grid]]) {
    project(w, x, out, group * 16, nk.x, nk.y);
}

// No row padding on a short final tile. Only the row origin changes;
// reduction over K and BF16 projection rounding match single-row decode.
kernel void grouped_delta_rows_project(constant uint4 &dims [[buffer(0)]],
    device bfloat *w [[buffer(1)]], device bfloat *x [[buffer(2)]],
    device bfloat *out [[buffer(3)]], uint2 group [[threadgroup_position_in_grid]]) {
    uint first = group.y * 16;
    project(w, x + first*dims.y, out + first*dims.x, group.x*16,
            dims.x, dims.y, min(16u, dims.z-first));
}

// Select on rounded F32 softmax probabilities, not raw logits. One SIMD
// group owns the row. Both sums are in the same order as the host. The
// caller must validate IDs and rounded masses before publishing this step.
kernel void grouped_delta_single_route(device const bfloat *logits [[buffer(0)]],
    device uint *ids [[buffer(1)]], device bfloat *weights [[buffer(2)]],
    device uint *order [[buffer(3)]], ushort lane [[thread_index_in_simdgroup]]) {
    float v[8];
    float hi = -INFINITY;
    bool bad = false;
    for (ushort i = 0; i < 8; i++) {
        v[i] = float(logits[32*i+lane]);
        bad |= isnan(v[i]) || v[i] == INFINITY;
        hi = max(hi,v[i]);
    }
    hi = simd_max(hi);
    if (simd_any(bad) || hi == -INFINITY) {
        if (lane < 8) { ids[lane] = 0; order[lane] = lane; weights[lane] = bfloat(NAN); }
        return;
    }
    threadgroup float mass[256];
    for (ushort i = 0; i < 8; i++) {
        v[i] = precise::exp(v[i]-hi);
        mass[32*i+lane] = v[i];
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    float total = 0;
    for (ushort i = 0; i < 256; i++) total += mass[i];
    float inv = 1.0f / total;
    for (ushort i = 0; i < 8; i++) v[i] *= inv;
    uint id[8]; float p[8], sum = 0;
    for (ushort rank = 0; rank < 8; rank++) {
        float best = -1; uint index = 256;
        for (ushort i = 0; i < 8; i++) {
            if (v[i] > best) { best = v[i]; index = 32*i+lane; }
        }
        p[rank] = simd_max(best);
        id[rank] = simd_min(best == p[rank] ? index : 256u);
        for (ushort i = 0; i < 8; i++) if (32u*i+lane == id[rank]) v[i] = -1;
        sum += p[rank];
    }
    if (lane < 8) {
        uint sorted = 0;
        for (ushort i = 0; i < 8; i++) sorted += uint(id[i] < id[lane]);
        order[sorted] = lane;
        ids[lane] = id[lane];
        weights[lane] = bfloat(p[lane]/sum);
    }
}

// The tables contain all BF16 bit patterns with the host's exact SiLU and
// sigmoid rounding. Gate/up are separate for shared and interleaved for MoE.
kernel void grouped_delta_single_swiglu(device const ushort *g [[buffer(0)]],
    device const bfloat *u [[buffer(1)]], device const bfloat *silu [[buffer(2)]],
    device bfloat *out [[buffer(3)]], uint2 pos [[thread_position_in_grid]]) {
    uint i = pos.y*1024 + pos.x;
    out[pos.y*512+pos.x] = bfloat(float(silu[g[i]])*float(u[i]));
}

// The second half of each projected Q head gates that same attention head.
// Index the host-rounded table by the complete BF16 code, not by its value.
kernel void grouped_delta_single_attention_gate(device const bfloat *attended [[buffer(0)]],
    device const ushort *q_gate [[buffer(1)]], device const bfloat *sigmoid [[buffer(2)]],
    device bfloat *out [[buffer(3)]], uint2 p [[thread_position_in_grid]]) {
    uint i = 256*p.y+p.x;
    out[i] = bfloat(float(attended[i])*float(sigmoid[q_gate[512*p.y+256+p.x]]));
}

// CPU-supplied, validated tile descriptors and permutations are copied into
// command storage. Compact rows avoid per-expert padding and tail clearing.
kernel void grouped_delta_packed_gather(device const bfloat *x [[buffer(0)]],
    constant ushort *tokens [[buffer(1)]], device bfloat *packed [[buffer(2)]],
    uint2 p [[thread_position_in_grid]]) {
    packed[p.y*2048+p.x] = x[uint(tokens[p.y])*2048+p.x];
}

kernel void grouped_delta_packed_sum(device const bfloat *down [[buffer(0)]],
    constant ushort *order [[buffer(1)]], constant bfloat *weights [[buffer(2)]],
    device bfloat *out [[buffer(3)]], uint2 p [[thread_position_in_grid]]) {
    bfloat value = 0.0bf;
    for (uint j = p.y*8; j < p.y*8+8; ++j) {
        bfloat weighted = bfloat(float(weights[j])*float(down[uint(order[j])*2048+p.x]));
        value = bfloat(float(value)+float(weighted));
    }
    out[p.y*2048+p.x] = value;
}

kernel void grouped_delta_rows_shared_sum(device const bfloat *shared [[buffer(0)]],
    device const ushort *gate [[buffer(1)]],device const bfloat *sigmoid [[buffer(2)]],
    device bfloat *routed [[buffer(3)]],uint2 pos [[thread_position_in_grid]]) {
    uint i=pos.y*2048+pos.x;
    bfloat contribution=bfloat(float(sigmoid[gate[pos.y]])*float(shared[i]));
    routed[i]=bfloat(float(routed[i])+float(contribution));
}

// Same K=32 multiply-accumulate order as project. Only the weight address
// changes: [tile of sixteen outputs, K strip, output in tile, 64 values].
static inline void panel_product(device bfloat *w,device bfloat *x,device bfloat *out,
                                 uint tile,int n,int k,int rows) {
    auto a=tensor(x,dextents<int,2>(k,rows),array<int,2>({1,k}));
    auto b=tensor(w+tile*(16*k),dextents<int,2>(64,k/4),array<int,2>({1,64}));
    matmul2d<matmul2d_descriptor(16,16,32,false,true,true,
        matmul2d_descriptor::mode::multiply_accumulate),execution_simdgroups<1>> op;
    auto sum=op.template get_destination_cooperative_tensor<decltype(a),decltype(b),float>();
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < sum.get_capacity(); ++i) sum[i] = 0.0f;
    for(int base=0;base<k;base+=32){
        auto left=a.slice(base,0);
        auto right=b.slice(base%64,(base/64)*16);
        op.run(left,right,sum);
    }
    for(short i=0;i<sum.get_capacity();++i){
        if(!sum.is_valid_element(i))continue;
        auto ij=sum.get_multidimensional_index(i);
        if(ij[1]<rows)out[ij[1]*n+tile*16+ij[0]]=bfloat(sum[i]);
    }
}

kernel void grouped_delta_panel_project(constant uint4 &dims [[buffer(0)]],
    device bfloat *w [[buffer(1)]], device bfloat *x [[buffer(2)]], device bfloat *out [[buffer(3)]],
    uint2 group [[threadgroup_position_in_grid]]) {
    uint first=16*group.y;
    panel_product(w,x+first*dims.y,out+first*dims.x,group.x,dims.x,dims.y,min(16u,dims.z-first));
}

static inline void panel_expert(device bfloat *w,device bfloat *x,device bfloat *out,
                                uint tile,uint expert,uint first,uint count,bool down) {
    if(expert>=256)return;
    if(down)panel_product(w+expert*2048*512,x+first*512,out+first*2048,tile,2048,512,count);
    else panel_product(w+expert*1024*2048,x+first*2048,out+first*1024,tile,1024,2048,count);
}

kernel void grouped_delta_panel_rows(device bfloat *w [[buffer(0)]],device bfloat *x [[buffer(1)]],
    constant ushort4 *tiles [[buffer(2)]],device bfloat *out [[buffer(3)]],constant bool &down [[buffer(4)]],
    uint2 group [[threadgroup_position_in_grid]]) {
    ushort4 tile=tiles[group.y];
    panel_expert(w,x,out,group.x,tile.x,tile.y,tile.z,down);
}

template<int Depth,bool Packed,bool Broadcast=false,int Fixed=0,bool Scalar=false>
inline void ahead_product(device bfloat *w,device bfloat *x,device bfloat *dst,int runtime_k,uint group){
    const int k=Fixed?Fixed:runtime_k;
    int span=Packed?64:k;
    // With only one live row, broadcast the same BF16 bytes. Never read
    // padding; only row zero is stored. K32 accumulation order is unchanged.
    auto a=tensor(x,dextents<int,2>(k,Broadcast?16:1),array<int,2>({1,Broadcast?0:k}));
    // The joined shared scale has one physical weight row, not a padded
    // panel. Repeat that row by stride, and commit exactly one element.
    auto b=tensor(w+group*(16*k),dextents<int,2>(span,16*(k/span)),array<int,2>({1,Scalar?0:span}));
    matmul2d<matmul2d_descriptor(16,16,32,false,true,true,
        matmul2d_descriptor::mode::multiply_accumulate),execution_simdgroups<1>> op;
    auto sum=op.template get_destination_cooperative_tensor<decltype(a),decltype(b),float>();
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < sum.get_capacity(); ++i) sum[i] = 0.0f;
    for(int base=0;base<k;base+=32*Depth){
        // Cooperative storage is opaque; Metal cannot form an array of it.
        auto load=[&](int j){
            auto strip=op.template get_right_input_cooperative_tensor<bfloat,bfloat,float>();
            auto tile=b.slice<32,16>(Packed?j%64:j,Packed?16*(j/64):0);
            strip.load(tile);
            return strip;
        };
        auto accumulate=[&](int j,thread auto &right){
            auto left=a.slice(j,0);
            op.run(left,right,sum);
        };
        auto r0=load(base);
        if constexpr(Depth==1) {
            accumulate(base,r0);
        } else {
            auto r1=load(base+32);
            if constexpr(Depth==2) {
                accumulate(base,r0);
                accumulate(base+32,r1);
            } else {
                auto r2=load(base+64);
                auto r3=load(base+96);
                accumulate(base,r0);
                accumulate(base+32,r1);
                accumulate(base+64,r2);
                accumulate(base+96,r3);
            }
        }
    }
    for(short i=0;i<sum.get_capacity();++i){
        if(!sum.is_valid_element(i))continue;
        auto ij=sum.get_multidimensional_index(i);
        if(!ij[1] && (!Scalar || !ij[0]))dst[group*16+ij[0]]=bfloat(sum[i]);
    }
}

kernel void grouped_delta_projection_ahead(constant uint4 &dims [[buffer(0)]],
    device bfloat *w [[buffer(1)]],device bfloat *x [[buffer(2)]],device bfloat *out [[buffer(3)]],
    uint group [[threadgroup_position_in_grid]]) {
    ahead_product<2,true>(w,x,out,dims.y,group);
}

template<int Depth>
kernel void broadcast_tiles(constant uint4 &dims [[buffer(0)]],
    device bfloat *w [[buffer(1)]],device bfloat *x [[buffer(2)]],device bfloat *out [[buffer(3)]],
    uint group [[threadgroup_position_in_grid]]) {
    #define PROJECT(K) if(dims.w)ahead_product<Depth,true,true,K>(w,x,out,K,group);else ahead_product<Depth,false,true,K>(w,x,out,K,group)
    switch(dims.y){
        case 512:{PROJECT(512);break;}
        case 2048:{PROJECT(2048);break;}
        case 4096:{PROJECT(4096);break;}
    }
    #undef PROJECT
}
template [[host_name("grouped_delta_broadcast")]] kernel decltype(broadcast_tiles<2>) broadcast_tiles<2>;
template [[host_name("grouped_delta_broadcast_four")]] kernel decltype(broadcast_tiles<4>) broadcast_tiles<4>;

kernel void grouped_delta_scale_four(device bfloat *x [[buffer(0)]],
    device bfloat *router [[buffer(1)]], device bfloat *gate [[buffer(2)]],
    device bfloat *up [[buffer(3)]], device bfloat *scale [[buffer(4)]],
    device bfloat *logits [[buffer(5)]], device bfloat *g [[buffer(6)]],
    device bfloat *u [[buffer(7)]], device bfloat *s [[buffer(8)]],
    uint t [[threadgroup_position_in_grid]]) {
    if(t<16)ahead_product<4,false,true,2048>(router,x,logits,2048,t);
    else if(t<48)ahead_product<4,false,true,2048>(gate,x,g,2048,t-16);
    else if(t<80)ahead_product<4,false,true,2048>(up,x,u,2048,t-48);
    else ahead_product<2,false,true,2048,true>(scale,x,s,2048,0);
}
// A short expert range may end at the allocation boundary. Back up the
// load (not the output) at most 15 rows, and commit only rows belonging
// to this expert. Neighboring input rows are read-only and have no weight
// in any retained output. Dispatch only with at least 16 packed inputs.
template<int K,int N>
inline void full_input_tile(device bfloat *w,device bfloat *x,device bfloat *out,
                            uint col,uint first,uint count,uint total){
    uint start=min(first,total-16u);
    auto a=tensor(x+start*K,dextents<int,2>(K,16),array<int,2>({1,K}));
    auto b=tensor(w+col*(16*K),dextents<int,2>(64,K/4),array<int,2>({1,64}));
    matmul2d<matmul2d_descriptor(16,16,32,false,true,true,
        matmul2d_descriptor::mode::multiply_accumulate),execution_simdgroups<1>> op;
    auto sum=op.template get_destination_cooperative_tensor<decltype(a),decltype(b),float>();
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < sum.get_capacity(); ++i) sum[i] = 0.0f;
    for(int base=0;base<K;base+=32){
        auto left=a.slice<32,16>(base,0);
        auto right=b.slice<32,16>(base%64,(base/64)*16);
        op.run(left,right,sum);
    }
    for(short i=0;i<sum.get_capacity();++i){
        if(!sum.is_valid_element(i))continue;
        auto ij=sum.get_multidimensional_index(i);
        uint row=start+ij[1];
        if(row>=first && row<first+count)out[row*N+col*16+ij[0]]=bfloat(sum[i]);
    }
}

kernel void grouped_delta_panel_full(device bfloat *w [[buffer(0)]],device bfloat *x [[buffer(1)]],
    constant ushort4 *tiles [[buffer(2)]],device bfloat *out [[buffer(3)]],constant bool &down [[buffer(4)]],
    uint2 group [[threadgroup_position_in_grid]]) {
    ushort4 tile=tiles[group.y];uint expert=tile.x;
    if(down)full_input_tile<512,2048>(w+expert*2048*512,x,out,group.x,tile.y,tile.z,tile.w);
    else full_input_tile<2048,1024>(w+expert*1024*2048,x,out,group.x,tile.y,tile.z,tile.w);
}

// One 16-column output tile per group. All eight ranked expert products
// have independent K32 chains. Publish their weighted BF16 contributions
// in ascending expert order, retaining each rounding in the original sum.
kernel void grouped_delta_fused_writer(
    device bfloat *bank [[buffer(0)]], device bfloat *x [[buffer(1)]],
    device const uint *ids [[buffer(2)]], device const uint *order [[buffer(3)]],
    device const bfloat *weights [[buffer(4)]], device const bfloat *shared [[buffer(5)]],
    device const ushort *gate [[buffer(6)]], device const bfloat *sigmoid [[buffer(7)]],
    device bfloat *out [[buffer(8)]], uint tile [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup bfloat weighted[8*16];
    uint rank=order[sg];
    uint e=rank<8 ? ids[rank] : 256;
    if(e<256){
        auto a=tensor(x+rank*512,dextents<int,2>(512,1),array<int,2>({1,512}));
        auto b=tensor(bank+(e*2048+tile*16)*512,dextents<int,2>(64,128),array<int,2>({1,64}));
        matmul2d<matmul2d_descriptor(16,16,32,false,true,true,
            matmul2d_descriptor::mode::multiply_accumulate),execution_simdgroups<1>> op;
        auto sum=op.template get_destination_cooperative_tensor<decltype(a),decltype(b),float>();
        #pragma clang loop unroll(full)
        for (ushort i = 0; i < sum.get_capacity(); ++i) sum[i] = 0.0f;
        for(int base=0;base<512;base+=128){
            auto load=[&](int j){
                auto strip=op.template get_right_input_cooperative_tensor<bfloat,bfloat,float>();
                auto sub=b.slice<32,16>(j%64,16*(j/64));
                strip.load(sub);
                return strip;
            };
            auto apply=[&](int j,thread auto &right){
                auto left=a.slice(j,0);
                op.run(left,right,sum);
            };
            auto r0=load(base),r1=load(base+32),r2=load(base+64),r3=load(base+96);
            apply(base,r0); apply(base+32,r1); apply(base+64,r2); apply(base+96,r3);
        }
        for(short i=0;i<sum.get_capacity();++i){
            if(!sum.is_valid_element(i))continue;
            auto ij=sum.get_multidimensional_index(i);
            if(!ij[1])weighted[sg*16+ij[0]]=bfloat(float(weights[rank])*float(bfloat(sum[i])));
        }
    }else if((tid%32)<16){
        weighted[sg*16+tid%32]=bfloat(NAN);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(tid<16){
        bfloat r=0.0bf;
        for(uint j=0;j<8;++j)r=bfloat(float(r)+float(weighted[j*16+tid]));
        uint i=tile*16+tid;
        out[i]=bfloat(float(r)+float(bfloat(float(sigmoid[gate[0]])*float(shared[i]))));
    }
}

// Input chunks always cover complete 16-channel BF16 tiles. Each thread
// copies four raw words; no arithmetic or rounding of model weights.
kernel void grouped_delta_pack_panels(device const ushort4 *src [[buffer(0)]], device ushort4 *dst [[buffer(1)]],
                         constant uint2 &dims [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    uint col=i/dims.x,k=i%dims.x;
    dst[(col/16)*16*dims.x+(k/dims.y)*16*dims.y+(col%16)*dims.y+k%dims.y]=src[i];
}
