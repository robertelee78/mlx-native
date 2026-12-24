// Lossless, device-local BF16 operand tiles. Both packing and consumption
// use the compiler's own MPP lane layout. Never serialize this representation.
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;
using Product = matmul2d<matmul2d_descriptor(16,16,32,false,true,true,
    matmul2d_descriptor::mode::multiply_accumulate),execution_simdgroups<1>>;

inline auto load_panel(device bfloat *panel,uint tile) {
    Product op;
    auto b=tensor(panel+(tile/2)*1024,dextents<int,2>(64,16),array<int,2>({1,64}));
    auto right=op.template get_right_input_cooperative_tensor<bfloat,bfloat,float>();
    right.load(b.slice<32,16>((tile%2)*32,0));
    return right;
}

kernel void grouped_delta_exact_census(device bfloat *panel [[buffer(0)]],device uint *tags [[buffer(1)]],
                        uint tile [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]]) {
    auto right=load_panel(panel,tile);
    uint lo=255,hi=0,valid=0;
    #pragma clang loop unroll(full)
    for(ushort i=0;i<right.get_capacity();i++) {
        if(!right.is_valid_element(i))continue;
        uint e=(as_type<ushort>(right[i])>>7)&255;
        lo=min(lo,e);hi=max(hi,e);valid++;
    }
    lo=simd_min(lo);hi=simd_max(hi);valid=simd_min(valid);
    if(!lane)tags[tile]=(right.get_capacity()<<24)|(valid<<16)|(hi<<8)|lo;
}

// Each lane has two groups of eight words. Keep 11 bits + sign of A, put
// B's four remaining bits into A's vacated exponent bits and append 8 bytes.
inline void encode(device uint4 *p,uint lane,uint base,thread ushort *w) {
    uint4 v=0;uint2 low=0;
    #pragma clang loop unroll(full)
    for(ushort i=0;i<8;i++) {
        ushort a=w[i]-(base<<7),b=w[i+8]-(base<<7);
        v[i/2]|=uint(a|((b&0x700)<<3)|((b&0x8000)>>1))<<(16*(i%2));
        low[i/4]|=uint(uchar(b))<<(8*(i%4));
    }
    p[lane]=v;
    ((device uint2 *)(p+32))[lane]=low;
}

inline auto restore(device const uint4 *body,uint lane,uint tag) {
    Product op;
    auto right=op.template get_right_input_cooperative_tensor<bfloat,bfloat,float>();
    uint base=tag>>24;
    device const uint4 *p=body+8*(tag&0xffffff);
    auto a=p[lane];
    if(!base) {
        auto b=p[32+lane];
        #pragma clang loop unroll(full)
        for(ushort i=0;i<8;i++) {
            right[i]=as_type<bfloat>(ushort(a[i/2]>>(16*(i%2))));
            right[i+8]=as_type<bfloat>(ushort(b[i/2]>>(16*(i%2))));
        }
    } else {
        auto b=((device const uint2 *)(p+32))[lane];
        #pragma clang loop unroll(full)
        for(ushort i=0;i<8;i++) {
            ushort v=ushort(a[i/2]>>(16*(i%2)));
            ushort low=uchar(b[i/4]>>(8*(i%4)));
            right[i]=as_type<bfloat>(ushort((v&0x87ff)+(base<<7)));
            right[i+8]=as_type<bfloat>(ushort((low|((v&0x3800)>>3)|((v&0x4000)<<1))+(base<<7)));
        }
    }
    return right;
}

kernel void grouped_delta_exact_store(device bfloat *panel [[buffer(0)]],device const uint *tags [[buffer(1)]],
    device uint4 *body [[buffer(2)]],
    uint tile [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]]) {
    auto right=load_panel(panel,tile);
    ushort w[16];
    #pragma clang loop unroll(full)
    for(ushort i=0;i<16;i++) w[i]=as_type<ushort>(right[i]);
    uint4 a,b;
    #pragma clang loop unroll(full)
    for(ushort i=0;i<4;i++) {
        a[i]=uint(w[2*i])|(uint(w[2*i+1])<<16);
        b[i]=uint(w[2*i+8])|(uint(w[2*i+9])<<16);
    }
    uint tag=tags[tile];device uint4 *p=body+8*(tag&0xffffff);
    if(tag>>24)encode(p,lane,tag>>24,w);
    else {p[lane]=a;p[32+lane]=b;}
}

kernel void grouped_delta_exact_check(device bfloat *panel [[buffer(0)]],device const uint *tags [[buffer(1)]],
    device const uint4 *body [[buffer(2)]],device uint *diff [[buffer(3)]],
    uint tile [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]]) {
    auto raw=load_panel(panel,tile),packed=restore(body,lane,tags[tile]);
    uint n=0;
    #pragma clang loop unroll(full)
    for(ushort i=0;i<16;i++) {
        n+=as_type<ushort>(raw[i])!=as_type<ushort>(packed[i]);
    }
    n=simd_sum(n);if(!lane)diff[tile]=n;
}

// Decode and all prefill widths consume the same checked device-local tiles.
// The last grid row can have fewer than 16 real inputs. Do not read padding.
inline void project_tile(device const uint *tags,device const uint4 *body,device bfloat *x,
    device bfloat *out,uint group,uint lane,int rows,uint width) {
    Product op;
    auto a=tensor(x,dextents<int,2>(2048,rows),array<int,2>({1,2048}));
    auto sum=op.template get_destination_cooperative_tensor<decltype(a),decltype(a),float>();
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < sum.get_capacity(); ++i) sum[i] = 0.0f;
    for(uint j=0;j<64;j+=2) {
        uint t=group*64+j;
        auto r0=restore(body,lane,tags[t]);
        auto r1=restore(body,lane,tags[t+1]);
        auto x0=a.slice(j*32,0);op.run(x0,r0,sum);
        auto x1=a.slice((j+1)*32,0);op.run(x1,r1,sum);
    }
    for(short i=0;i<sum.get_capacity();++i) {
        if(!sum.is_valid_element(i))continue;
        auto ij=sum.get_multidimensional_index(i);
        if(ij[1]<rows)out[ij[1]*width+group*16+ij[0]]=bfloat(sum[i]);
    }
}
kernel void grouped_delta_exact_project(device const uint *tags [[buffer(0)]],device const uint4 *body [[buffer(1)]],
    device bfloat *x [[buffer(2)]],device bfloat *out [[buffer(3)]],
    uint group [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]]) {
    project_tile(tags,body,x,out,group,lane,1,16);
}

kernel void grouped_delta_exact_rows(device const uint *tags [[buffer(0)]],device const uint4 *body [[buffer(1)]],
    device bfloat *x [[buffer(2)]],device bfloat *out [[buffer(3)]],constant uint2 &dims [[buffer(4)]],
    uint2 group [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]]) {
    uint first=group.y*16;
    project_tile(tags,body,x+first*2048,out+first*dims.x,group.x,lane,min(16u,dims.y-first),dims.x);
}

// The same gate/up bank serves one-row routing, packed prefill and replay.
// The host packing schedule bounds every real row; never address a pad row.
kernel void grouped_delta_exact_gate_rows(device const uint *tags [[buffer(0)]],device const uint4 *body [[buffer(1)]],
    device bfloat *x [[buffer(2)]],device bfloat *out [[buffer(3)]],constant ushort4 *tiles [[buffer(4)]],
    uint2 group [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]]) {
    ushort4 tile=tiles[group.y];
    project_tile(tags+tile.x*4096,body,x+tile.y*2048,out+tile.y*1024,group.x,lane,tile.z,1024);
}

kernel void grouped_delta_exact_gate_split(device const uint4 *body [[buffer(0)]], device bfloat *x [[buffer(1)]],
    device const uint *ids [[buffer(2)]], device bfloat *output [[buffer(3)]],
    device const bfloat *silu [[buffer(4)]], device const uint *tags [[buffer(5)]],
    uint2 group [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint tid [[thread_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]]) {
    uint expert=ids[group.y];
    if(expert>=256)return;
    uint base=(expert*64+sg*32+group.x)*64;
    Product op;
    auto a=tensor(x,dextents<int,2>(2048,1),array<int,2>({1,2048}));
    auto g=op.template get_destination_cooperative_tensor<decltype(a),decltype(a),float>();
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < g.get_capacity(); ++i) g[i] = 0.0f;
    for(uint j=0;j<64;j+=2) {
        auto r0=restore(body,lane,tags[base+j]);
        auto r1=restore(body,lane,tags[base+j+1]);
        auto x0=a.slice(j*32,0);op.run(x0,r0,g);
        auto x1=a.slice((j+1)*32,0);op.run(x1,r1,g);
    }
    threadgroup bfloat pair[32];
    for(short i=0;i<g.get_capacity();++i){
        if(!g.is_valid_element(i))continue;
        auto ij=g.get_multidimensional_index(i);
        if(!ij[1])pair[16*sg+ij[0]]=bfloat(g[i]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(tid<16)output[group.y*512+group.x*16+tid]=bfloat(float(silu[as_type<ushort>(pair[tid])])*float(pair[16+tid]));
}
