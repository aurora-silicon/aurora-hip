#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Build wave32 BDA GEMMs. glslc understands KHR matrices but lacks FP8
syntax. Compile against byte storage, then specialize just the A/B fragment
component types in SPIR-V. No assembler or new build dependency is needed.
"""
import argparse
from pathlib import Path
import struct
import subprocess

SOURCE = r'''#version 460
#extension GL_EXT_control_flow_attributes : require
#extension GL_KHR_cooperative_matrix : require
#extension GL_KHR_memory_scope_semantics : require
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int8 : require
#extension GL_EXT_shader_8bit_storage : require
#extension GL_EXT_buffer_reference : require
#pragma use_vulkan_memory_model
layout(local_size_x=THREADS) in;
layout(buffer_reference, std430, buffer_reference_align=16) readonly buffer Bytes { uint8_t data[]; };
layout(buffer_reference, std430, buffer_reference_align=4) readonly buffer Scales { float data[]; };
layout(buffer_reference, std430, buffer_reference_align=4) buffer Floats { float data[]; };
layout(buffer_reference, std430, buffer_reference_align=4) buffer Packed { uint data[]; };
layout(push_constant) uniform Params {
    uint64_t a,b,c,sa,sb,bias;
    uint m,n,k,ldc,ldb,kind;
    float alpha,beta;
    int bs;
};
#define MA coopmat<float16_t, gl_ScopeSubgroup,16,16,gl_MatrixUseA>
#define MB coopmat<float16_t, gl_ScopeSubgroup,16,16,gl_MatrixUseB>
#define MC coopmat<float, gl_ScopeSubgroup,16,16,gl_MatrixUseAccumulator>
#define ROW gl_CooperativeMatrixLayoutRowMajor
#define COL gl_CooperativeMatrixLayoutColumnMajor
#define COUNT (RM*RN)

#if !DIRECT
// Only the epilogue needs a portable mapping between fragment elements
// and lanes. Reuse one 16x16 scratch tile per wave for every accumulator.
shared float tile[THREADS*8];
uint bf(float x) {
    uint u=floatBitsToUint(x);
    if ((u & 0x7fffffffu)>0x7f800000u) return (u>>16)|64u;
    return (u+32767u+((u>>16)&1u))>>16;
}
vec2 readPair(uint64_t addr) {
    if (kind==0) return vec2(Floats(addr).data[0],Floats(addr).data[1]);
    uint x=Packed(addr).data[0];
    if (kind==1) return unpackHalf2x16(x);
    return uintBitsToFloat(uvec2(x<<16,x&0xffff0000u));
}
void writePair(uint64_t addr, vec2 x) {
    if (kind==0) {
        Floats(addr).data[0]=x.x;
        Floats(addr).data[1]=x.y;
    } else {
        Packed(addr).data[0]=kind==1 ? packHalf2x16(x) : bf(x.x)|(bf(x.y)<<16);
    }
}
#endif

void main() {
    uint tilesM=gl_NumWorkGroups.x, tilesN=gl_NumWorkGroups.y;
    uint lin=gl_WorkGroupID.y*tilesM+gl_WorkGroupID.x;
    uint first=(lin/(8*tilesM))*8, rem=lin-first*tilesM;
    uint width=min(8u,tilesN-first);
    uint sg=gl_SubgroupID;
    uint row=((rem/width)*SG+sg%SG)*RM*16;
    uint col=((first+rem%width)*SG+sg/SG)*RN*16;
    uint lane=gl_SubgroupInvocationID;
#if BLOCK
    vec2 total[COUNT*4];
    [[unroll]] for (int i=0;i<COUNT*4;++i) total[i]=vec2(0.0);
    uint step=bs==128 ? 128 : k;
    for (uint start=0;start<k;start+=step) {
        uint end=min(k,start+step);
#else
    {
        uint start=0, end=k;
#endif
#if !BLOCK
        float factor=alpha;
        if (bs<0) factor*=Scales(sa).data[0]*Scales(sb).data[0];
#endif
        MC acc[COUNT];
        [[unroll]] for (int i=0;i<COUNT;++i) acc[i]=MC(0.0);
        MA x[RM], nextX[RM];
        MB y[RN], nextY[RN];
        @FIRST@
        for (uint p=start+16;p<end;p+=16) {
            @NEXT@
            [[unroll]] for (int i=0;i<RM;++i)
                [[unroll]] for (int j=0;j<RN;++j)
                    acc[i*RN+j]=coopMatMulAdd(x[i],y[j],acc[i*RN+j]);
            [[unroll]] for (int i=0;i<RM;++i) x[i]=nextX[i];
            [[unroll]] for (int j=0;j<RN;++j) y[j]=nextY[j];
        }
        [[unroll]] for (int i=0;i<RM;++i)
            [[unroll]] for (int j=0;j<RN;++j)
                acc[i*RN+j]=coopMatMulAdd(x[i],y[j],acc[i*RN+j]);
        [[unroll]] for (int idx=0;idx<COUNT;++idx) {
            uint r=row+(idx/RN)*16, t=col+(idx%RN)*16;
#if DIRECT
            uint64_t addr=c+4*(uint64_t(r)*ldc+t);
            MC v=acc[idx]*factor;
            if (beta!=0.0) {
                MC old;
                coopMatLoad(old,Floats(addr).data,0,ldc,ROW);
                v+=old*beta;
            }
            coopMatStore(v,Floats(addr).data,0,ldc,ROW);
#else
            uint base=sg*256;
            coopMatStore(acc[idx],tile,base,16,ROW);
            subgroupBarrier();
            [[unroll]] for (int q=0;q<4;++q) {
                uint off=lane*2+q*64;
                uint mr=r+off/16, nc=t+off%16;
                vec2 v=vec2(tile[base+off],tile[base+off+1]);
#if BLOCK
                uint groups=bs==128 ? (k+127)/128 : 1;
                uint64_t ai=uint64_t(mr)*groups+start/128, bi=uint64_t(nc)*groups+start/128;
                if (bs<0) { ai=0; bi=0; groups=0; }
                float ax=Scales(sa+ai*4).data[0];
                vec2 bx=vec2(Scales(sb+bi*4).data[0], Scales(sb+(bi+groups)*4).data[0]);
                total[idx*4+q]+=v*(ax*bx);
#else
                uint64_t addr=c+2*(uint64_t(mr)*ldc+nc);
                v*=factor;
                if (beta!=0.0) v+=beta*readPair(addr);
                writePair(addr,v);
#endif
            }
            subgroupBarrier();
#endif
        }
    }
#if BLOCK
    uint bytes=kind==0 ? 4 : 2;
    [[unroll]] for (int idx=0;idx<COUNT;++idx)
        [[unroll]] for (int q=0;q<4;++q) {
            uint off=lane*2+q*64;
            uint mr=row+(idx/RN)*16+off/16, nc=col+(idx%RN)*16+off%16;
            vec2 v=total[idx*4+q];
            if (bias!=0) v+=readPair(bias+uint64_t(nc)*bytes);
            writePair(c+(uint64_t(mr)*ldc+nc)*bytes,v);
        }
#endif
}
'''


def loads(x, y, p):
    return f'''
        [[unroll]] for (uint i=0;i<RM;++i) {{
            uint64_t r=row+i*16;
#if TA
            coopMatLoad({x}[i],Bytes(a+uint64_t({p})*m+r).data,0,m,COL);
#else
            coopMatLoad({x}[i],Bytes(a+r*k+{p}).data,0,k,ROW);
#endif
        }}
        [[unroll]] for (uint j=0;j<RN;++j) {{
            uint64_t t=col+j*16;
#if TB
            coopMatLoad({y}[j],Bytes(b+t*ldb+{p}).data,0,ldb,COL);
#else
            coopMatLoad({y}[j],Bytes(b+uint64_t({p})*ldb+t).data,0,ldb,ROW);
#endif
        }}
    '''


def words(blob):
    return list(struct.unpack(f'<{len(blob)//4}I', blob))


def specialize(blob, formats):
    code = words(blob)
    result = code[:5]
    ids, constants, uses = {}, {}, set()
    pos = 5
    capabilities = True
    replaced = False
    while pos < len(code):
        size, op = code[pos] >> 16, code[pos] & 65535
        inst = code[pos:pos+size]
        pos += size
        if op == 17:  # OpCapability
            if inst[1] == 39:  # Byte pointers need StorageBuffer8BitAccess only.
                continue
            if inst[1] == 9:  # Float16 (only used by placeholder fragments)
                replaced = True
                result.extend([0x20011, 4212, 0x20011, 4213])
            else:
                result.extend(inst)
            continue
        if capabilities:
            capabilities = False
            ext = words(b'SPV_EXT_float8\0\0')
            result.extend([(1+len(ext)) << 16 | 10, *ext])
        if op == 43:  # OpConstant
            constants[inst[2]] = inst[3]
        if op == 22 and inst[2] == 16:  # OpTypeFloat
            for fmt in sorted(set(formats)):
                ids[fmt] = result[3]
                result[3] += 1
                result.extend([0x40016, ids[fmt], 8, 4214+fmt])
            continue
        if op == 4456:  # OpTypeCooperativeMatrixKHR
            use = constants[inst[-1]]
            if use in (0, 1):
                uses.add(use)
                inst[2] = ids[formats[use]]
        result.extend(inst)
    if uses != {0, 1} or not replaced:
        raise ValueError('unexpected cooperative matrix module from glslc')
    return struct.pack(f'<{len(result)}I', *result)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('glslc')
    parser.add_argument('output', type=Path)
    parser.add_argument('--validate', action='store_true')
    args = parser.parse_args()
    source = SOURCE.replace('@FIRST@', loads('x', 'y', 'start')).replace(
        '@NEXT@', loads('nextX', 'nextY', 'p'))
    args.output.parent.mkdir(exist_ok=True, parents=True)
    entries = []
    with args.output.open('w') as out:
        print('// Generated by fp8_shaders.py\n#include <stdint.h>\n#include <stddef.h>\nnamespace aurora::fp8 {', file=out)
        for mode in ('direct', 'packed', 'block'):
            for ta, tb in [(0, 0), (0, 1), (1, 0)]:
                for rm, rn, sg in [(1, 1, 1), (2, 2, 2), (4, 2, 2)]:
                    threads = 32*sg*sg
                    shared = 0 if mode == 'direct' else threads*32
                    defines = dict(DIRECT=int(mode == 'direct'), BLOCK=int(mode == 'block'),
                                   TA=ta, TB=tb, THREADS=threads, SG=sg, RM=rm, RN=rn)
                    cmd = [args.glslc, '-O', '-fshader-stage=compute', '--target-env=vulkan1.2',
                           *(f'-D{k}={v}' for k, v in defines.items()), '-o', '-', '-']
                    blob = subprocess.check_output(cmd, input=source.encode())
                    for pair in [(0, 0), (0, 1), (1, 0), (1, 1)]:
                        data = specialize(blob, pair)
                        if args.validate:
                            for env in ('vulkan1.2', 'vulkan1.3'):
                                subprocess.run(['spirv-val', '--target-env', env, '-'],
                                               input=data, check=True)
                        name = f'code{len(entries)}'
                        print(f'static constexpr uint32_t {name}[] = {{', file=out)
                        print(','.join(map(str, words(data))), '};', file=out)
                        entries.append(f'{{{name}, sizeof({name}), {shared}, {threads}}}')
        print('struct Shader { const uint32_t* data; size_t size, shared, threads; };', file=out)
        print('static constexpr Shader shaders[3][3][3][2][2] = {', file=out)
        nested = entries
        for size in (2, 2, 3, 3):
            nested = ['{' + ', '.join(nested[i:i+size]) + '}'
                      for i in range(0, len(nested), size)]
        print(',\n'.join(nested), '};\n}', file=out)
    if args.validate:
        print(f'Validated {len(entries)} shaders for Vulkan 1.2 and 1.3')


if __name__ == '__main__':
    main()
