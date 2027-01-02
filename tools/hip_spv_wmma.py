# SPDX-License-Identifier: MIT
"""Lower gfx1100 wave32 WMMA fragments to opaque KHR cooperative matrices.

RDNA3 duplicates A rows and B columns in lanes 16..31. Accumulators are
striped by row parity, with one column per lane in each half-wave. See
https://gpuopen.com/learn/wmma_on_rdna3/ . Never index a KHR fragment
directly: the Vulkan driver owns its lane distribution.
"""

PREFIX = 'llvm.amdgcn.wmma.'
FORMS = {
    'f32.16x16x16.f16.v8f32.v16f16': ('%h', '%f'),
    'f16.16x16x16.f16.v16f16.v16f16': ('%h', '%h'),
    'f32.16x16x16.bf16.v8f32.v16i16': ('%bf', '%f'),
    'i32.16x16x16.iu8.v8i32.v4i32': ('%byte', '%u'),
}


class Wmma:
    def __init__(self, shader):
        self.shader = shader
        self.types = {}
        self.inputs = set()
        # Reserve the upper bits of the native bundle's subgroup mask for
        # the exact device shapes required by this kernel (see vk_device.cpp).
        self.required = 0
        shader.min_warp = max(shader.min_warp, 32)
        shader.subgroup_ops |= 1
        shader.decorations.append('OpDecorate %waveId BuiltIn SubgroupId')
        # A and B together, or one 32-bit accumulator, occupy 256 words.
        # Specialize to the launch dimensions, including multidimensional blocks.
        shader.declarations.extend([
            '%wmXY = OpSpecConstantOp %u IMul %sx %sy',
            '%wmThreads = OpSpecConstantOp %u IMul %wmXY %sz',
            f'%wmWords = OpSpecConstantOp %u IMul %wmThreads {shader.const(8)}',
            '%wmArray = OpTypeArray %u %wmWords',
            '%wmPtr = OpTypePointer Workgroup %wmArray',
            '%wmTile = OpVariable %wmPtr Workgroup',
        ])

    def headers(self, declarations):
        caps = ['CooperativeMatrixKHR', 'VulkanMemoryModel']
        extensions = ['SPV_KHR_cooperative_matrix']
        declarations.append('%waveId = OpVariable %sgPtr Input')
        if '%bf' in self.inputs:
            caps.extend(['BFloat16TypeKHR', 'BFloat16CooperativeMatrixKHR'])
            extensions.append('SPV_KHR_bfloat16')
            declarations.append('%bf = OpTypeFloat 16 BFloat16KHR')
        if '%byte' in self.inputs and '%byte = OpTypeInt 8 0' not in declarations:
            caps.append('Int8')
            declarations.append('%byte = OpTypeInt 8 0')
        for (component, use), name in self.types.items():
            scope, size = self.shader.const(3), self.shader.const(16)
            declarations.append(f'{name} = OpTypeCooperativeMatrixKHR {component} {scope} {size} {size} {use}')
        return (''.join(f'OpCapability {cap}\n' for cap in caps) +
                ''.join(f'OpExtension "{ext}"\n' for ext in extensions))

    def matrix(self, component, use):
        return self.types.setdefault((component, self.shader.const(use)), f'%wm{component[1:]}{use}')

    def lower(self, name, args):
        form = FORMS.get(name.removeprefix(PREFIX))
        if not form:
            raise ValueError('unsupported wave or WMMA shape: ' + name)
        inp, acc = form
        self.inputs.add(inp)
        s = self.shader
        op, const = s.op, s.const
        flags = []
        if inp == '%byte':
            signed_a, a, signed_b, b, c, clamp = args
            sa, sb, sat = map(s.constant_int, (signed_a, signed_b, clamp))
            self.required |= 1 << (19 + sa + 2 * sb + 4 * sat)
            if sa:
                flags.append('MatrixASignedComponentsKHR')
            if sb:
                flags.append('MatrixBSignedComponentsKHR')
            flags.extend(['MatrixCSignedComponentsKHR', 'MatrixResultSignedComponentsKHR'])
            if sat:
                flags.append('SaturatingAccumulationKHR')
        else:
            a, b, c = args[:3]
            # Lower FP16-accumulated WMMA through the universally supported
            # FP16->FP32 cooperative matrix shape (Borealis exposes F32 acc,
            # not F16 acc), eliminating subword pairing shuffles as a bonus.
            self.required |= 1 << (18 if inp == '%bf' else 16)
            if inp == '%h':
                s.needs_half = True
        a, b, c = map(s.value, (a, b, c))
        scope = const(3)
        base = op('IMul', op('Load', '%waveId'), const(256))
        lane = op('Load', '%laneId')
        col = op('BitwiseAnd', lane, const(15))
        parity = op('ShiftRightLogical', lane, const(4))
        low = op('ULessThan', lane, const(16), ty='%bool')

        def pointer(start, offset=0):
            index = op('IAdd', start, const(offset)) if offset else start
            return op('AccessChain', '%wmTile', index, ty='%WorkgroupWord')

        def barrier():
            # AcquireRelease | WorkgroupMemory. Every invocation in this
            # subgroup must finish reading before any can recycle storage.
            s.body.append(f'OpControlBarrier {scope} {scope} {const(0x108)}')

        def pair(x, y):
            return op('Bitcast', op('CompositeConstruct', x, y, ty='%hh'))

        def pack(values, i):
            if inp == '%byte':
                return values[i]
            x, y = values[2*i:2*i+2]
            if inp == '%h':
                return pair(x, y)
            return op('BitwiseOr', x, op('ShiftLeftLogical', y, const(16)))

        # Use the first copy of A and second copy of B. The stride is in
        # units of the pointer's pointee (uint32), including for FP16/IU8.
        stride = 4 if inp == '%byte' else 8
        start = op('IAdd', base, op('IMul', lane, const(stride)))
        for i in range(stride):
            word = op('Select', low, pack(a, i), pack(b, i))
            s.body.append(f'OpStore {pointer(start, i)} {word}')
        barrier()
        tile = pointer(base)
        ma = op('CooperativeMatrixLoadKHR', tile, const(0), const(stride), ty=self.matrix(inp, 0))
        mb = op('CooperativeMatrixLoadKHR', pointer(base, 16 * stride), const(1), const(stride),
                ty=self.matrix(inp, 1))
        barrier()

        # Column-major C: lane l owns (2*i + l/16, l%16) with pitch 16 words.
        # For half C (FP16->FP16 WMMA), widen to FP32 in the staging tile and
        # convert back to the OPSEL half after the FP32 cooperative matrix op.
        half = acc == '%h'
        mat_acc = '%f' if half else acc
        pitch = 16
        start = op('IAdd', base, op('IAdd', op('IMul', col, const(pitch)), parity))
        select = s.constant_int(args[3]) if half else 0
        for i in range(8):
            if half:
                val = op('FConvert', c[2*i + select], ty='%f')
                word = op('Bitcast', val)
            else:
                word = op('Bitcast', c[i]) if acc == '%f' else c[i]
            s.body.append(f'OpStore {pointer(start, 2*i)} {word}')
        barrier()
        ty = self.matrix(mat_acc, 2)
        mc = op('CooperativeMatrixLoadKHR', tile, const(1), const(pitch), ty=ty)
        md = op('CooperativeMatrixMulAddKHR', ma, mb, mc, *(['|'.join(flags)] if flags else []), ty=ty)
        barrier()
        s.body.append(f'OpCooperativeMatrixStoreKHR {tile} {md} {const(1)} {const(pitch)}')
        barrier()
        # OPSEL leaves the opposite half untouched. llama.cpp uses two
        # successive instructions to update both halves of the same VGPRs.
        result = list(c)
        for i in range(8):
            word = op('Load', pointer(start, 2*i))
            if half:
                result[2*i + select] = op('FConvert', op('Bitcast', word, ty='%f'), ty='%h')
            else:
                result[i] = op('Bitcast', word, ty='%f') if acc == '%f' else word
        barrier()
        return result
