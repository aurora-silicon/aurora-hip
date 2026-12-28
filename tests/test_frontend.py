"""Check shader and host ABI agreement independently of a Vulkan device."""

from pathlib import Path
import shutil
import subprocess
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
import hipvk


class Frontend(unittest.TestCase):
    def test_rtc_name_expressions(self):
        tool = Path(__file__).resolve().parents[1] / 'tools' / 'hiprtc-compile'
        header = """template<unsigned Width, class T>
        __global__ void tile(T* x) { x[threadIdx.x] = T(Width); }
        template<class T> __global__ void unused(T* x) { x[0] = T(1); }
        """
        source = 'tiles.h\0' + header + '\0#include "tiles.h"\n'

        def compile_names(*names):
            return subprocess.run([tool, '--headers=1', *('--name=' + n for n in names)],
                                  input=source, text=True, capture_output=True)

        result = compile_names('tile<7, unsigned>', '&::tile<7u, unsigned int>', 'tile<9, int>')
        self.assertEqual(result.returncode, 0, result.stderr)
        first, alias, other, version, *kernels = result.stdout.splitlines()
        self.assertEqual(first, alias)
        self.assertNotEqual(first, other)
        self.assertEqual(version, 'AURORA_HIP_6')
        self.assertEqual([k.split()[0] for k in kernels], [first, other])
        for bad in ('tile<0, int>', 'tile<7, double>', 'tile<7>', 'tile<7, int>();', 'absent'):
            with self.subTest(bad=bad):
                result = compile_names('tile<7, int>', bad)
                self.assertNotEqual(result.returncode, 0)
                self.assertEqual(result.stdout, '')
                self.assertNotIn('Traceback', result.stderr)

    def test_runtime_compiler(self):
        tool = Path(__file__).resolve().parents[1] / 'tools' / 'hiprtc-compile'

        def compile_source(text):
            return subprocess.run([tool], input=text, text=True, capture_output=True)

        first = 'extern "C" __global__ void scale(float x, float* a) { a[0] *= x; }'
        second = '''__global__ void copy(const int* a, int* b, int i) {
            __shared__ int x[2][3];
            extern __shared__ int scratch[];
            x[0][0] = a[i];
            scratch[0] = x[0][0];
            b[i] = scratch[0];
        }'''
        result = compile_source(first + '\n' + second)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stderr, '')
        self.assertRegex(result.stdout, r'^AURORA_HIP_6\nscale sp 0 0 0 0 0 0 0 0 07230203(?:[0-9a-f]{8})+\n'
                                        r'copy pps 24 1 0 0 0 0 0 0 07230203(?:[0-9a-f]{8})+\n\Z')
        result = compile_source((Path(__file__).parent / 'device.hip').read_text())
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual([line.split()[:2] for line in result.stdout.splitlines()[1:]],
                         [['fill', 'pss'], ['update', 'psss']])
        result = compile_source((Path(__file__).parent / 'half.hip').read_text())
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual([line.split()[:6] for line in result.stdout.splitlines()[1:]], [
            ['combine_half', 'pspps', '0', '0', '5', '1'],
            ['round_store', 'pps', '0', '0', '2', '1'],
            ['round_values', 'ps', '0', '0', '0', '1'],
        ])
        result = compile_source((Path(__file__).parent / 'shuffle.hip').read_text())
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual([line.split()[6:8] for line in result.stdout.splitlines()[1:]],
                         [['1', '0'], ['17', '0'], ['17', '4'], ['17', '128']])
        result = compile_source((Path(__file__).parent / 'vote.hip').read_text())
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual([line.split()[6:8] for line in result.stdout.splitlines()[1:]],
                         [['3', '0'], ['9', '0']])
        result = compile_source((Path(__file__).parent / 'vectors.hip').read_text())
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual([line.split()[8:10] for line in result.stdout.splitlines()[1:]],
                         [['1', '2'], ['9', '6']])
        for text, message in [
            (first + '\n' + first, 'duplicate kernel name scale'),
            (first + '\n__global__ void bad(double* a) {}', 'bad: unsupported kernel argument'),
            ('// no kernels', 'no __global__ kernels found'),
        ]:
            with self.subTest(text=text):
                result = compile_source(text)
                self.assertNotEqual(result.returncode, 0)
                self.assertEqual(result.stdout, '')
                self.assertIn(message, result.stderr)

    @patch.object(hipvk, 'compile_shader', return_value=[0x07230203])
    def test_shared_metadata(self, compile_shader):
        for kind, mapped in [('unsigned int', 'uint'), ('float', 'float'), ('int', 'int')]:
            source = f"""__global__ void f(float* a) {{
                __shared__ int x[3][4];
                __shared__ float y[2];
                extern __shared__ {kind} scratch[];
            }}"""
            host = hipvk.translate(source)
            glsl = compile_shader.call_args.args[0]
            self.assertIn('layout(constant_id=3) const uint hipvk_dynamic_words = 16384u;', glsl)
            self.assertIn(f'shared {mapped} v_scratch[hipvk_dynamic_words];', glsl)
            self.assertRegex(host, r'56, true, true, 0u,\s*false, 0u, 0u,\s*0u, 0u\);')
        for declaration in [
            'extern __shared__ float a[1];',
            'extern __shared__ float a[][2];',
            '__shared__ float a[];',
            '__shared__ float a[65536][65536];',
            'extern __shared__ float a[]; extern __shared__ int a[];',
        ]:
            with self.subTest(declaration=declaration), self.assertRaises(ValueError):
                hipvk.translate('__global__ void f(float* out) {' + declaration + '}')
        self.assertEqual(compile_shader.call_count, 3)

    @patch.object(hipvk, 'compile_shader', return_value=[1])
    def test_shared_aliases(self, compile_shader):
        source = (Path(__file__).parent / 'shared_alias.hip').read_text()
        for validate in ([False, True] if shutil.which('clang++') else [False]):
            host = hipvk.translate(source, validate=validate)
            code = compile_shader.call_args.args[0]
            self.assertEqual(code.count('constant_id=3'), 1)
            self.assertEqual(code.count('[hipvk_dynamic_words]'), 1)
            self.assertIn('shared uint v_values[hipvk_dynamic_words]', code)
            self.assertNotIn('v_signed_words', code)
            self.assertNotIn('v_bits', code)
            self.assertNotIn('v_other', code)
            self.assertIn('uintBitsToFloat(v_values[', code)
            self.assertIn('int(v_values[', code)
            self.assertRegex(host, r'8, true, true, 0u,\s*false, 0u, 0u,\s*0u, 0u\);')
        args = hipvk.arguments('unsigned* out')
        code, info = hipvk.shader(args, """
            extern __shared__ unsigned x[];
            extern __shared__ unsigned y[];
            x[0] = 0u;
            out[0] = atomicInc(&y[0], 5u);
            out[1] = atomicAdd(y, 3u);
        """)
        self.assertEqual((info.static_bytes, info.dynamic), (0, True))
        self.assertIn('atomicCompSwap(v_x[i0]', code)
        self.assertIn('atomicAdd(v_x[0]', code)
        self.assertNotIn('v_y[', code)
        code, _ = hipvk.shader(args, """
            extern __shared__ float f[];
            extern __shared__ unsigned u[];
            unsigned i = 0u;
            f[i++] = f[u[1]] + 1.0f;
        """)
        self.assertEqual(code.count('v_i++'), 1)
        self.assertIn('uintBitsToFloat(v_f[(v_f[1])])', code)

    @patch.object(hipvk, 'compile_shader', return_value=[1])
    def test_shared_signed_atomics(self, compile_shader):
        source = (Path(__file__).parent / 'shared_signed.hip').read_text()
        for validate in ([False, True] if shutil.which('clang++') else [False]):
            hipvk.translate(source, validate=validate)
            code = compile_shader.call_args.args[0]
            self.assertEqual(code.count('atomicCompSwap(v_raw[i0], expected, desired)'), 2)
            self.assertEqual(code.count('[hipvk_dynamic_words]'), 1)
            self.assertIn('uint(min(int(expected), int(limit)))', code)
            self.assertIn('uint(max(int(expected), int(limit)))', code)
            for call in ('atomicAdd', 'atomicAnd', 'atomicOr', 'atomicXor',
                         'atomicExchange', 'atomicCompSwap'):
                self.assertIn(f'int({call}(v_raw[0], uint(', code)
            self.assertIn('int(atomicAdd(v_raw[0], 0u - uint(-2147483647 - 1)))', code)
            self.assertNotIn('v_values[', code)
        args = hipvk.arguments('int *out')
        code, info = hipvk.shader(args, """
            extern __shared__ int first[];
            extern __shared__ float second[];
            int i = 0;
            int j = 1;
            out[0] = atomicMin(&first[i++], j++);
            out[1] = atomicCAS(&first[i++], -1, j++);
        """)
        self.assertEqual((info.dynamic, info.static_bytes), (True, 0))
        self.assertEqual(code.count('v_i++'), 2)
        self.assertEqual(code.count('v_j++'), 2)
        self.assertNotIn('hipvk_atomicMax', code)
        plain, _ = hipvk.shader(args, """
            extern __shared__ int first[];
            extern __shared__ int second[];
            out[0] = atomicMin(second, -2);
        """)
        self.assertIn('atomicMin(v_first[0], -2)', plain)
        self.assertNotIn('atomicCompSwap', plain)

    def test_shared_alias_errors(self):
        args = hipvk.arguments('unsigned* out, int n')
        declarations = 'extern __shared__ int a[]; extern __shared__ float f[];'
        for body, error in [
            ('extern __shared__ int n[];', 'duplicate storage'),
            ('{ extern __shared__ int inner[]; }', 'kernel scope'),
            ('out[0] = b[1]; extern __shared__ unsigned b[];', 'before declaration'),
            (declarations + 'a[0] += 2;', 'compound stores'),
            (declarations + '++f[0];', 'compound stores'),
            (declarations + 'atomicInc(a, 3u);', 'unsigned 32-bit'),
            (declarations + 'atomicMin(&a[-1], 3);', 'out of bounds'),
            (declarations + 'out[0] = unsigned(a[0][0]);', 'complete indices'),
            (declarations + 'f[-1] = 0.0f;', 'out of bounds'),
        ]:
            with self.subTest(body=body), self.assertRaisesRegex(ValueError, error):
                hipvk.shader(args, body)

    def test_launch_bounds(self):
        source = (Path(__file__).parent / 'launch_bounds.hip').read_text()
        host = hipvk.translate(source)
        self.assertIn('aurora::fitsLaunchBounds(hipvk_block, 32u)', host)
        self.assertIn('aurora::recordError(hipErrorInvalidConfiguration)', host)
        host = hipvk.translate("""
            template <unsigned Width>
            __global__ __launch_bounds__((Width * 2) / 2, 1u << 1) void limited(int* x) { x[0] = 1; }
            limited<64><<<1, 64>>>(x);
        """)
        self.assertIn('aurora::fitsLaunchBounds(hipvk_block, 64u)', host)
        tool = Path(__file__).resolve().parents[1] / 'tools' / 'hiprtc-compile'
        source += '\n__global__ void plain(int* a) { a[0] = 2; }'
        result = subprocess.run([tool], input=source, text=True, capture_output=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        header, bounded, plain = result.stdout.splitlines()
        self.assertEqual(header, 'AURORA_HIP_7')
        self.assertEqual(bounded.split()[10], '32')
        self.assertEqual(plain.split()[10], '0')

    def test_launch_bounds_limits(self):
        for bound in ['', '0', '-1', '32, 0', '32,', ', 2', '32, 2, 1', 'size',
                      '2147483648', '32, 1 << 31', '32 / 0', '32, unknown', '32, 3 - 4']:
            with self.subTest(bound=bound), self.assertRaisesRegex(ValueError, 'launch_bounds'):
                hipvk.translate(f'__global__ void __launch_bounds__({bound}) k(int* a) {{}}')
        with self.assertRaisesRegex(ValueError, 'launch_bounds'):
            hipvk.translate('__global__ __launch_bounds__(8) void __launch_bounds__(9) k(int* a) {}')

    @patch.object(hipvk, 'compile_shader', return_value=[1])
    def test_local_type_aliases(self, compile_shader):
        source = (Path(__file__).parent / 'type_alias.hip').read_text()
        for validate in ([False, True] if shutil.which('clang++') else [False]):
            compile_shader.reset_mock()
            host = hipvk.translate(source, validate=validate)
            self.assertIn('using Real = float;', host)
            self.assertNotIn('using Real = T;', host)
            self.assertIn('using Scalar = float;', host)
            self.assertIn('using Sample = Scalar;', host)
            self.assertIn('typedef unsigned int Position;', host)
            self.assertIn('typedef Sample Element;', host)
            self.assertNotIn('typedef Position Offset;', host)
            self.assertIn('const float* input, float* output, unsigned n', host)
            self.assertIn('x[i] + Sample(i)', host)
            self.assertEqual(host.count('128, false, true,'), 2)
            self.assertEqual(compile_shader.call_count, 3)
            global_code = compile_shader.call_args_list[0].args[0]
            self.assertIn('float hipvk_fn_add_position(float v_value, uint v_lane)', global_code)
            self.assertIn('uint v_i = gl_WorkGroupID.x', global_code)
            self.assertIn('readonly buffer B0 { float v_input[];', global_code)
            for kind, call in zip(('float', 'int'), compile_shader.call_args_list[1:]):
                code = call.args[0]
                self.assertNotIn('using ', code)
                self.assertNotIn('typedef ', code)
                self.assertIn(f'shared {kind} v_tile[32];', code)
                self.assertIn(f'{kind} v_pair[2];', code)
                self.assertIn(f'{kind} v_weight = {kind}(v_lane);', code)
                self.assertIn(f'return {kind}(v_value + v_weight);', code)

    @patch.object(hipvk, 'compile_shader', return_value=[1])
    def test_typedef_chains(self, compile_shader):
        source = """
            typedef int Word;
            using Scalar = Word;
            typedef Scalar Element;
            typedef uint32_t x;
            typedef const float *HostPointer;
            void host() { typedef double Element; Element a = 0.0; }
            __device__ Element convert(x lane) {
                using Result = Scalar;
                typedef Result Local;
                return static_cast<Local>(lane);
            }
            __global__ void copy(const Element* src, Word* dst) {
                typedef x Index;
                constexpr Index Width = 8u;
                typedef Scalar Value;
                __shared__ Value tile[Width];
                Index lane = threadIdx.x;
                tile[lane] = src[lane] + convert(lane);
                dst[lane] = tile[lane];
            }
        """
        for validate in ([False, True] if shutil.which('clang++') else [False]):
            host = hipvk.translate(source, validate=validate)
            self.assertIn('typedef const float *HostPointer;', host)
            self.assertIn('typedef double Element; Element a = 0.0;', host)
            self.assertIn('const int* src, int* dst', host)
            code = compile_shader.call_args.args[0]
            self.assertIn('int hipvk_fn_convert(uint v_lane)', code)
            self.assertIn('return int(v_lane)', code)
            self.assertIn('shared int v_tile[8];', code)
            self.assertIn('uint v_lane = gl_LocalInvocationID.x;', code)
            self.assertNotIn('typedef', code)

    def test_typedef_equivalence(self):
        for kind in ['int', 'unsigned', 'unsigned int', 'uint32_t', 'float']:
            with self.subTest(kind=kind):
                args = hipvk.arguments(f'{kind}* data')
                body = 'Value original = data[0]; data[0] = original + Value(1);'
                self.assertEqual(hipvk.shader(args, f'typedef {kind} Value; ' + body),
                                 hipvk.shader(args, f'using Value = {kind}; ' + body))
                signature = '__global__ void f(Value* data) {}'
                for declaration in (f'typedef {kind} Value;', f'using Value = {kind};'):
                    source = declaration + signature
                    expanded, _ = hipvk.file_aliases(source, hipvk.mask_source(source))
                    concrete = hipvk.TEMPLATE_TYPES[kind]
                    self.assertEqual(expanded, declaration + signature.replace('Value', concrete))

    @patch.object(hipvk, 'compile_shader', return_value=[1])
    def test_typedef_limits(self, compile_shader):
        kernel = '__global__ void k(Real* a) { a[0] = Real(1); }'
        decl = 'typedef float Real;'
        for source in [
            kernel + decl, 'namespace detail { ' + decl + ' }' + kernel,
            'void host() { ' + decl + ' }' + kernel,
            'typedef double Real;' + kernel, 'typedef const float Real;' + kernel,
            'typedef float* Real;' + kernel, 'typedef float Real[4];' + kernel,
            'typedef Later Real; typedef int Later;' + kernel,
            'using Real = int;' + decl + kernel, decl + 'using Real = int;' + kernel,
            '#ifdef FEATURE\n' + decl + '\n#endif\n' + kernel,
            decl + '__global__ void k(float* a) { typedef int Real; }',
        ]:
            with self.subTest(source=source), self.assertRaises(ValueError):
                hipvk.translate(source)
        for body in ['typedef float* Pointer;', 'typedef int A, B;', 'typedef double Real;',
                     'typedef const int Value;', 'typedef int Values[4];', 'typedef int out;',
                     'typedef int I; using I = float;', 'using I = int; typedef float I;',
                     'typedef int I; { int I = 2; }', '{ typedef int I; } I lane = 0;',
                     'typedef int (*Callback)(int);', 'typedef Missing Number;']:
            with self.subTest(body=body), self.assertRaisesRegex(ValueError, 'alias'):
                hipvk.resolve_aliases(body, hipvk.arguments('int* out'))
            with self.subTest(body=body), self.assertRaises(ValueError):
                hipvk.translate('__global__ void k(int* out) {' + body + '}')
        compile_shader.assert_not_called()

    @patch.object(hipvk, 'compile_shader', return_value=[1])
    def test_file_alias_visibility(self, compile_shader):
        source = """
            #ifndef HEADER
            #define HEADER
            #define OPEN_BRACE {
            // using Real = int;
            using Real = float;
            using x = uint32_t;
            using Output = Real;
            namespace other { using Real = int; }
            void host() { using Real = double; Real y = 2.0; }
            template<class T> __device__ T identity(T value) { return value; }
            __global__ void copy(const Real* a, Output* b) {
                constexpr x Width = 8;
                __shared__ Real tile[Width];
                x lane = threadIdx.x;
                tile[lane] = identity<Real>(a[lane]);
                b[lane] = Output(tile[lane]);
            }
            #endif
        """
        host = hipvk.translate(source, validate=bool(shutil.which('clang++')))
        self.assertIn('void host() { using Real = double; Real y = 2.0; }', host)
        self.assertIn('namespace other { using Real = int; }', host)
        code = compile_shader.call_args.args[0]
        self.assertIn('shared float v_tile[8];', code)
        self.assertIn('uint v_lane = gl_LocalInvocationID.x;', code)
        self.assertIn('hipvk_fn_aurora_helper_identity_float(', code)
        self.assertIn('float(v_tile[v_lane])', code)

    @patch.object(hipvk, 'compile_shader', return_value=[1])
    def test_file_alias_limits(self, compile_shader):
        kernel = '__global__ void k(Real* a) { a[0] = Real(1); }'
        alias = 'using Real = float;'
        for source in [
            kernel + alias,
            'namespace detail { ' + alias + ' }' + kernel,
            'void host() { ' + alias + ' }' + kernel,
            'using Real = double;' + kernel,
            'using Real = float*;' + kernel,
            'using Real = Later; using Later = int;' + kernel,
            'using Real = int;' + alias + kernel,
            '#ifdef FEATURE\n' + alias + '\n#endif\n' + kernel,
            '#define Real int\n' + alias + '\n#undef Real\n' + kernel,
            alias + 'namespace detail { using Real = int; ' + kernel + ' }',
            alias + '__global__ void k(float* a) { using Real = int; }',
            alias + '__global__ void k(float* a) { int Real = 3; }',
            alias + 'template<class Real> ' + kernel + 'k<int><<<1,1>>>(p);',
        ]:
            with self.subTest(source=source), self.assertRaises(ValueError):
                hipvk.translate(source)
        compile_shader.assert_not_called()

    @patch.object(hipvk, 'compile_shader', return_value=[1])
    def test_alias_scope_and_members(self, compile_shader):
        source = """
            __global__ void first(float* out) {
                using Real = float;
                using x = uint32_t;
                x lane = threadIdx.x;
                Real a = (Real)lane;
                out[lane] = a;
            }
            __global__ void second(int* out) {
                using Real = int;
                Real i = static_cast<Real>(threadIdx.x);
                out[i] = Real(7);
            }
        """
        hipvk.translate(source, validate=bool(shutil.which('clang++')))
        first, second = [call.args[0] for call in compile_shader.call_args_list]
        self.assertIn('uint v_lane = gl_LocalInvocationID.x;', first)
        self.assertIn('float v_a = float(v_lane);', first)
        self.assertIn('int v_i = int(gl_LocalInvocationID.x);', second)

    @patch.object(hipvk, 'compile_shader', return_value=[1])
    def test_alias_limits(self, compile_shader):
        for body in [
            'using Real = double;', 'using Real = const float;', 'using Real = float*;',
            'using Index = Missing;', 'using A = A;', 'using A = B; using B = float;',
            'using namespace math;', 'using T = float; using T = int;', 'using out = int;',
            'using threadIdx = float;', 'using T = float; { using T = int; }', 'using if = int;',
            '{ using Index = int; } Index i = 0;', 'Real value; using Real = float;',
            'using Value = int; { float Value = 2.0f; }',
            'if (true) using Real = float;', 'using T = float; T = 3.0f;',
        ]:
            with self.subTest(body=body), self.assertRaisesRegex(ValueError, 'alias'):
                hipvk.resolve_aliases(body, hipvk.arguments("int* out"))
            with self.subTest(body=body), self.assertRaises(ValueError):
                hipvk.translate('__global__ void k(int* out) {' + body + '}')
        compile_shader.assert_not_called()

    @patch.object(hipvk, 'compile_shader', return_value=[1])
    def test_constexpr_tiling(self, compile_shader):
        source = (Path(__file__).parent / 'constexpr.hip').read_text()
        outputs = []
        for validate in ([False, True] if shutil.which('clang++') else [False]):
            kernels = []
            hipvk.compile_kernels(source, lambda name, args, words, info:
                                  kernels.append((info.static_bytes, info.dynamic)), validate=validate)
            self.assertEqual(kernels, [(8 * 9 * 4, False)])
            outputs.append(compile_shader.call_args.args[0])
        self.assertEqual(outputs[0], outputs[-1])
        self.assertIn('shared int v_tile[8][9];', outputs[0])
        self.assertIn('int v_pair[2];', outputs[0])
        self.assertIn('int v_local[2];', outputs[0])
        self.assertIn('gl_WorkGroupID.x * 64u', outputs[0])
        self.assertNotIn('constexpr', outputs[0])

    def test_constexpr_arithmetic(self):
        code, info = hipvk.shader(hipvk.arguments('unsigned* out'), """
            constexpr int a = 2 + 3 * 4, b = (a - 1) / 3;
            constexpr uint32_t x = (a % 5) << 1, stride = x >> 1;
            __shared__ unsigned tile[b][(a - b) / 2];
            int local[stride + 1] = {};
            out[threadIdx.x] = x + stride;
        """)
        self.assertIn('shared uint v_tile[4][5];', code)
        self.assertEqual(info.static_bytes, 80)
        self.assertIn('int v_local[5];', code)
        self.assertIn('gl_LocalInvocationID.x)] = 8u + 4u', code)

    def test_constexpr_limits(self):
        args = hipvk.arguments('int* out, unsigned n')
        for value in ['n', 'threadIdx.x', 'next', '2 / 0', '2 % 0', '3u - 5u', '2147483648u',
                      '65536 * 65536', '1 << 32', '1 << 31', '1 >> 32', '2++2', '04', '3.5f',
                      '2 +', '(8', '8)', '2 ** 3', 'true', '1, sideEffect()']:
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, 'constexpr'):
                hipvk.shader(args, f'constexpr unsigned Width = {value}; int x[Width];')
        for body in ['constexpr float X = 1.0f;', 'constexpr int n = 4;', 'constexpr int X;',
                     'constexpr int X = 1, X = 2;', '{ constexpr int X = 2; }',
                     'constexpr int X = 3; X += 1;', 'constexpr int X = 3; { int X = 2; }',
                     'constexpr int X = 2; __shared__ int a[X]; out[0] = a[X];',
                     'constexpr int X = 0; int a[X];', 'constexpr int X = 0; __shared__ int a[X];']:
            with self.subTest(body=body), self.assertRaises(ValueError):
                hipvk.shader(args, body)

    def test_padded_shared_tiles(self):
        source = (Path(__file__).parent / 'tiled.hip').read_text()
        kernels = []
        hipvk.compile_kernels(source, lambda name, args, words, info:
                              kernels.append((info.static_bytes, info.dynamic)))
        self.assertEqual(kernels, [(16 * 17 * 4, False)])

        args = hipvk.arguments('unsigned* out, const unsigned* order')
        code, info = hipvk.shader(args, """
            __shared__ unsigned int tile[8u][8U + 1u];
            __shared__ int flags[3][4];
            extern __shared__ unsigned scratch[];
            unsigned i = threadIdx.x;
            tile[threadIdx.y][order[i]] = i;
            __syncthreads();
            atomicAdd(&tile[order[i]][8], scratch[i]);
            out[i] = tile[order[order[i]]][threadIdx.y];
        """)
        self.assertEqual((info.static_bytes, info.dynamic), (4 * (8 * 9 + 3 * 4), True))
        self.assertIn('shared uint v_tile[8][9];', code)
        self.assertIn('v_tile[gl_LocalInvocationID.y][v_order[hipvk_offset_1 + (v_i)]]', code)
        self.assertIn('atomicAdd(v_tile[v_order[hipvk_offset_1 + (v_i)]][8], v_scratch[v_i])', code)
        self.assertIn('v_order[hipvk_offset_1 + (v_order[hipvk_offset_1 + (v_i)])]', code)

    def test_shared_tile_limits(self):
        args = hipvk.arguments('int* out, unsigned n')
        for dimensions in ['[3][0]', '[2][]', '[][4]', '[3][n]', '[3][2 - 2]', '[3][1 + n]',
                           '[0][4]', '[65536][65535 + 1]', '[2][4294967295u + 2u]']:
            with self.subTest(dimensions=dimensions), self.assertRaisesRegex(ValueError, 'shared'):
                hipvk.shader(args, f'__shared__ int tile{dimensions};')
        for access in ['tile', 'tile[1]', 'tile[0][]', 'tile[0][0][1]', 'tile[2][0]',
                       'tile[0][3u]', 'tile[-1][2]', 'tile[1][0x3]']:
            with self.subTest(access=access), self.assertRaisesRegex(ValueError, 'indices|out of bounds'):
                hipvk.shader(args, f'__shared__ int tile[2][2 + 1]; out[0] = {access};')
        with self.assertRaisesRegex(ValueError, 'out of bounds'):
            hipvk.shader(args, '__shared__ int tile[1][4]; atomicAdd(&tile[0][4], 1);')

    @patch.object(hipvk, 'compile_shader', return_value=[0x07230203])
    def test_helper_order_and_abi(self, compile_shader):
        text = (Path(__file__).parent / 'device.hip').read_text()
        host = hipvk.translate(text)
        self.assertEqual(host.count('inline hipError_t '), 2)
        self.assertNotIn('__device__', host)
        self.assertNotIn('distance_squared', host)
        first, second = [call.args[0] for call in compile_shader.call_args_list]
        self.assertLess(first.index('float hipvk_fn_square('),
                        first.index('float hipvk_fn_distance_squared('))
        self.assertIn('hipvk_fn_square(float(hipvk_fn_centered(v_i, v_pivot)))', first)
        self.assertNotIn('hipvk_fn_weighted', first)
        self.assertLess(second.index('float hipvk_fn_weighted('), second.index('layout(std430'))
        self.assertIn('hipvk_fn_weighted(v_values[hipvk_offset_0 + (v_i)]', second)
        self.assertIn('{values}, {aurora::bits(weight), aurora::bits(n), aurora::bits(pivot)}', host)

    @patch.object(hipvk, 'compile_shader', return_value=[0x07230203])
    def test_helper_references(self, compile_shader):
        source = (Path(__file__).parent / 'helper_refs.hip').read_text()
        host = hipvk.translate(source, validate=bool(shutil.which('clang++')))
        self.assertNotIn('__device__', host)
        self.assertEqual(host.count('inline hipError_t '), 1)
        code = compile_shader.call_args.args[0]
        self.assertIn('void hipvk_fn_sincos_pair(float v_angle, inout float v_s, inout float v_c)', code)
        self.assertIn('hipvk_sincosf(v_angle, v_s, v_c)', code)
        self.assertIn('hipvk_fn_sincos_pair(v_angle, v_y, v_x)', code)
        self.assertIn('void hipvk_fn_adjust(inout int v_index, inout uint v_count)', code)

    @patch.object(hipvk, 'compile_shader', return_value=[1])
    def test_template_reference(self, compile_shader):
        hipvk.translate("""
            template<class T> __device__ void twice(T input, T& output) {
                output = input + input;
            }
            __global__ void run(float* a) {
                float r;
                twice<float>(a[0], r);
                a[1] = r;
            }
        """)
        code = compile_shader.call_args.args[0]
        self.assertIn('void hipvk_fn_aurora_helper_twice_float(float v_input, inout float v_output)', code)

    @patch.object(hipvk, 'compile_shader', return_value=[1])
    def test_invalid_helper_references(self, compile_shader):
        helper = '__device__ void pair(float x, float& a, float& b) { a = x; b = -x; }'
        kernel = '__global__ void k(float* data, float p) { float a, b; '
        for statement, message in [
            ('pair(p, a, a);', 'distinct'),
            ('pair(p, data[0], b);', 'writable'),
            ('pair(p, p, b);', 'writable'),
            ('pair(p, a + b, b);', 'writable'),
            ('pair(p, a, 1.0f);', 'writable'),
            ('int i; pair(p, a, i);', 'writable'),
            ('{ float t; } pair(p, a, t);', 'writable'),
            ('{ const float a = 0.0f; pair(p, a, b); }', 'writable'),
            ('pair(a++, a, b);', 'side-effect-free'),
            ('pair(p, a);', 'expected 3'),
            ('data[0] = pair(p, a, b);', 'standalone'),
        ]:
            with self.subTest(statement=statement), self.assertRaisesRegex(ValueError, message + '|Clang rejected'):
                hipvk.translate(helper + kernel + statement + '}')
        with self.assertRaisesRegex(ValueError, 'writable device helper'):
            hipvk.translate(helper.replace('float& a', 'const float& a') + kernel + '}')
        with self.assertRaisesRegex(ValueError, 'writable device helper'):
            hipvk.translate('__global__ void k(float* data, float& val) {}')
        with self.assertRaisesRegex(ValueError, 'must return void|Clang rejected'):
            hipvk.translate(helper.replace('a = x;', 'return x;') + kernel + '}')
        compile_shader.assert_not_called()

    def test_device_helper_templates(self):
        source = (Path(__file__).parent / 'helper_template.hip').read_text()
        kernels = []
        hipvk.compile_kernels(source, lambda name, args, words, info:
                              kernels.append((name, len(args), info.static_bytes)))
        self.assertEqual(kernels, [('hipvk_spec_transform_float', 4, 0),
                                   ('hipvk_spec_transform_int', 4, 0), ('scale_index', 2, 0)])

    @patch.object(hipvk, 'compile_shader', return_value=[1])
    def test_specialized_helper_reuse(self, compile_shader):
        source = """
            template<class T, int K> __device__ T scale(T x) { return x * T(K); }
            template<typename V> __device__ V twice(V x) { return scale<V, 2>(x); }
            __global__ void apply(float* data, float base) {
                data[0] = twice(data[0]) + twice(base) + twice<float>(scale<float, 3>(base));
            }
            __global__ void other(int* a) { a[0] = twice(a[1]); }
            // twice<double>(1.0)
            float host_call() { return twice<float>(1.0f); }
        """
        host = hipvk.translate(source)
        self.assertIn('return twice<float>(1.0f);', host)
        self.assertIn('// twice<double>(1.0)', host)
        self.assertNotIn('__device__', host)
        first, second = [call.args[0] for call in compile_shader.call_args_list]
        self.assertEqual(first.count('float hipvk_fn_aurora_helper_twice_float('), 1)
        self.assertIn('hipvk_fn_aurora_helper_scale_float_3', first)
        self.assertNotIn('aurora_helper_twice_int', first)
        self.assertIn('hipvk_fn_aurora_helper_scale_int_2', second)
        self.assertNotIn('aurora_helper_scale_float', second)

    def test_helper_template_diagnostics(self):
        definition = 'template<class T> __device__ T pick(T a, T b) { return a + b; }'
        kernel = '__global__ void k(float* x, int i) { x[0] = CALL; }'
        for call, error in [
            ('pick(x[0], i)', 'no unique deduced type'),
            ('pick(x[0], x[1] + x[2])', 'explicit device helper'),
            ('pick<float>(x[0])', 'expected 2 device helper arguments'),
            ('pick<double>(x[0], x[1])', 'unsupported device helper template type'),
            ('pick<half>(x[0], x[1])', '32-bit scalar'),
        ]:
            with self.subTest(call=call), self.assertRaisesRegex(ValueError, error):
                hipvk.translate(definition + kernel.replace('CALL', call))
        call = kernel.replace('CALL', 'pick<float>(x[0], x[1])')
        with self.assertRaisesRegex(ValueError, 'defined before use'):
            hipvk.translate(call + definition)
        with self.assertRaisesRegex(ValueError, 'defined before use'):
            hipvk.translate(definition.replace('a + b', 'pick<T>(a, b)') + call)
        with self.assertRaisesRegex(ValueError, 'duplicate'):
            hipvk.translate(definition + definition + call)
        with self.assertRaisesRegex(ValueError, 'shadowed'):
            hipvk.translate(definition + kernel.replace('x[0] = CALL;', '{float i = 1.0f; x[0] = pick(i, i);}'))

    @patch.object(hipvk, 'compile_shader', return_value=[0x07230203])
    def test_invalid_helpers(self, compile_shader):
        helper = '__device__ float f(float x) { return x; }'
        kernel = '__global__ void g(float* a) { a[0] = f(a[0]); }'
        for definition in [
            '__device__ float* f(float x) { return &x; }',
            '__device__ float f(float* x) { return x[0]; }',
            '__device__ float f(float& x) { return x; }',
            '__device__ void f(float x) {}',
            '__device__ float f(float x);',
            '__device__ float f(float x) { return f(x); }',
            '__device__ float f(float x) { __shared__ float a[1]; return x; }',
            '__device__ float f(float x) { __syncthreads(); return x; }',
            '__device__ float f(float x) { return; }',
            '__host__ ' + helper,
            'template <typename T> ' + helper,
            helper + helper,
        ]:
            with self.subTest(definition=definition), self.assertRaises(ValueError):
                hipvk.translate(definition + '\n' + kernel)
        with self.assertRaisesRegex(ValueError, 'defined before use'):
            hipvk.translate(kernel + '\n' + helper)

    @patch.object(hipvk, 'compile_shader', return_value=[0x07230203])
    def test_half_storage_and_arithmetic(self, compile_shader):
        host = hipvk.translate("""
            __device__ float narrow(float f) { return __half2float(__float2half(f)); }
            __global__ void mixed(half* a, float f, const int* i, const __half* b) {
                __half v = __float2half_rn(f);
                a[0] = b[i[0]] * v + half(1.0f);
            }
            __global__ void local(float* a) { a[0] = narrow(a[0]); }
            __global__ void plain(float* a) { a[0] = 1.0f; }
        """)
        mixed, local, plain = [call.args[0] for call in compile_shader.call_args_list]
        self.assertIn('GL_EXT_shader_16bit_storage : require', mixed)
        self.assertIn('GL_EXT_shader_explicit_arithmetic_types_float16 : require', local)
        self.assertIn('binding=2) readonly buffer B2 { float16_t v_b[];', mixed)
        self.assertIn('float16_t v_v = hipvk_half_rn(v_f);', mixed)
        self.assertIn('float(hipvk_half_rn(v_f))', local)
        self.assertIn('unpackFloat2x16(sign_bit | rounded).x', local)
        self.assertNotIn('hipvk_half_rn', plain)
        self.assertNotIn('float16_t', plain)
        self.assertNotIn('#extension', plain)
        self.assertRegex(host, r'0, false, true, 5u,\s*true, 0u, 0u,\s*0u, 0u\);')
        self.assertRegex(host, r'0, false, true, 0u,\s*true, 0u, 0u,\s*0u, 0u\);')
        self.assertRegex(host, r'0, false, true, 0u,\s*false, 0u, 0u,\s*0u, 0u\);')

    def test_bfloat_storage_capabilities(self):
        kernels = []

        def inspect(name, args, words, info):
            # OpCapability 4433 permits 16-bit storage. The runtime does
            # not enable Int16 arithmetic (22), and BF16 needs no Float16 (9).
            pos = 5
            capabilities = set()
            while pos < len(words):
                if words[pos] & 0xffff == 17:
                    capabilities.add(words[pos + 1])
                pos += words[pos] >> 16
            self.assertIn(4433, capabilities)
            self.assertTrue(capabilities.isdisjoint({9, 22}), capabilities)
            kernels.append((name, info.half_mask, info.needs_half))

        hipvk.compile_kernels((Path(__file__).parent / 'bfloat.hip').read_text(), inspect)
        self.assertEqual(kernels, [('compress', 2, True), ('expand', 1, True), ('scale_bf', 1, True)])

    def test_bfloat_constructors_and_mixed_storage(self):
        source = """
            __global__ void mixed(hip_bfloat16* out, const half* in, unsigned* index) {
                unsigned i = threadIdx.x;
                hip_bfloat16 x = out[index[i]];
                float sum = float(x) + __half2float(in[i]) + float(i);
                out[i] = hip_bfloat16(sum);
            }
            __global__ void local_only(float* values) {
                __hip_bfloat16 x = __float2bfloat16_rn(values[0]);
                values[0] = __bfloat162float(x);
            }
        """
        kernels = []
        hipvk.compile_kernels(source, lambda name, args, words, info:
                              kernels.append((info.half_mask, info.needs_half)))
        self.assertEqual(kernels, [(3, True), (0, False)])

    def test_bfloat_limits(self):
        for source, error in [
            ('__global__ void f(float* out, hip_bfloat16 x) {}', 'bfloat16 parameters'),
            ('__global__ void f(float* out) { __shared__ __hip_bfloat16 x[2]; }', 'bfloat16 shared'),
            ('__global__ void f(const hip_bfloat16* x) { x[0] = x[1]; }', 'writable|Clang rejected'),
            ('__global__ void f(hip_bfloat16* x) { x[0] = x[1] + x[2]; }', 'glslc|Clang rejected'),
        ]:
            with self.subTest(source=source), self.assertRaisesRegex(ValueError, error):
                hipvk.translate(source)

    def test_packed_half_runtime_layout(self):
        source = (Path(__file__).parent / 'packed.hip').read_text()
        kernels = []
        hipvk.compile_kernels(source, lambda name, args, words, info:
                              kernels.append((name, info.needs_half, info.half_mask,
                                              info.vec2_mask, info.vec4_mask)))
        self.assertEqual(kernels, [('packed_math', True, 0, 4, 0),
                                   ('dot_pairs', True, 0, 2, 0),
                                   ('round_pairs', True, 0, 1, 0)])
        args = hipvk.arguments('half2* a, const __half2* b, half* c, float2* d, uint4* e')
        code, info = hipvk.shader(args, 'a[0] = b[1] + b[2];')
        self.assertEqual((info.half_mask, info.vec2_mask, info.vec4_mask), (4, 8, 16))
        self.assertIn('f16vec2 v_a[];', code)
        self.assertIn('f16vec2 v_b[];', code)
        self.assertIn('hipvk_offset_1 + (2)', code)
        self.assertNotIn('hipvk_half_rn', code)

    def test_packed_half_only(self):
        args = hipvk.arguments('const half2* in, __half2* out')
        code, info = hipvk.shader(args, 'out[0] = __hmul2(in[0], in[0]);')
        self.assertTrue(info.needs_half)
        self.assertEqual((info.half_mask, info.vec2_mask, info.vec4_mask), (0, 0, 0))
        self.assertIn('GL_EXT_shader_explicit_arithmetic_types_float16 : require', code)
        self.assertIn('f16vec2 hipvk_pack_hmul2', code)
        self.assertNotIn('hipvk_pack_hadd2', code)
        self.assertNotIn('hipvk_half_rn', code)

    def test_packed_half_lanes(self):
        source = """
            __global__ void lanes(const half2* input, __half2* output) {
                half2 a = input[0];
                __half2 b = make_half2(a.y, a.x);
                half2 c = __half2(a.x, b.y);
                half2 lo = __lows2half2(a, b);
                half2 hi = __highs2half2(b, c);
                output[0] = __h2div(__low2half2(lo), __high2half2(hi));
                output[1] = __hneg2(__lowhigh2highlow(c));
                output[2] = a + b * c;
            }
        """
        self.assertIn('hipError_t lanes', hipvk.translate(source))

    def test_packed_half_limits(self):
        for source, error in [
            ('__global__ void f(half2* p, __half2 b) {}', 'vector parameters must be pointers'),
            ('__global__ void f(half2* p) { __shared__ half2 buf[4]; }', 'vector shared arrays'),
            ('__global__ void f(half2* p) { atomicAdd(p, p[0]); }', 'atomic'),
        ]:
            with self.subTest(source=source), self.assertRaisesRegex(ValueError, error):
                hipvk.translate(source)

    def test_fp32_classification_and_rounding(self):
        source = (Path(__file__).parent / 'math.hip').read_text()
        self.assertIn('hipError_t classify_round', hipvk.translate(source))
        args = hipvk.arguments('float* x, int* flags')
        code, info = hipvk.shader(args, """
            unsigned i = 0u;
            flags[0] = int(isnan(x[i++])) + int(isinf(x[1])) + int(isfinite(x[2]));
            x[0] = roundf(x[i++]);
            x[1] = nearbyintf(x[1]);
            x[2] = truncf(x[2]);
        """)
        self.assertEqual(code.count('v_i++'), 2)
        self.assertEqual(code.count('0x7f800000u'), 3)
        self.assertIn('mag - result >= 0.5', code)
        self.assertIn('roundEven(mag)', code)
        self.assertIn('bits & 0x80000000u', code)
        self.assertFalse(info.needs_half)
        plain, _ = hipvk.shader(args, 'x[0] = ceilf(x[1]) + floorf(x[2]);')
        self.assertIn('ceil(', plain)
        self.assertIn('floor(', plain)
        self.assertNotIn('hipvk_roundf', plain)
        self.assertNotIn('roundEven', plain)
        self.assertNotIn('trunc(', plain)

    @patch.object(hipvk, 'compile_shader', return_value=[1])
    def test_fp32_integer_conversions(self, compile_shader):
        source = (Path(__file__).parent / 'conversions.hip').read_text()
        for validate in ([False, True] if shutil.which('clang++') else [False]):
            hipvk.translate(source, validate=validate)
            code = '\n'.join(call.args[0] for call in compile_shader.call_args_list)
            compile_shader.reset_mock()
            for op in ('roundEven', 'floor', 'ceil', 'trunc'):
                self.assertIn(f'= int({op}(v_x));', code)
                self.assertIn(f'= uint({op}(v_y));', code)
        args = hipvk.arguments('int* out, float* x')
        code, _ = hipvk.shader(args, 'int i = 0; out[0] = __float2int_rn(x[i++]);')
        self.assertEqual(code.count('v_i++'), 1)

    @patch.object(hipvk, 'compile_shader', return_value=[1])
    def test_integer_to_float(self, compile_shader):
        args = hipvk.arguments('float* out, int* x')
        for source, signed in (('int', 'true'), ('uint', 'false')):
            for mode, suffix in enumerate(('rn', 'rd', 'ru', 'rz')):
                name = f'__{source}2float_{suffix}'
                code, _ = hipvk.shader(args, f'int i = 0; out[0] = {name}(x[i++]);')
                self.assertEqual(code.count('v_i++'), 1)
                self.assertIn(f', {signed}, {mode}u)', code)
                self.assertEqual(code.count('float hipvk_integer_float('), 1)
                for invalid in ('', '1, 2'):
                    with self.assertRaisesRegex(ValueError, 'one argument'):
                        hipvk.shader(args, f'out[0] = {name}({invalid});')
        code, _ = hipvk.shader(args, 'out[0] = float(x[0]);')
        self.assertNotIn('hipvk_integer_float', code)

    def test_fp32_integer_conversion_arity(self):
        args = hipvk.arguments('int* out')
        for result in ('int', 'uint'):
            for suffix in ('rn', 'rd', 'ru', 'rz'):
                name = f'__float2{result}_{suffix}'
                for params in ('', '1.0f, 2.0f'):
                    with self.subTest(name=name, params=params), self.assertRaisesRegex(ValueError, 'one argument'):
                        hipvk.shader(args, f'out[0] = int({name}({params}));')

    def test_classification_arity(self):
        args = hipvk.arguments('int* out')
        for name in ['isnan', 'isinf', 'isfinite']:
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, 'one argument'):
                hipvk.shader(args, f'out[0] = int({name}(1.0f, 2.0f));')

    @patch.object(hipvk, 'compile_shader', return_value=[1])
    def test_fast_math_client(self, compile_shader):
        source = (Path(__file__).parent / 'fast_math.hip').read_text()
        for validate in ([False, True] if shutil.which('clang++') else [False]):
            hipvk.translate(source, validate=validate)
            code = compile_shader.call_args.args[0]
            for op in ('saturatef', 'expf', 'exp10f', 'logf', 'log2f', 'log10f',
                       'fdividef', 'powf', 'sinf', 'cosf', 'tanf'):
                self.assertEqual(code.count(f'float hipvk_fast_{op}('), 1)
                self.assertIn(f'= hipvk_fast_{op}(', code)
            self.assertIn('mag == 0u || mag > 0x7f800000u', code)
            self.assertIn('bits > 0x3f800000u ? 1.0 : x', code)
            self.assertIn('return x / y;', code)
            self.assertIn('return pow(x, y);', code)
            self.assertIn('return exp2(x * 3.3219280948873623);', code)
            self.assertIn('return log2(x) * 0.3010299956639812;', code)
            self.assertEqual(code.count('void hipvk_sincosf('), 1)
            self.assertLess(code.index('void hipvk_sincosf('), code.index('float hipvk_fast_sinf('))
            self.assertIn('hipvk_sincosf(v_x, v_s, v_c);', code)

    @patch.object(hipvk, 'compile_shader', return_value=[1])
    def test_fast_math_reachability(self, compile_shader):
        hipvk.translate("""
            __device__ float fast(float x) { return __sinf(x); }
            __global__ void trig(float* p) { p[0] = fast(p[1]); }
            __global__ void other(float* p) { p[0] = expf(p[1]); }
        """)
        trig, other = [call.args[0] for call in compile_shader.call_args_list]
        self.assertIn('void hipvk_sincosf(', trig)
        self.assertLess(trig.index('float hipvk_fast_sinf('), trig.index('float hipvk_fn_fast('))
        self.assertNotIn('hipvk_fast_cosf', trig)
        self.assertNotIn('hipvk_fast_', other)
        self.assertNotIn('hipvk_sincosf', other)

    def test_fast_math_evaluation(self):
        code, info = hipvk.shader(hipvk.arguments('float* p'), """
            unsigned i = 0u;
            float x = 1.25f;
            float s, c;
            __sincosf(p[i++], &s, &c);
            p[5] = __saturatef(__fdividef(__expf(x++), c)) + s;
        """)
        self.assertEqual(code.count('v_i++'), 1)
        self.assertEqual(code.count('v_x++'), 1)
        self.assertIn('hipvk_fast_saturatef(hipvk_fast_fdividef(hipvk_fast_expf(v_x++), v_c))', code)
        self.assertEqual((info.needs_half, info.subgroup_ops, info.static_bytes), (False, 0, 0))

    def test_fast_math_limits(self):
        args = hipvk.arguments('float* p, float x')
        for expr in ['__saturatef()', '__expf(x, x)', '__log2f(x,)', '__sinf(x,x)',
                     '__cosf()', '__fdividef(x)', '__fdividef(,x)', '__powf(x,x,x)',
                     '__sincosf(x, &s)', '__sincosf(x, &s, &s)', '__sincosf(x, &s, &p[0])']:
            with self.subTest(expr=expr), self.assertRaisesRegex(ValueError, expr.split('(')[0]):
                hipvk.shader(args, f'float s, c; {expr};')

    @unittest.skipUnless(shutil.which('clang++'), 'optional Clang HIP validation')
    @patch.object(hipvk, 'compile_shader', return_value=[1])
    def test_fast_math_clang_diagnostics(self, compile_shader):
        for expr in ['__fdividef(x)', '__expf(p)', '__sincosf(x, &s, &i)']:
            with self.subTest(expr=expr), self.assertRaisesRegex(ValueError, 'Clang rejected'):
                hipvk.translate('__global__ void k(float* p, float x) { float s; int i; '
                                + expr + '; }', validate=True)
        compile_shader.assert_not_called()

    def test_special_math(self):
        source = (Path(__file__).parent / 'special_math.hip').read_text()
        self.assertIn('hipError_t special_math', hipvk.translate(source))
        args = hipvk.arguments('float* out, float x')
        code, _ = hipvk.shader(args, """
            float s = 0.0f;
            float c;
            unsigned i = 0u;
            sincosf(out[i++], &s, &c);
            out[1] = expm1f (s) + log1pf (c);
            out[2] = copysignf(x, s);
        """)
        self.assertEqual(code.count('v_i++'), 1)
        self.assertIn('hipvk_sincosf(v_out[hipvk_offset_0 + (v_i++)], v_s, v_c)', code)
        self.assertIn('float hipvk_expm1f(float x)', code)
        self.assertIn('float hipvk_log1pf(float x)', code)
        self.assertIn('float z = x / (2.0 + x);', code)
        self.assertIn('return fma(x * x, p, x);', code)
        plain, _ = hipvk.shader(args, 'out[0] = sinf(x) + cosf(x) + expf(x) + logf(x);')
        self.assertNotIn('hipvk_sincosf', plain)
        self.assertNotIn('hipvk_expm1f', plain)
        self.assertNotIn('hipvk_log1pf', plain)

    def test_special_math_helpers(self):
        source = """
            __device__ float combined(float x) {
                float s, c;
                sincosf(x, &s, &c);
                return log1pf(s) + expm1f(c);
            }
            __global__ void combine(float* p) { p[0] = combined(p[0]); }
        """
        self.assertIn('hipError_t combine', hipvk.translate(source))

    def test_sincos_destinations(self):
        args = hipvk.arguments('float* out, float x')
        for call in [
            'sincosf(x, &s)', 'sincosf(x, &s, &s)', 'sincosf(x, s, &c)',
            'sincosf(x, &out[0], &c)', 'sincosf(x, &s, &x)', 'sincosf(x, &s, &fixed)',
            'sincosf(x, &s, &missing)', 'sincosf(x, &s, &idx)',
        ]:
            with self.subTest(call=call), self.assertRaisesRegex(ValueError, 'sincosf'):
                hipvk.shader(args, 'float s, c; const float fixed = 0.0f; int idx;' + call + ';')

    def test_centered_exp(self):
        args = hipvk.arguments('float* a, float b')
        code, _ = hipvk.shader(args, 'a[0] = expf(__fsub_rn(a[0], b));')
        self.assertIn('precise float d = a - b;', code)
        self.assertIn('exp(hipvk_fsub_rn(', code)
        plain, _ = hipvk.shader(args, 'a[0] = expf(a[0] - b);')
        self.assertNotIn('hipvk_fsub_rn', plain)

    def test_half_native_arithmetic(self):
        args = hipvk.arguments('half* a, const __half* b')
        code, info = hipvk.shader(args, 'a[0] = a[0] + b[0];')
        self.assertEqual(info.half_mask, 3)
        self.assertTrue(info.needs_half)
        self.assertNotIn('hipvk_half_rn', code)
        code, _ = hipvk.shader(args, 'a[0] = __float2half_rn (1.0f);')
        self.assertIn('float16_t hipvk_half_rn(float x)', code)

    @patch.object(hipvk, 'compile_shader', return_value=[0x07230203])
    def test_half_limits(self, compile_shader):
        pointers = ', '.join(f'float* p{i}' for i in range(32))
        for source in [
            '__global__ void f(float* p, __half x) {}',
            '__global__ void f(half* p) { __shared__ half x[8]; }',
            '__global__ void f(half* p) { extern __shared__ __half x[]; }',
            f'__global__ void f({pointers}, half* extra) {{}}',
        ]:
            with self.subTest(source=source), self.assertRaises(ValueError):
                hipvk.translate(source)
        compile_shader.assert_not_called()

    @patch.object(hipvk, 'compile_shader', return_value=[0x07230203])
    def test_subgroup_features(self, compile_shader):
        host = hipvk.translate("""
            __device__ unsigned flip(unsigned x) { return __shfl_xor(x, 1u, 8); }
            __global__ void native(int* a) { a[0] = warpSize; }
            __global__ void plain(int* a) { a[0] = 1; }
            __global__ void combine(unsigned* a) {
                unsigned i = threadIdx.x;
                a[i] = __shfl(flip(a[i]), __shfl_down(i, 1, 16), 4u);
            }
        """)
        native, plain, combine = [call.args[0] for call in compile_shader.call_args_list]
        self.assertIn('gl_SubgroupSize', native)
        self.assertNotIn('subgroupShuffle', native)
        self.assertNotIn('#extension', plain)
        self.assertIn('gl_SubgroupInvocationID', combine)
        self.assertNotIn('gl_SubgroupID', combine)
        self.assertIn('hipvk_lane_xor_8', combine)
        self.assertIn('hipvk_lane_down_16', combine)
        self.assertIn('hipvk_lane_index_4', combine)
        self.assertEqual(combine.count('subgroupShuffle('), 3)
        self.assertRegex(host, r'false, 1u, 0u,\s*0u, 0u\);')
        self.assertRegex(host, r'false, 0u, 0u,\s*0u, 0u\);')
        self.assertRegex(host, r'false, 17u, 16u,\s*0u, 0u\);')

    @patch.object(hipvk, 'compile_shader', return_value=[0x07230203])
    def test_vote_lowering(self, compile_shader):
        host = hipvk.translate("""
            __device__ int some(unsigned i) { return __any(i == 0u); }
            __global__ void plain(int* out) { out[0] = 1; }
            __global__ void together(unsigned* out) {
                unsigned i = threadIdx.x;
                const unsigned long long bits = __ballot(some(i) != 0);
                out[i] = unsigned(bits) ^ uint32_t(bits >> 32);
                out[i] += unsigned(__all(unsigned(bits >> 32u) == 0u));
            }
        """)
        plain, code = [call.args[0] for call in compile_shader.call_args_list]
        self.assertNotIn('subgroup', plain)
        self.assertIn('GL_KHR_shader_subgroup_vote : require', code)
        self.assertIn('GL_KHR_shader_subgroup_ballot : require', code)
        self.assertNotIn('shader_explicit_arithmetic_types_int64', code)
        self.assertIn('int(subgroupAny(bool(v_i == 0u)))', code)
        self.assertIn('uvec2 v_bits = subgroupBallot(bool(hipvk_fn_some(v_i) != 0)).xy', code)
        self.assertIn('uint(v_bits.x) ^ uint(v_bits.y)', code)
        self.assertIn('subgroupAll(bool(uint(v_bits.y) == 0u))', code)
        self.assertRegex(host, r'false, 11u, 0u,\s*0u, 0u\);')

    @patch.object(hipvk, 'compile_shader', return_value=[1])
    def test_memory_fences(self, compile_shader):
        source = (Path(__file__).parent / 'fences.hip').read_text()
        for validate in ([False, True] if shutil.which('clang++') else [False]):
            compile_shader.reset_mock()
            hipvk.translate(source, validate=validate)
            block, device = [call.args[0] for call in compile_shader.call_args_list]
            self.assertEqual(block.count('groupMemoryBarrier();'), 2)
            self.assertEqual(block.count('barrier();'), 1)
            self.assertNotIn('hipvk_device_fence', block)
            self.assertEqual(device.count('hipvk_device_fence();'), 2)
            self.assertEqual(device.count('memoryBarrierBuffer();'), 1)
            self.assertEqual(device.count('memoryBarrierShared();'), 1)
            self.assertNotIn('barrier();', device)
            self.assertEqual(device.count('coherent buffer'), 3)
        args = hipvk.arguments('const unsigned* in, unsigned* out')
        code, info = hipvk.shader(args, 'if (in[0] != 0u) __threadfence();')
        self.assertIn('coherent readonly buffer', code)
        self.assertEqual((info.static_bytes, info.dynamic, info.subgroup_ops), (0, False, 0))
        plain, _ = hipvk.shader(args, 'out[0] = in[0];')
        self.assertNotIn('coherent', plain)
        self.assertNotIn('memoryBarrier', plain)

    def test_fence_spirv(self):
        # Check actual scope and storage-class operands independently of
        # compiler-assigned IDs. A fence alone must never rendezvous lanes.
        args = hipvk.arguments('unsigned* out')
        for fence in ('__threadfence_block', '__threadfence'):
            code, _ = hipvk.shader(args, f'out[0] = 1u; {fence}();')
            words = hipvk.compile_shader(code)
            constants, barriers = {}, []
            pos = 5
            while pos < len(words):
                length, op = words[pos] >> 16, words[pos] & 0xffff
                self.assertGreater(length, 0)
                self.assertNotEqual(op, 224)  # OpControlBarrier
                if op == 43:  # OpConstant
                    constants[words[pos + 2]] = words[pos + 3]
                if op == 225:  # OpMemoryBarrier
                    barriers.append((constants[words[pos + 1]], constants[words[pos + 2]]))
                pos += length
            # Scope Device=1, Workgroup=2. Require AcquireRelease (8)
            # for UniformMemory (0x40, SSBOs) and WorkgroupMemory (0x100).
            scope = 2 if fence == '__threadfence_block' else 1
            self.assertTrue(any(s == scope and (bits & 0x48) == 0x48
                                for s, bits in barriers), (fence, barriers))
            self.assertTrue(any(s in (scope, 2) and (bits & 0x108) == 0x108
                                for s, bits in barriers), (fence, barriers))

    def test_memory_fence_rejections(self):
        args = hipvk.arguments('unsigned* out')
        for name in ('__threadfence_block', '__threadfence'):
            for params in ('1', '0, 2'):
                with self.subTest(name=name, params=params), self.assertRaisesRegex(ValueError, 'no arguments'):
                    hipvk.shader(args, f'{name}({params});')
            with self.assertRaisesRegex(ValueError, 'requires a call'):
                hipvk.shader(args, name + ';')
            with self.assertRaisesRegex(ValueError, 'barriers'):
                hipvk.lower_helper('f', 'int', [], name + '(); return 1;', {})
        with self.assertRaisesRegex(ValueError, '__threadfence_system'):
            hipvk.shader(args, '__threadfence_system();')

    def test_block_votes(self):
        source = (Path(__file__).parent / 'block_vote.hip').read_text()
        kernels = []
        hipvk.compile_kernels(source, lambda name, args, words, info: kernels.append(info))
        self.assertEqual(len(kernels), 1)
        self.assertEqual(kernels[0].static_bytes, 4 * (120 + 1))
        self.assertEqual(kernels[0].subgroup_ops, 0)
        self.assertEqual(kernels[0].min_warp_size, 0)

    def test_block_vote_barriers(self):
        args = hipvk.arguments('int* result, const unsigned* input')
        code, info = hipvk.shader(args, """
            extern __shared__ int scratch[];
            unsigned i = threadIdx.x;
            int visits = 0;
            int total = __syncthreads_count(++visits);
            int any = __syncthreads_or(input[i]);
            int all = __syncthreads_and(total > 0);
            result[i] = total + any + all;
        """)
        self.assertEqual((info.static_bytes, info.dynamic), (4, True))
        self.assertEqual(code.count('shared uint hipvk_vote_total;'), 1)
        self.assertEqual(code.count('++v_visits'), 1)
        self.assertIn('gl_LocalInvocationIndex == 0u', code)
        self.assertIn('coherent readonly buffer', code)
        self.assertIn('coherent buffer', code)
        self.assertRegex(code, r'groupMemoryBarrier\(\);\s*barrier\(\);')
        self.assertRegex(code, r'barrier\(\);\s*uint result = hipvk_vote_total;\s*barrier\(\);')
        self.assertNotIn('subgroup', code)
        plain, info = hipvk.shader(args, 'result[0] = int(input[0]);')
        self.assertEqual(info.static_bytes, 0)
        self.assertNotIn('hipvk_vote_total', plain)
        self.assertNotIn('coherent', plain)

    def test_block_vote_rejections(self):
        for name in hipvk.BLOCK_VOTES:
            for args in ['', '1, 0']:
                with self.subTest(name=name, args=args), self.assertRaisesRegex(ValueError, 'predicate'):
                    hipvk.shader(hipvk.arguments('int* x'), f'x[0] = {name}({args});')
            helper = f'__device__ int f(int x) {{ return {name}(x); }}'
            with self.assertRaisesRegex(ValueError, 'barriers'):
                hipvk.translate(helper + '__global__ void k(int* x) { x[0] = f(1); }')
        with self.assertRaisesRegex(ValueError, 'static shared storage exceeds'):
            hipvk.shader(hipvk.arguments('int* x'), """
                __shared__ int tile[1073741823];
                x[0] = __syncthreads_count(1);
            """)

    def test_while_and_loop_control(self):
        source = """
            __global__ void loops(unsigned* out, unsigned limit) {
                unsigned i = 0u;
                bool running = true;
                do {
                    ++i;
                    if (i < 3u) continue;
                    running = false;
                } while (running);
                while (true) {
                    if (++i >= limit) break;
                }
                out[threadIdx.x] = i;
            }
        """
        self.assertIn('hipError_t loops', hipvk.translate(source))

    def test_vote_rejections(self):
        args = hipvk.arguments('int* out')
        for body in ['out[0] = __all();', 'out[0] = __any(1, 0);',
                     'uint64_t m = __ballot(1); out[0] = int(m >> 16);',
                     'uint64_t m = __ballot(1) >> 16;',
                     'out[0] = __ballot_sync(0xffffffffu, 1);']:
            with self.subTest(body=body), self.assertRaises(ValueError):
                hipvk.shader(args, body)

    def test_shuffle_rejections(self):
        args = hipvk.arguments('int* a, int w')
        for call in [
            '__shfl(a[0])', '__shfl(a[0], 1, 2, 3)', '__shfl(a[0], 0, 0)',
            '__shfl_xor(a[0], 1, 3)', '__shfl_down(a[0], 1, 256)',
            '__shfl_up(a[0], 1, w)', '__shfl(a[0], 0, warpSize / 2)',
            '__shfl_sync(0xffffffffu, a[0], 1)', '__shfl_up(a[0], 1, )',
        ]:
            with self.subTest(call=call), self.assertRaises(ValueError):
                hipvk.shader(args, f'a[0] = {call};')

    @patch.object(hipvk, 'compile_shader', return_value=[1])
    def test_complex_math(self, compile_shader):
        source = (Path(__file__).parent / 'complex_math.hip').read_text()
        for validate in ([False, True] if shutil.which('clang++') else [False]):
            host = hipvk.translate(source, validate=validate)
            code = compile_shader.call_args.args[0]
            self.assertIn('const hipFloatComplex* input, hipComplex* output', host)
            self.assertIn('3u, 0u);', host)
            self.assertIn('readonly buffer B0 { vec2 v_input[];', code)
            self.assertIn('buffer B1 { vec2 v_output[];', code)
            self.assertIn('vec2 v_b = vec2(1.5f, -0.75f);', code)
            for name in hipvk.COMPLEX_OPS:
                self.assertEqual(f'hipvk_complex_{name}(vec2 a' in code, name.startswith('hip'))
            self.assertIn('sqrt(dot(a, a))', code)
            self.assertIn('a.x*b.x - a.y*b.y', code)
        cuda = source.replace('hipCsqabsf(a)', '0.f').replace('hipC', 'cuC').replace('hipFloatComplex', 'cuFloatComplex')
        hipvk.translate(cuda, validate=bool(shutil.which('clang++')))
        code = compile_shader.call_args.args[0]
        for name in hipvk.COMPLEX_OPS:
            self.assertEqual(f'hipvk_complex_{name}(vec2 a' in code, name.startswith('cu'))
        args = hipvk.arguments('const hipComplex a[], hipFloatComplex* out')
        code, info = hipvk.shader(args, """
            unsigned i = 0u;
            out[0] = hipCmulf(hipConjf(a[i++]), make_hipComplex(2.0f, 1.0f));
        """)
        self.assertEqual((info.vec2_mask, info.vec4_mask, info.needs_half), (3, 0, False))
        self.assertEqual(code.count('v_i++'), 1)
        self.assertNotIn('hipvk_complex_hipCdivf', code)
        self.assertNotIn('hipvk_complex_hipCabsf', code)

    def test_complex_rejections(self):
        for signature in ('hipComplex x, float* out', 'hipDoubleComplex* x'):
            with self.subTest(signature=signature), self.assertRaises(ValueError):
                hipvk.arguments(signature)
        args = hipvk.arguments('hipFloatComplex* a')
        for call in ('hipCrealf()', 'hipCimagf(a[0], a[1])', 'hipConjf(a[0],)',
                     'hipCaddf(a[0])', 'hipCmulf(a[0], a[1], a[2])', 'hipCfmaf(a[0], a[1])',
                     'make_hipComplex(1.0f)', 'make_hipFloatComplex(1.0f, 2.0f, 3.0f)'):
            with self.subTest(call=call), self.assertRaises(ValueError):
                hipvk.shader(args, call + ';')
        with self.assertRaisesRegex(ValueError, 'vector shared arrays'):
            hipvk.shader(args, '__shared__ hipComplex tile[2];')

    def test_vector_layout_and_swizzles(self):
        args = hipvk.arguments('const float2* a, unsigned n, int4* b, uint2* c, half* h, float4* d')
        source, info = hipvk.shader(args, """
            float2 t = a[0].yx;
            float4 v = make_float4(t.x, t.y, t.y, t.x);
            v.xy = v.yx;
            d[0] = v.wzyx;
        """)
        self.assertEqual((info.half_mask, info.vec2_mask, info.vec4_mask), (8, 5, 18))
        self.assertIn('readonly buffer B0 { vec2 v_a[];', source)
        self.assertIn('buffer B1 { ivec4 v_b[];', source)
        self.assertIn('buffer B2 { uvec2 v_c[];', source)
        self.assertIn('vec2 v_t = v_a[hipvk_offset_0 + (0)].yx;', source)
        self.assertIn('vec4 v_v = vec4(v_t.x, v_t.y, v_t.y, v_t.x);', source)
        self.assertIn('v_v.xy = v_v.yx;', source)
        self.assertIn('v_d[hipvk_offset_4 + (0)] = v_v.wzyx;', source)
        self.assertIn('5u, 18u);', hipvk.wrapper('test', args, [1], info))

    @patch.object(hipvk, 'compile_shader', return_value=[0x07230203])
    def test_vector_rejections(self, compile_shader):
        pointers = ', '.join(f'float* p{i}' for i in range(32))
        for source in [
            '__global__ void f(float2* a, int4 b) {}',
            '__global__ void f(float2* a) { __shared__ uint2 tmp[8]; }',
            '__global__ void f(float3* a) {}',
            '__global__ void f(uint4* a) { a[0] = make_uint4(1u, 2u); }',
            '__global__ void f(int2* a) { a[0] = make_int2(1, 2, 3); }',
            '__global__ void f(int2* a) { atomicAdd(&a[0], 2); }',
            f'__global__ void f({pointers}, float4* extra) {{}}',
        ]:
            with self.subTest(source=source), self.assertRaises(ValueError):
                hipvk.translate(source)
        compile_shader.assert_not_called()

    @patch.object(hipvk, 'compile_shader', return_value=[1])
    def test_readonly_loads(self, compile_shader):
        source = (Path(__file__).parent / 'ldg.hip').read_text()
        for validate in ([False, True] if shutil.which('clang++') else [False]):
            host = hipvk.translate(source, validate=validate)
            self.assertNotIn('__ldg', host)
            code = compile_shader.call_args.args[0]
            self.assertNotIn('__ldg', code)
            self.assertEqual(code.count('readonly buffer'), 3)
            self.assertIn('v_input[hipvk_offset_0 + (v_order[hipvk_offset_1 + (v_i)])]', code)
            self.assertIn('v_input[hipvk_offset_0 + ((v_i + 1u) % v_n)]', code)
            self.assertIn('v_weights[hipvk_offset_2 + (v_i)]', code)
            self.assertIn('v_input[hipvk_offset_0 + (0)]', code)

    def test_readonly_load_offsets(self):
        args = hipvk.arguments('const uint32_t* data, unsigned* out')
        code, info = hipvk.shader(args, """
            unsigned i = threadIdx.x;
            unsigned x = __ldg(&data[i++]);
            out[i] = __ldg(data + ((i + 3u) & 7u)) + x;
        """)
        self.assertEqual(code.count('v_i++'), 1)
        self.assertIn('v_data[hipvk_offset_0 + (((v_i + 3u) & 7u))]', code)
        self.assertEqual(info.static_bytes, 0)

    def test_readonly_load_limits(self):
        args = hipvk.arguments('const float* data, float* out, const int2* v, const half* h')
        for expr in [
            '__ldg()', '__ldg(data, 0)', '__ldg(data[0])', '__ldg(&data)', '__ldg(&data[])',
            '__ldg(&data[0][1])', '__ldg(&data[0] + 1)', '__ldg(data + )', '__ldg(data++)',
            '__ldg(data + i << 1)', '__ldg(data + i & 3)', '__ldg(&data[0])++', '++__ldg(data)',
            '__ldg(out)', '__ldg(&out[0])', '__ldg(v)', '__ldg(h)', '__ldg(&tmp[0])',
            '__ldg(&tile[0])', '__ldg(data) = 2.0f', '__ldg(&data[0]) += 1.0f',
        ]:
            with self.subTest(expr=expr), self.assertRaisesRegex(ValueError, '__ldg'):
                hipvk.shader(args, '__shared__ int tile[4]; int tmp[4]; unsigned i = 1u; '
                             + 'out[0] = ' + expr + ';')

    @patch.object(hipvk, 'compile_shader', return_value=[1])
    def test_array_and_restricted_parameters(self, compile_shader):
        source = (Path(__file__).parent / 'array_params.hip').read_text()
        for validate in ([False, True] if shutil.which('clang++') else [False]):
            compile_shader.reset_mock()
            host = hipvk.translate(source, validate=validate)
            self.assertIn('const float* input, float* output, int n)', host)
            self.assertIn('float const* __restrict__ x, const float* __restrict y', host)
            self.assertIn('{input, output}, {aurora::bits(n)}', host)
            self.assertIn('{x, y, out}, {aurora::bits(n)}', host)
            affine, combine = [call.args[0] for call in compile_shader.call_args_list]
            self.assertIn('readonly buffer B0 { float v_input[];', affine)
            self.assertIn('v_input[hipvk_offset_0 + (v_i)]', affine)
            self.assertEqual(combine.count('readonly buffer'), 2)
            self.assertNotIn('restrict', combine)
            self.assertIn('v_out[hipvk_offset_2 + (v_i)]', combine)

    @patch.object(hipvk, 'compile_shader', return_value=[1])
    def test_array_parameter_deduction(self, compile_shader):
        source = """
            template<class T> __global__ void copy(T const src[64], T dst[]) {
                dst[threadIdx.x] = src[threadIdx.x];
            }
            template<class T> __global__ void update(T* __restrict__ a) { a[0] += T(1); }
            void run(const int* x, int* __restrict y) {
                copy<<<1,64>>>(x, y);
                update<<<1,64>>>(y);
            }
        """
        host = hipvk.translate(source, validate=bool(shutil.which('clang++')))
        self.assertIn('hipvk_deduce_copy<int>', host)
        self.assertIn('hipvk_deduce_update<int>', host)
        self.assertEqual(compile_shader.call_count, 2)

    def test_array_parameter_abi(self):
        array = hipvk.arguments('half const in[], unsigned n, int2 x[64u], float out[ 1 ]')
        pointer = hipvk.arguments('const half* in, unsigned n, int2* x, float* out')
        self.assertEqual(array, pointer)
        code, info = hipvk.shader(array, 'out[0] = __half2float(in[0]) + float(x[0].x);')
        self.assertEqual((info.static_bytes, info.half_mask, info.vec2_mask), (0, 1, 2))
        self.assertEqual(code.count(' buffer B'), 3)

    def test_array_parameter_limits(self):
        for bad in ['float* a[]', 'float a[][2]', 'float a[0]', 'float a[n]', 'float a[2 + 2]',
                    'float __restrict__ a', 'float __restrict a[]', 'float* __restrict__',
                    'float __restrict__ *a', 'const float const* a', 'float* __restrict __restrict__ a']:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                hipvk.arguments('int* data, ' + bad)
        with self.assertRaisesRegex(ValueError, 'scalar arguments'):
            hipvk.arguments('const float values[]', helper=True)

    def test_pointer_subscripts(self):
        args = hipvk.arguments('int* out, unsigned n, const int* idx, unsigned* bins')
        source, _ = hipvk.shader(args, '''
            __shared__ int tmp[16];
            unsigned i = threadIdx.x;
            out[i < n ? idx[tmp[i]] : 0] += 1;
            atomicAdd(&bins[idx [i] & 3], 0xFU ^ 3u);
        ''')
        self.assertIn('v_out[hipvk_offset_0 + (v_i < v_n ? '
                      'v_idx[hipvk_offset_1 + (v_tmp[v_i])] : 0)] += 1;', source)
        self.assertIn('atomicAdd(v_bins[hipvk_offset_2 + (v_idx[hipvk_offset_1 + (v_i)] & 3)], '
                      '0xFU ^ 3u);', source)
        self.assertNotIn('restrict', source)
        for invalid in ['out[0 = 1;', 'out[0]] = 1;', '(out + 1)[0] = 1;',
                        '__shared__ int out[2];', '{ int out[2]; }']:
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                hipvk.shader(args, invalid)

    def test_argument_order_and_builtins(self):
        args = hipvk.arguments('float scale, const float *a, unsigned int n, float* out')
        source, info = hipvk.shader(args, """
            const unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
            if (i < n) out[i] = scale * a[i];
        """)
        self.assertIn('binding=0) readonly buffer B0 { float v_a[];', source)
        self.assertIn('binding=1) buffer B1 { float v_out[];', source)
        self.assertIn('float v_scale;\n    uint v_n;\n    uint hipvk_offset_0;\n'
                      '    uint hipvk_offset_1;', source)
        self.assertIn('uint v_i = gl_WorkGroupID.x * gl_WorkGroupSize.x + gl_LocalInvocationID.x;', source)
        self.assertIn('v_out[hipvk_offset_1 + (v_i)] = v_scale * v_a[hipvk_offset_0 + (v_i)];', source)
        self.assertEqual((info.static_bytes, info.dynamic), (0, False))
        host = hipvk.wrapper('scale_copy', args, [0x07230203], info)
        self.assertIn('{a, out}, {aurora::bits(scale), aurora::bits(n)}', host)
        self.assertIn('0x07230203', host)
        self.assertRegex(host, r'0, false, true, 0u,\s*false, 0u, 0u,\s*0u, 0u\);')

    @patch.object(hipvk, 'compile_shader', return_value=[1])
    def test_host_preserved_and_nested_braces(self, compile_shader):
        host = '// __global__ fake\nconst char *s = "__global__";\n'
        kernel = '__global__ void f(float* a) { /* } */ if (gridDim.y > 0) { a[0] = 1.0f; } }'
        out = hipvk.translate(host + kernel + '\n' + kernel.replace('void f', 'void g'))
        self.assertIn(host, out)
        self.assertIn('inline hipError_t f(', out)
        self.assertIn('inline hipError_t g(', out)
        self.assertEqual(compile_shader.call_count, 2)
        shader = compile_shader.call_args.args[0]
        self.assertIn('uint hipvk_offset_0;', shader)
        self.assertIn('gl_NumWorkGroups.y', shader)

    def test_atomic_targets_and_results(self):
        args = hipvk.arguments('int* a, unsigned* b, const int* idx')
        code, info = hipvk.shader(args, """
            __shared__ int cells[2][3];
            extern __shared__ unsigned values[];
            int old = atomicCAS(&a[idx[0]], -1, atomicExch(&cells[1][2], 4));
            old = atomicSub(a, -2147483647 - 1);
            unsigned v = atomicSub(&b[1], 2u);
            atomicXor(values, v);
        """)
        self.assertEqual((info.static_bytes, info.dynamic), (24, True))
        self.assertIn('int v_old = atomicCompSwap(v_a[hipvk_offset_0 + '
                      '(v_idx[hipvk_offset_2 + (0)])], -1, atomicExchange(v_cells[1][2], 4))', code)
        self.assertIn('atomicAdd(v_a[hipvk_offset_0 + (0)], int(0u - uint(-2147483647 - 1)))', code)
        self.assertIn('atomicAdd(v_b[hipvk_offset_1 + (1)], 0u - uint(2u))', code)
        self.assertIn('atomicXor(v_values[0], v_v)', code)

    @patch.object(hipvk, 'compile_shader', return_value=[1])
    def test_atomic_counters(self, compile_shader):
        source = (Path(__file__).parent / 'atomics.hip').read_text()
        for validate in ([False, True] if shutil.which('clang++') else [False]):
            compile_shader.reset_mock()
            kernels = {}
            hipvk.compile_kernels(source, lambda name, args, words, info:
                                  kernels.update({name: info.static_bytes}), validate=validate)
            self.assertEqual(kernels['counter_limits'], 0)
            self.assertEqual(kernels['counter_tickets'], 8)
            signed, unsigned, tickets, limits, concurrent = [
                call.args[0] for call in compile_shader.call_args_list]
            for code in (signed, unsigned, tickets):
                self.assertNotIn('hipvk_atomicInc_', code)
                self.assertNotIn('hipvk_atomicDec_', code)
            self.assertEqual(limits.count('uint hipvk_atomicInc_state('), 1)
            self.assertEqual(limits.count('uint hipvk_atomicDec_state('), 1)
            self.assertEqual(limits.count('v_index++'), 1)
            self.assertEqual(limits.count('v_limit++'), 1)
            self.assertIn('expected >= limit ? 0u : expected + 1u', limits)
            self.assertIn('(expected == 0u || expected > limit) ? limit : expected - 1u', limits)
            self.assertEqual(limits.count('while (observed != expected);'), 2)
            self.assertEqual(limits.count('return expected;'), 2)
            self.assertEqual(limits.count('atomicCompSwap(v_state[hipvk_offset_0 + i0],'), 2)
            self.assertEqual(concurrent.count('atomicCompSwap(v_local[i0][i1],'), 2)
            self.assertIn('atomicCompSwap(v_counter[hipvk_offset_0 + i0],', concurrent)
            self.assertLess(concurrent.index('shared uint v_local'),
                            concurrent.index('uint hipvk_atomicInc_local'))

    def test_atomic_counter_addresses(self):
        args = hipvk.arguments('uint32_t* state, const unsigned* ids, unsigned* out')
        code, info = hipvk.shader(args, """
            extern __shared__ unsigned bins[];
            unsigned lane = threadIdx.x;
            out[lane] = atomicDec(&state[ids[lane]], atomicInc(bins, 17u));
        """)
        self.assertEqual((info.static_bytes, info.dynamic, info.subgroup_ops), (0, True, 0))
        self.assertIn('atomicCompSwap(v_bins[i0], expected, desired)', code)
        self.assertIn('hipvk_atomicDec_state(uint(v_ids[hipvk_offset_1 + (v_lane)]), '
                      'uint(hipvk_atomicInc_bins(uint(0), uint(17u))))', code)
        self.assertNotIn('hipvk_atomicInc_state', code)
        self.assertNotIn('hipvk_atomicDec_bins', code)

    def test_atomic_counter_limits(self):
        args = hipvk.arguments('unsigned* a, int* b, const unsigned* c, float* f, uint2* v')
        for name in ('atomicInc', 'atomicDec'):
            for operands in ['a', 'a, 2u, 3u', 'b, 2u', '&c[0], 2u', 'f, 2u', 'v, 2u',
                             'a + 1, 2u', '&private_array[0], 2u', '&tile[0], 2u',
                             '&tile[0][2], 2u', '&tile[-1][1], 2u', 'tile, 2u']:
                with self.subTest(name=name, operands=operands), self.assertRaises(ValueError):
                    hipvk.shader(args, '__shared__ unsigned tile[1][2]; unsigned private_array[1]; '
                                 + f'{name}({operands});')

    def test_float_atomic_storage(self):
        args = hipvk.arguments('const float* src, float* out, const unsigned* ids, float* state')
        code, info = hipvk.shader(args, """
            unsigned index = 0u;
            float step = src[0];
            state[0] = src[1];
            out[0] = atomicAdd(&state[ids[index++]], step++);
            out[1] = atomicAdd(state, -0.5f);
            state[2] = state[0] * step;
        """)
        self.assertEqual((info.static_bytes, info.needs_half, info.subgroup_ops), (0, False, 0))
        self.assertEqual(code.count('layout(std430,'), 4)
        self.assertIn('readonly buffer B0 { float v_src[];', code)
        self.assertIn('buffer B1 { float v_out[];', code)
        self.assertIn('coherent buffer B3 { uint v_state[];', code)
        self.assertIn('uint index = hipvk_offset_3 + element;', code)
        self.assertIn('uintBitsToFloat(v_state[hipvk_offset_3 + (0)])', code)
        self.assertIn('v_state[hipvk_offset_3 + (0)] = floatBitsToUint(', code)
        self.assertIn('v_ids[hipvk_offset_2 + (v_index++)]', code)
        self.assertEqual(code.count('v_index++'), 1)
        self.assertEqual(code.count('v_step++'), 1)
        self.assertEqual(code.count('atomicCompSwap('), 1)
        self.assertIn('while (observed != expected);', code)
        self.assertIn('return uintBitsToFloat(expected);', code)
        plain, _ = hipvk.shader(args, 'state[0] += src[0];')
        self.assertIn('buffer B3 { float v_state[];', plain)
        self.assertNotIn('atomicCompSwap', plain)

    def test_float_atomic_capabilities(self):
        source = (Path(__file__).parent / 'float_atomic.hip').read_text()
        kernels = []

        def inspect(name, args, words, info):
            pos = 5
            while pos < len(words):
                if words[pos] & 0xffff == 17:
                    self.assertEqual(words[pos + 1], 1)  # Only OpCapability Shader.
                pos += words[pos] >> 16
            kernels.append(name)

        hipvk.compile_kernels(source, inspect)
        self.assertEqual(kernels, ['tickets', 'mixed'])

    def test_shared_float_atomic(self):
        args = hipvk.arguments('float* out')
        code, info = hipvk.shader(args, '''
            __shared__ float totals[4];
            extern __shared__ unsigned raw[];
            extern __shared__ float x[];
            extern __shared__ float y[];
            unsigned i = 0u;
            totals[0] = 0.f;
            raw[0] = 0u;
            out[0] = atomicAdd(&x[i++], 1.f);
            out[1] = atomicAdd(y, atomicAdd(totals, 2.f));
            out[2] = totals[0] + x[0];
        ''')
        self.assertTrue(info.dynamic)
        self.assertEqual(info.static_bytes, 16)
        self.assertEqual(code.count('atomicCompSwap('), 2)
        self.assertEqual(code.count('v_i++'), 1)
        self.assertEqual(code.count('hipvk_atomic_add_raw('), 3)

    @patch.object(hipvk, 'compile_shader', return_value=[1])
    def test_shared_tile_atomics(self, compile_shader):
        source = (Path(__file__).parent / 'shared_tile.hip').read_text()
        for validate in ([False, True] if shutil.which('clang++') else [False]):
            host = hipvk.translate(source, validate=validate)
            code = compile_shader.call_args.args[0]
            self.assertIn('40, false, true,', host)
            self.assertIn('shared uint v_tile[2][5];', code)
            self.assertEqual(code.count('v_r++'), 2)
            self.assertEqual(code.count('v_c++'), 2)
            self.assertIn('atomicCompSwap(v_tile[index][i1], expected, desired)', code)
            self.assertIn('atomicExchange(v_tile[uint(v_r++)][uint(v_c++)]', code)
            self.assertIn('uintBitsToFloat(v_tile[(v_row)][(v_col)])', code)
            self.assertIn('v_tile[(v_row)][(v_col)] = floatBitsToUint(', code)

    def test_shared_atomic_nested_indices(self):
        args = hipvk.arguments('float* out, const unsigned* ids')
        code, info = hipvk.shader(args, """
            __shared__ float a[2][3][4];
            unsigned i = 0u;
            unsigned j = 0u;
            unsigned k = 0u;
            float val = 1.0f;
            a[0][ids[i++]][0] = 0.0f;
            out[0] = atomicAdd(&a[ids[j++]][1][k++], val++);
            out[1] = a[0][1][ids[unsigned(a[1][2][3])]];
        """)
        self.assertEqual((info.static_bytes, info.dynamic), (96, False))
        for name in ('i', 'j', 'k', 'val'):
            self.assertEqual(code.count(f'v_{name}++'), 1)
        self.assertIn('atomicCompSwap(v_a[index][i1][i2]', code)
        self.assertIn('v_a[(0)][(v_ids[hipvk_offset_1 + (v_i++)])][(0)] = floatBitsToUint(', code)
        self.assertIn('uintBitsToFloat(v_a[(1)][(2)][(3)])', code)
        code, _ = hipvk.shader(args, """
            __shared__ float tile[2][4];
            out[0] = atomicExch(&tile[0][1], -0.0f);
        """)
        self.assertNotIn('atomicCompSwap', code)
        self.assertIn('atomicExchange(v_tile[uint(0)][uint(1)]', code)

    def test_float_exchange(self):
        args = hipvk.arguments('float* out, float* state')
        code, _ = hipvk.shader(args, 'unsigned i=0u; out[0] = atomicExch(&state[i++], -0.f);')
        self.assertEqual(code.count('v_i++'), 1)
        self.assertIn('uintBitsToFloat(atomicExchange(v_state[hipvk_offset_1 + uint(v_i++)]', code)
        self.assertNotIn('atomicCompSwap', code)

    def test_float_atomic_rejections(self):
        args = hipvk.arguments('const float* src, float* a')
        for statement in [
            'atomicAdd(src, 1.0f);',
            '__shared__ float tile[1][2]; atomicAdd(&tile[0], 1.0f);',
            '__shared__ float tile[1][2]; atomicExch(&tile[0][2], 1.0f);',
            '__shared__ float tile[1][2]; atomicAdd(&tile[0][0], 1.0f); tile[0][1]++;',
            '__shared__ float tile[1][2]; atomicExch(&tile[0][1], 1.0f); tile[0][1] *= 2.f;',
            '__shared__ float tile[1][2]; atomicAdd(tile, 1.0f);',
            '__shared__ float tile[1]; atomicAdd(&tile[1], 1.0f);',
            'atomicExch(src, 0.0f);',
            'atomicAdd(a, 1.0f); atomicCAS(a, 0.0f, 1.0f);',
            'atomicAdd(a, 1.0f); a[0] += 2.0f;',
            'atomicAdd(a, 1.0f); a[0]++;',
            'atomicAdd(a, 1.0f); float x = a[0] = 1.0f;',
        ]:
            with self.subTest(statement=statement), self.assertRaises(ValueError):
                hipvk.shader(args, statement)

    def test_atomic_rejections(self):
        args = hipvk.arguments('int* a, const unsigned* b, float* c, half* h')
        for call in [
            'atomicMin(&b[1], 1u)', 'atomicMax(c, 2)', 'atomicAdd(&h[0], 1)',
            'atomicSub(a + 1, 1)', 'atomicCAS(a, 1)', 'atomicCAS(a, 2, 3, 4)',
            'atomicOr(a[1], 2)', 'atomicAnd(&a[1] + a[0], 1)', 'atomicXor(&a[], 1)',
            'atomicExch(&scratch[0], 2)', 'atomicMax(&scratch[0][1][0], 1)',
            'atomicMin(&local[0], 1)', 'atomicInc(a, 1)',
        ]:
            with self.subTest(call=call), self.assertRaisesRegex(ValueError, 'atomic|address|pointer'):
                hipvk.shader(args, '__shared__ int scratch[2][2]; int local[2]; ' + call + ';')

    def test_integer_products(self):
        source = (Path(__file__).parent / 'bits.hip').read_text()
        kernels = []

        def inspect(name, args, words, info):
            kernels.append(name)
            # OpCapability Int64 (11) would require another device feature.
            pos = 5
            while pos < len(words):
                if words[pos] & 0xffff == 17:
                    self.assertNotEqual(words[pos + 1], 11)
                pos += words[pos] >> 16

        hipvk.compile_kernels(source, inspect)
        self.assertIn('products', kernels)
        args = hipvk.arguments('int* out, unsigned x, unsigned y')
        code, _ = hipvk.shader(args, """
            int i = 1;
            out[0] = __mulhi(++i, -2);
            out[1] = int(__umulhi(x, y));
            out[2] = __mul24(int(x), int(y));
            out[3] = __umul24(x, y);
        """)
        self.assertIn('imulExtended(a, b, hi, lo); return hi;', code)
        self.assertIn('umulExtended(a, b, hi, lo); return hi;', code)
        self.assertEqual(code.count('bitfieldExtract('), 2)
        self.assertEqual(code.count('& 0xffffffu'), 2)
        self.assertEqual(code.count('++v_i'), 1)
        plain, _ = hipvk.shader(args, 'out[0] = 0;')
        self.assertNotIn('mulExtended', plain)
        self.assertNotIn('bitfieldExtract', plain)

    @patch.object(hipvk, 'compile_shader', return_value=[1])
    def test_integer_math(self, compile_shader):
        source = (Path(__file__).parent / 'integer_math.hip').read_text()
        hipvk.translate(source, validate=bool(shutil.which('clang++')))
        code = compile_shader.call_args.args[0]
        self.assertIn('int hipvk_hadd(int a, int b)', code)
        self.assertIn('uint hipvk_urhadd(uint a, uint b)', code)
        self.assertIn('uint hipvk_sad(int a, int b, uint c)', code)
        self.assertIn('uint hipvk_usad(uint a, uint b, uint c)', code)
        self.assertIn('(c >> (4u * i)) & 7u', code)
        self.assertNotIn('int64', code)
        args = hipvk.arguments('unsigned* out')
        code, _ = hipvk.shader(args, """
            unsigned i = 0u;
            out[0] = __byte_perm(__uhadd(i++, 8u), 2u, 0x7654u);
        """)
        self.assertEqual(code.count('v_i++'), 1)
        self.assertNotIn('hipvk_hadd', code)
        self.assertNotIn('hipvk_usad', code)

    @patch.object(hipvk, 'compile_shader', return_value=[1])
    def test_funnel_shifts(self, compile_shader):
        source = (Path(__file__).parent / 'funnel.hip').read_text()
        for validate in ([False, True] if shutil.which('clang++') else [False]):
            hipvk.translate(source, validate=validate)
            code = compile_shader.call_args.args[0]
            self.assertNotIn('int64', code)
            self.assertEqual(code.count('c &= 31u;'), 2)
            self.assertEqual(code.count('if (c >= 32u) return'), 2)
            self.assertEqual(code.count('if (c == 0u) return b;'), 2)
            self.assertEqual(code.count('if (c == 0u) return a;'), 2)
        args = hipvk.arguments('unsigned* out')
        code, _ = hipvk.shader(args, """
            unsigned i = 0u;
            out[0] = __funnelshift_rc(1u, 2u, i++);
        """)
        self.assertEqual(code.count('v_i++'), 1)
        self.assertIn('if (c >= 32u) return b;', code)
        self.assertNotIn('hipvk_funnelshift_l', code)

    @patch.object(hipvk, 'compile_shader', return_value=[1])
    def test_unsigned_bitfields(self, compile_shader):
        source = (Path(__file__).parent / 'bitops.hip').read_text()
        for validate in ([False, True] if shutil.which('clang++') else [False]):
            hipvk.translate(source, validate=validate)
            code = compile_shader.call_args.args[0]
            self.assertIn('uint hipvk_bitinsert_u32(uint a, uint b, uint c, uint d)', code)
            self.assertIn('uint offset = c & 31u; uint width = min(d & 31u, 32u - offset)', code)
            self.assertIn('uint offset = b & 31u; uint width = min(c & 31u, 32u - offset)', code)
            self.assertIn('bitfieldExtract(a, int(offset), int(width))', code)
            self.assertIn('bitfieldInsert(a, b, int(offset), int(width))', code)
            self.assertNotIn('int64', code)
        args = hipvk.arguments('unsigned* out')
        code, _ = hipvk.shader(args, """
            unsigned i = 0u;
            unsigned j = 0u;
            unsigned k = 0u;
            unsigned l = 0u;
            out[4] = __bitinsert_u32(out[i++], __bitextract_u32(out[j++], 4u, 3u), k++, l++);
        """)
        for name in 'ijkl':
            self.assertEqual(code.count(f'v_{name}++'), 1)
        for params in ('', '1,2,3', '1,2,3,', '1,2,3,4,5'):
            with self.subTest(params=params), self.assertRaisesRegex(ValueError, 'four arguments'):
                hipvk.shader(args, f'out[0] = __bitinsert_u32({params});')
        for name in ('__bitinsert_u64', '__bitextract_u64'):
            with self.assertRaisesRegex(ValueError, 'unsupported kernel builtin'):
                hipvk.shader(args, f'out[0] = {name}(1u, 2u, 3u);')

    @patch.object(hipvk, 'compile_shader', return_value=[1])
    def test_packed_dot(self, compile_shader):
        source = (Path(__file__).parent / 'intrinsics.hip').read_text()
        for validate in ([False, True] if shutil.which('clang++') else [False]):
            hipvk.translate(source, validate=validate)
            code = compile_shader.call_args.args[0]
            for kind in ('int', 'uint'):
                self.assertIn(f'{kind} hipvk_mixed_dot({kind} a, {kind} b, {kind} acc, bool saturate)', code)
            self.assertEqual(code.count('bitfieldExtract(a, bit, 4)'), 2)
            self.assertIn('int(uint(acc) + uint(delta))', code)
            self.assertIn('saturate && delta < 0 && result > acc', code)
            self.assertIn('saturate && delta > 0 && result < acc', code)
            self.assertIn('saturate && result < acc ? 0xffffffffu', code)
            self.assertNotIn('int64', code)
        args = hipvk.arguments('unsigned* out')
        code, _ = hipvk.shader(args, """
            unsigned i = 0u;
            unsigned j = 1u;
            unsigned k = 2u;
            unsigned flag = 0u;
            out[4] = amd_mixed_dot(out[i++], out[j++], k++, flag++ != 0u);
        """)
        for name in ('i', 'j', 'k', 'flag'):
            self.assertEqual(code.count(f'v_{name}++'), 1)
        plain, _ = hipvk.shader(args, 'out[0] = 0u;')
        self.assertNotIn('hipvk_mixed_dot', plain)

    @patch.object(hipvk, 'compile_shader', return_value=[1])
    def test_byte_dot(self, compile_shader):
        source = (Path(__file__).parent / 'device_ops.hip').read_text()
        for validate in ([False, True] if shutil.which('clang++') else [False]):
            hipvk.translate(source, validate=validate)
            code = compile_shader.call_args.args[0]
            self.assertIn('hipvk_make_char4(ivec4 v)', code)
            self.assertIn('hipvk_make_uchar4(uvec4 v)', code)
            self.assertEqual(code.count('bitfieldExtract(v, 0, 8)'), 2)
            self.assertEqual(code.count('hipvk_dot_sum(p.x + p.y + p.z + p.w'), 2)
            self.assertIn('hipvk_make_short2(ivec2 v)', code)
            self.assertIn('hipvk_make_ushort2(uvec2 v)', code)
            self.assertEqual(code.count('bitfieldExtract(v, 0, 16)'), 2)
            self.assertIn('hipvk_dot_sum(int(uint(p.x) + uint(p.y)), acc, saturate)', code)
            self.assertIn('hipvk_dot_sum(p.x + p.y, acc, saturate)', code)
            self.assertNotIn('f16vec2', code)
            self.assertNotIn('#extension', code)
        args = hipvk.arguments('int* out')
        code, _ = hipvk.shader(args, """
            int i = 0;
            char4 a = make_char4(i++, -128, 0, 127);
            out[0] = amd_mixed_dot(a, make_char4(1, 2, 3, 4), 0, true);
        """)
        self.assertEqual(code.count('v_i++'), 1)
        plain, _ = hipvk.shader(args, 'out[0] = amd_mixed_dot(1, 2, 3, false);')
        self.assertNotIn('hipvk_char4', plain)
        for name in ('char4', 'uchar4'):
            with self.assertRaisesRegex(ValueError, 'unsupported kernel argument'):
                hipvk.arguments(f'{name}* input')
            for params in ('1, 2, 3', '1, 2, 3,', '1, 2, 3, 4, 5'):
                with self.assertRaisesRegex(ValueError, 'four byte components'):
                    hipvk.shader(args, f'{name} a = make_{name}({params});')

    def test_short_dot(self):
        args = hipvk.arguments('int* out')
        code, info = hipvk.shader(args, """
            int i = -32768;
            int j = 32767;
            short2 x = make_short2(i++, j--);
            out[0] = amd_mixed_dot(x, make_short2(1, -1), 0, true);
        """)
        self.assertEqual((info.vec2_mask, info.vec4_mask, info.needs_half), (0, 0, False))
        self.assertEqual(code.count('v_i++'), 1)
        self.assertEqual(code.count('v_j--'), 1)
        self.assertIn('hipvk_short2 v_x = hipvk_make_short2(ivec2(v_i++, v_j--))', code)
        self.assertNotIn('hipvk_ushort2', code)
        self.assertNotIn('hipvk_char4', code)
        self.assertNotIn('int64', code)
        for name in ('short2', 'ushort2'):
            with self.assertRaisesRegex(ValueError, 'unsupported kernel argument'):
                hipvk.arguments(f'{name}* input')
            for params in ('', '1', '1,', '1, 2, 3'):
                with self.subTest(params=params), self.assertRaisesRegex(ValueError, 'two short components'):
                    hipvk.shader(args, f'{name} a = make_{name}({params});')

    def test_mixed_dot_half_features(self):
        code, info = hipvk.shader(hipvk.arguments('int* x'),
                                  'x[0] = amd_mixed_dot(x[0], x[1], 0, false);')
        self.assertFalse(info.needs_half)
        self.assertNotIn('f16vec2', code)
        code, info = hipvk.shader(hipvk.arguments('half2* a, float* out'),
                                  'out[0] = amd_mixed_dot(a[0], a[1], 1.0f, true);')
        self.assertTrue(info.needs_half)
        self.assertIn('float hipvk_mixed_dot(f16vec2', code)
        self.assertIn('dot(vec2(a), vec2(b)) + acc', code)

    def test_packed_dot_arity(self):
        args = hipvk.arguments('unsigned* out')
        for params in ('', '1, 2, 3', '1, 2, 3,', '1, 2, 3, true, false'):
            with self.subTest(params=params), self.assertRaisesRegex(ValueError, 'amd_mixed_dot requires'):
                hipvk.shader(args, f'out[0] = amd_mixed_dot({params});')

    def test_integer_math_arity(self):
        args = hipvk.arguments('unsigned* out')
        for name in ('__sad', '__usad', '__byte_perm', '__bitextract_u32', '__funnelshift_l', '__funnelshift_lc',
                     '__funnelshift_r', '__funnelshift_rc'):
            for params in ('1, 2', '1, 2,', '1, 2, 3, 4'):
                with self.subTest(name=name, params=params), self.assertRaisesRegex(ValueError, 'three arguments'):
                    hipvk.shader(args, f'out[0] = {name}({params});')

    def test_integer_product_arity(self):
        args = hipvk.arguments('int* out')
        for name in (*hipvk.MULTIPLIES, '__hadd', '__rhadd', '__uhadd', '__urhadd'):
            for params in ['', '1', '1,', '1, 2, 3']:
                with self.subTest(name=name, params=params), self.assertRaisesRegex(ValueError, 'two arguments'):
                    hipvk.shader(args, f'out[0] = {name}({params});')

    def test_local_arrays(self):
        source = (Path(__file__).parent / 'local_array.hip').read_text()
        kernels = []
        hipvk.compile_kernels(source, lambda name, args, words, info:
                              kernels.append((info.static_bytes, info.dynamic)))
        self.assertEqual(kernels, [(0, False)])
        args = hipvk.arguments('float* out, const unsigned* idx')
        code, info = hipvk.shader(args, """
            float raw[3];
            float acc[4] = {0};
            uint32_t slots[3] = {};
            int values[2]{-1, 4,};
            unsigned int pos[2] = {idx[0], idx[1]};
            acc[pos[1]] += float(values[0]);
            out[slots[0]] = acc[0];
        """)
        self.assertIn('float v_raw[3];', code)
        self.assertEqual(code.count('v_raw'), 1)
        self.assertIn('v_acc[0] = float(0);', code)
        self.assertIn('hipvk_fill = 1; hipvk_fill < 4;', code)
        self.assertIn('v_slots[hipvk_fill] = uint(0);', code)
        self.assertIn('v_values[0] = int(-1);', code)
        self.assertIn('v_pos[1] = uint(v_idx[hipvk_offset_1 + (1)]);', code)
        self.assertIn('v_out[hipvk_offset_0 + (v_slots[0])]', code)
        self.assertNotIn('shared ', code)
        self.assertEqual(info.static_bytes, 0)

    def test_local_array_expression_order(self):
        args = hipvk.arguments('int* out')
        code, _ = hipvk.shader(args, """
            int i = 3;
            int a[2] = {i++, i++};
            out[0] = a[1] - a[0];
        """)
        self.assertIn('v_a[0] = int(v_i++);\nv_a[1] = int(v_i++);', code)
        self.assertNotIn('hipvk_fill', code)
        host = hipvk.translate("""
            __device__ float helper(float x) {
                const float terms[3] = {fmaxf(x, 0.0f), x};
                return terms[0] + terms[1] + terms[2];
            }
            __global__ void k(float* out) { out[0] = helper(out[0]); }
        """)
        self.assertIn('hipError_t k', host)

    def test_inferred_extent(self):
        code, _ = hipvk.shader(hipvk.arguments('float* out'), '''
            const float terms[] = {fmaxf(out[1], out[2]), 1.0f,};
            int indices[]{0, 1, 0};
            out[0] = terms[indices[2]];
        ''')
        self.assertIn('float v_terms[2];', code)
        self.assertIn('int v_indices[3];', code)
        self.assertNotIn('hipvk_fill', code)

    def test_local_array_limits(self):
        args = hipvk.arguments('int* out, int n')
        for body in [
            'int a[0];', 'int a[];', 'int a[] = {};', 'int a[]{,};', 'float a[n];', 'int a[2][2];',
            'int a[2] = {{1}, {2}};', 'int a[1] = {1, 2};', 'int a[3] = {1,,2};',
            'float a[2], b[2];', 'const int a[2];', 'half a[2];', 'uint4 a[4];',
            'int a[2] = n;', 'int a[2147483648];',
        ]:
            with self.subTest(body=body), self.assertRaisesRegex(ValueError, 'local array'):
                hipvk.shader(args, body)

    @unittest.skipUnless(shutil.which('clang++'), 'optional Clang HIP validation')
    def test_local_array_filler_validation(self):
        # Clang nests these explicit entries in array_filler. They must
        # receive the same semantic checks as entries of a full list.
        for size in [1, 3]:
            source = '__global__ void k(int* out) { int a[%d] = {(1, 2)}; out[0] = a[0]; }' % size
            with self.subTest(size=size), self.assertRaisesRegex(ValueError, 'comma expressions'):
                hipvk.translate(source, validate=True)

    @patch.object(hipvk, 'compile_shader', return_value=[1])
    def test_fixed_width_kernel(self, compile_shader):
        source = (Path(__file__).parent / 'fixed_width.hip').read_text()
        for validate in ([False, True] if shutil.which('clang++') else [False]):
            host = hipvk.translate(source, validate=validate)
            self.assertIn('const std::int32_t* input, const uint32_t* flags, int32_t* output', host)
            self.assertIn('std::uint32_t* words, int32_t bias, std::uint32_t mask', host)
            self.assertIn('aurora::bits(bias), aurora::bits(mask)', host)
            self.assertIn('256, false, true, 0u', host)
            self.assertIn('std::int32_t *input, *output;', host)
            code = compile_shader.call_args.args[0]
            self.assertNotIn('int32_t', code)
            self.assertNotIn('std::', code)
            self.assertIn('int hipvk_fn_shift_value(int v_value, uint v_lane, int v_bias)', code)
            self.assertIn('int v_bias;\n    uint v_mask;', code)
            self.assertIn('shared int v_values[32];', code)
            self.assertIn('shared uint v_tags[32];', code)
            self.assertIn('int v_pair[2];', code)
            self.assertIn('v_delta < 0 ? v_delta : int(v_tags[v_lane] >> 28u)', code)
            self.assertIn('v_tags[v_mirror] ^ uint(v_pair[0])', code)

    @patch.object(hipvk, 'compile_shader', return_value=[1])
    def test_fixed_width_specializations(self, compile_shader):
        source = """
            template<class T, std::uint32_t N, std::int32_t Bias>
            __global__ void apply(T* data) {
                __shared__ T tile[N];
                std::uint32_t lane = threadIdx.x;
                tile[lane] = data[lane] + T(Bias);
                data[lane] = tile[lane];
            }
            apply<std::int32_t, 8, 3><<<1, 8>>>(a);
            apply<int32_t, 8u, 3><<<1, 8>>>(a);
            apply<int, 8, 3><<<1, 8>>>(a);
            apply<std :: uint32_t, 8, 3><<<1, 8>>>(b);
            apply<unsigned, 8, 3><<<1, 8>>>(b);
        """
        host = hipvk.translate(source, validate=bool(shutil.which('clang++')))
        self.assertEqual(host.count('hipvk_spec_apply_int_8u_3(1,'), 3)
        self.assertEqual(host.count('hipvk_spec_apply_unsigned_8u_3(1,'), 2)
        signed, unsigned = [call.args[0] for call in compile_shader.call_args_list]
        self.assertIn('shared int v_tile[8];', signed)
        self.assertIn('shared uint v_tile[8];', unsigned)

    @patch.object(hipvk, 'compile_shader', return_value=[1])
    def test_fixed_width_aliases(self, compile_shader):
        source = """
            using Signed = std :: int32_t;
            typedef std::uint32_t Index;
            __global__ void shift(const Signed* src, Index* dst) {
                using Value = std::int32_t;
                typedef std :: uint32_t Word;
                constexpr std::uint32_t Width = 4;
                __shared__ Word bytes[Width];
                Index i = threadIdx.x;
                Value value = src[i];
                bytes[i] = (std::uint32_t)static_cast<std::int32_t>(value);
                dst[i] = bytes[i];
            }
        """
        hipvk.translate(source, validate=bool(shutil.which('clang++')))
        code = compile_shader.call_args.args[0]
        self.assertIn('readonly buffer B0 { int v_src[];', code)
        self.assertIn('buffer B1 { uint v_dst[];', code)
        self.assertIn('shared uint v_bytes[4];', code)
        self.assertIn('uint(int(v_value))', code)

    def test_fixed_width_limits(self):
        for spelling in ['int16_t', 'std::uint16_t', 'std::int64_t', 'vendor::int32_t']:
            with self.subTest(spelling=spelling), self.assertRaises(ValueError):
                hipvk.arguments(f'{spelling}* data')
        with self.assertRaisesRegex(ValueError, 'writable unsigned'):
            hipvk.shader(hipvk.arguments('std::int32_t* p'), 'atomicInc(p, 5u);')
        with self.assertRaisesRegex(ValueError, 'out of bounds'):
            hipvk.shader(hipvk.arguments('int32_t* p'),
                         '__shared__ std::int32_t s[4]; p[0] = s[4];')

    def test_workgroup_and_integer_operations(self):
        args = hipvk.arguments('const int* in, unsigned int* out, uint32_t n')
        source, info = hipvk.shader(args, '''
            __shared__ unsigned int tile[8][8];
            tile[threadIdx.y][threadIdx.x] = unsigned(in[threadIdx.x]);
            __syncthreads();
            atomicAdd(&out[0], tile[0][0]);
            float x = sqrtf(fabsf(float(in[0])));
        ''')
        self.assertEqual((info.static_bytes, info.dynamic), (256, False))
        self.assertIn('readonly buffer B0 { int v_in[];', source)
        self.assertIn('buffer B1 { uint v_out[];', source)
        self.assertLess(source.index('shared uint v_tile[8][8];'), source.index('void main()'))
        self.assertIn('barrier();', source)
        self.assertIn('atomicAdd(v_out[hipvk_offset_1 + (0)], v_tile[0][0]);', source)
        self.assertIn('sqrt(abs(float(v_in[hipvk_offset_0 + (0)])))', source)

    @patch.object(hipvk, 'compile_shader', return_value=[1])
    def test_direct_launch(self, compile_shader):
        out = hipvk.translate('''
            __global__ void f(float* a) {}
            f<<<dim3(1,2), dim3{4,5}>>>(a);
            f<<<g,b,0>>>(a);
            f<<<g,b,0,stream>>>(a);
            // f<<<g,b>>>(a)
            auto s = "f<<<g,b>>>(a)";
        ''')
        self.assertIn('f(dim3(1,2), dim3{4,5},0,0, a);', out)
        self.assertIn('f(g,b,0,0, a);', out)
        self.assertIn('f(g,b,0,stream, a);', out)
        self.assertIn('// f<<<g,b>>>(a)', out)
        self.assertIn('"f<<<g,b>>>(a)"', out)

    def test_template_specializations(self):
        source = (Path(__file__).parent / 'templates.hip').read_text()
        out = hipvk.translate(source)
        self.assertEqual(out.count('inline hipError_t hipvk_spec_'), 7)
        self.assertIn('hipvk_spec_fill_progression_float(3, 64,0,0, f,', out)
        self.assertIn('hipLaunchKernelGGL(hipvk_spec_fill_progression_int, dim3(3)', out)
        self.assertIn('unsigned* values, unsigned base, unsigned step, unsigned count', out)
        self.assertEqual(out.count('inline hipError_t hipvk_spec_double_values_float('), 1)
        self.assertEqual(out.count('hipvk_registration_hipvk_spec_double_values_float('), 1)
        self.assertIn('return hipvk_spec_double_values_float(hipvk_grid,', out)
        self.assertIn('hipLaunchKernelGGL(hipvk_spec_double_values_float, dim3(3)', out)
        self.assertIn('hipvk_spec_add_lane_16(9, 16,0,0, s, n)', out)
        self.assertIn('hipvk_spec_reverse_tiles_int_32u(5, 32,0,0, s, n)', out)
        self.assertIn('hipLaunchKernelGGL(hipvk_spec_reverse_tiles_unsigned_64u, dim3(3)', out)

    def test_deduced_template_launches(self):
        source = """
            template<class T> __global__ void assign(const T* x, T* y, T scale) {
                y[0] = x[0] * scale;
            }
            void launch(const float* src, float* dst) {
                int *a = nullptr, *b = nullptr;
                assign<<<dim3(1, 1), dim3(1)>>>(src, dst, 2.0f);
                hipLaunchKernelGGL(assign, dim3(1, 1), dim3(1), 0, nullptr, a, b, 3);
                assign<int><<<1,1>>>(a, b, 5);
            }
        """
        out = hipvk.translate(source)
        self.assertEqual(out.count('inline hipError_t hipvk_spec_assign_'), 2)
        self.assertIn('hipvk_deduce_assign<float>', out)
        self.assertIn('hipvk_deduce_assign<int>', out)
        self.assertIn('hipLaunchKernelGGL(hipvk_deduce_assign, dim3(1, 1)', out)
        self.assertIn('hipvk_spec_assign_int(1,1,0,0, a, b, 5);', out)

    @patch.object(hipvk, 'compile_shader', return_value=[1])
    def test_deduced_template_checks_host_types(self, compile_shader):
        # A lexical match on the earlier float* must never launch a float
        # shader for a shadowing pointer. C++ also checks dependent scalars.
        def check(body):
            source = """
                template<class T> __global__ void scale(T* data, T value) { data[0] *= value; }
                void launch(float* ptr) {
            """ + body + "}"
            flags = ['c++', '-x', 'c++', '-std=c++17', '-fsyntax-only',
                     '-I', str(Path(__file__).resolve().parents[1] / 'include'), '-']
            return subprocess.run(flags, text=True, capture_output=True, input=hipvk.translate(source))

        for body, valid in [
            ('scale<<<1,1>>>(ptr, 2.0f);', True),
            ('hipLaunchKernelGGL(scale, 1, 1, 0, nullptr, ptr, 2.0f);', True),
            ('scale<<<1,1>>>(ptr, 2);', False),
            ('{ using Other = double; Other* ptr = nullptr; scale<<<1,1>>>(ptr, 2.0); }', False),
        ]:
            with self.subTest(body=body):
                result = check(body)
                self.assertEqual(result.returncode == 0, valid, result.stderr)

    @patch.object(hipvk, 'compile_shader', return_value=[1])
    def test_deduced_template_limits(self, compile_shader):
        kernel = 'template<class T> __global__ void copy_pair(const T* a, T* b) {}'
        for body, message in [
            ('int* x; float* y; copy_pair<<<1,1>>>(x,y);', 'conflicting pointer types'),
            ('copy_pair<<<1,1>>>(get_x(),get_y());', 'directly declared typed pointer'),
            ('float* x; copy_pair<<<1,1>>>(x);', 'expected 2 kernel arguments'),
        ]:
            with self.subTest(body=body), self.assertRaisesRegex(ValueError, message):
                hipvk.translate(kernel + body)
        with self.assertRaisesRegex(ValueError, 'integer parameters'):
            hipvk.translate(kernel.replace('class T', 'class T, int N') +
                            'int* x; copy_pair<<<1,1>>>(x,x);')
        out = hipvk.translate(kernel + 'half* x; copy_pair(1,1,0,0,x,x);', preprocessed=True)
        self.assertIn('hipvk_deduce_copy_pair<__half>', out)

    @patch.object(hipvk, 'compile_shader', return_value=[1])
    def test_mixed_template_types(self, compile_shader):
        source = (Path(__file__).parent / 'mixed_templates.hip').read_text()
        for validate in ([False, True] if shutil.which('clang++') else [False]):
            compile_shader.reset_mock()
            host = hipvk.translate(source, validate=validate)
            self.assertIn('hipvk_spec_affine_convert_float_3u_int(3, 64', host)
            self.assertIn('hipLaunchKernelGGL(hipvk_spec_affine_convert_int_2u_float,', host)
            self.assertNotIn('hipvk_deduce', host)
            forward, backward = [call.args[0] for call in compile_shader.call_args_list]
            self.assertIn('readonly buffer B0 { float v_src[];', forward)
            self.assertIn('buffer B1 { int v_dst[];', forward)
            self.assertIn('int hipvk_fn_aurora_helper_scaled_cast_float_float_int_3u(', forward)
            self.assertNotIn('scaled_cast_int_float_float_2u', forward)
            self.assertIn('readonly buffer B0 { int v_src[];', backward)
            self.assertIn('buffer B1 { float v_dst[];', backward)
            self.assertIn('float hipvk_fn_aurora_helper_scaled_cast_int_float_float_2u(', backward)

    @patch.object(hipvk, 'compile_shader', return_value=[1])
    def test_mixed_template_name_expressions(self, compile_shader):
        source = """
            template<class Input, class Output> __global__ void copy_as(const Input* a, Output* b) {
                b[0] = Output(a[0]);
            }
        """
        names = dict.fromkeys(['copy_as<uint32_t, float>', 'copy_as<unsigned int, float>',
                               'copy_as<float, unsigned>', 'copy_as<float, half>',
                               'copy_as<__half, float>'])
        kernels = []
        hipvk.compile_kernels(source, lambda name, args, words, info:
                              kernels.append((name, info.half_mask)), expressions=names)
        self.assertEqual(names['copy_as<uint32_t, float>'], names['copy_as<unsigned int, float>'])
        self.assertEqual(kernels, [('hipvk_spec_copy_as_unsigned_float', 0),
                                   ('hipvk_spec_copy_as_float_unsigned', 0),
                                   ('hipvk_spec_copy_as_float_half', 2),
                                   ('hipvk_spec_copy_as_half_float', 1)])

    @patch.object(hipvk, 'compile_shader', return_value=[1])
    def test_mixed_template_nested_helpers(self, compile_shader):
        source = """
            template<class A, class B> __device__ B convert(A a) { return B(a); }
            template<class A, class B> __global__ void twice(const A* src, B* dst) {
                dst[0] = convert<float, B>(convert<A, float>(src[0]) * 2.0f);
            }
            twice<unsigned, int>(1, 1, 0, nullptr, a, b);
            twice<uint32_t, int>(1, 1, 0, nullptr, a, b);
        """
        host = hipvk.translate(source, preprocessed=True)
        self.assertEqual(host.count('hipvk_spec_twice_unsigned_int(1,'), 2)
        compile_shader.assert_called_once()
        code = compile_shader.call_args.args[0]
        self.assertIn('hipvk_fn_aurora_helper_convert_float_int('
                      'hipvk_fn_aurora_helper_convert_unsigned_float(', code)

    @patch.object(hipvk, 'compile_shader', return_value=[1])
    def test_mixed_template_limits(self, compile_shader):
        kernel = 'template<class A, typename B> __global__ void mix(const A* x, B* y) {}'
        for call, error in [
            ('int* x; float* y; mix<<<1,1>>>(x,y);', 'multiple type parameters'),
            ('mix<float><<<1,1>>>(x,y);', 'expected 2 explicit'),
            ('mix<float,double><<<1,1>>>(x,y);', 'unsupported kernel template type'),
        ]:
            with self.subTest(call=call), self.assertRaisesRegex(ValueError, error):
                hipvk.translate(kernel + call)
        helper = 'template<class A, class B> __device__ B convert(A x) { return B(x); }'
        for target, error in [
            ('convert', 'explicit device helper'),
            ('convert<float>', 'expected 2 explicit'),
            ('convert<float,half>', '32-bit scalar'),
            ('convert<float,double>', 'unsupported device helper template type'),
        ]:
            with self.subTest(target=target), self.assertRaisesRegex(ValueError, error):
                hipvk.translate(helper + '__global__ void k(float* x) { x[0] = ' + target + '(x[0]); }')
        compile_shader.assert_not_called()

    def test_template_integer_dimensions(self):
        source = """
            template<int Rows, typename T, unsigned int Columns>
            __global__ void table(T* out) {
                __shared__ T tile[Rows][Columns];
                unsigned x = threadIdx.x;
                tile[0][x] = T(Columns);
                out[x] = tile[0][x];
            }
            table<2, unsigned int, 16><<<1,16>>>(a);
            hipLaunchKernelGGL(HIP_KERNEL_NAME(table<2u, uint32_t, 16U>), 1, 16, 0, 0, a);
            table<3, unsigned, 16><<<1,16>>>(a);
            table<2, float, 32><<<1,32>>>(b);
        """
        kernels = []
        hipvk.compile_kernels(source, lambda name, args, words, info:
                              kernels.append((args[0].shader_type, info.static_bytes)))
        self.assertEqual(kernels, [('uint', 128), ('uint', 192), ('float', 256)])

    @patch.object(hipvk, 'compile_shader', return_value=[1])
    def test_integer_template_bounds(self, compile_shader):
        source = """
            template<uint32_t x, int S>
            __global__ void limits(unsigned* out) {
                out[threadIdx.x] = x;
                out[1] = unsigned(S);
            }
            limits<4294967295, 2147483647u>(1,1,0,0,a);
        """
        hipvk.translate(source, preprocessed=True)
        shader = compile_shader.call_args.args[0]
        self.assertIn('gl_LocalInvocationID.x', shader)
        self.assertIn(' = 4294967295u;', shader)
        self.assertIn(' = uint(2147483647);', shader)

    @patch.object(hipvk, 'compile_shader', return_value=[1])
    def test_integer_template_errors(self, compile_shader):
        kernel = 'template<int Width> __global__ void tile(int* values) {}'
        for value in ['0', '0u', '-1', '3.5', '8 + 8', '(8)', 'N', '032', '0x20', 'int', '2147483648']:
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, 'positive decimal int'):
                hipvk.translate(kernel + f'tile<{value}><<<1,1>>>(a);')
        with self.assertRaisesRegex(ValueError, 'positive decimal unsigned'):
            hipvk.translate(kernel.replace('int Width', 'unsigned Width')
                            + 'tile<4294967296><<<1,1>>>(a);')
        with self.assertRaisesRegex(ValueError, 'static shared storage exceeds'):
            hipvk.translate(kernel.replace('{}', '{__shared__ int scratch[Width];}')
                            + 'tile<1073741824><<<1,1>>>(a);')

    def test_template_aliases_and_half_layout(self):
        source = """
            template<typename T> __global__ void twice(T* data) {
                T v = data[0];
                data[0] = v + v;
            }
            // twice<double><<<1, 1>>>(d);
            auto ignored = "twice<long><<<1, 1>>>(d);";
            twice<half><<<1,1>>>(h);
            hipLaunchKernelGGL(HIP_KERNEL_NAME(twice<__half>), 1, 1, 0, 0, h);
            twice<unsigned int><<<1,1>>>(x);
            twice < unsigned > <<<1,1>>>(x);
            twice<uint32_t><<<1,1>>>(x);
        """
        kernels = []
        hipvk.compile_kernels(source, lambda name, args, words, info:
                              kernels.append((args[0].shader_type, info.half_mask, info.needs_half)))
        self.assertEqual(kernels, [('float16_t', 1, True), ('uint', 0, False)])

    @patch.object(hipvk, 'compile_shader', return_value=[1])
    def test_template_host_syntax(self, compile_shader):
        kernel = 'template<class Value> __global__ void init(Value* data) { data[0] = Value(0); }'
        out = hipvk.translate(kernel + """
            auto text = "init<char><<<1,1>>>(a)";
            hipLaunchKernelGGL(HIP_KERNEL_NAME(init<int>), g, b, 0, stream, a);
        """)
        self.assertIn('hipLaunchKernelGGL(hipvk_spec_init_int, g, b, 0, stream, a)', out)
        self.assertIn('"init<char><<<1,1>>>(a)"', out)
        out = hipvk.translate(kernel + 'init<float>(g,b,0,stream,a);', preprocessed=True)
        self.assertIn('hipvk_spec_init_float(g,b,0,stream,a);', out)

    @patch.object(hipvk, 'compile_shader', return_value=[1])
    def test_template_errors(self, compile_shader):
        kernel = 'template<class T> __global__ void init(T* data) {}'
        launch = 'init<int><<<1,1>>>(a);'
        for source, message in [
            (kernel, 'requires an explicit launch'),
            (kernel + 'init<<<1,1>>>(a);', 'requires explicit template arguments'),
            (kernel + 'hipLaunchKernelGGL(init,1,1,0,0,a);', 'requires explicit template arguments'),
            (kernel + launch + 'init<double><<<1,1>>>(a);', 'unsupported kernel template type'),
            (kernel + 'hipLaunchKernelGGL(init<float,int>,1,1,0,0,a);', 'expected 1 explicit'),
            (kernel.replace('class T', 'class T, int N') + launch, 'expected 2 explicit'),
            (kernel.replace('class T', 'class T, class U') + launch, 'expected 2 explicit'),
            (kernel.replace('class T', 'class T, unsigned T') + launch, 'duplicate template parameter'),
            (kernel.replace('class T', 'class T = int') + launch, 'expected template'),
            (kernel + '__global__ void init(int* x) {}' + launch, 'conflicting kernel'),
            (launch + kernel, 'defined before launch'),
            (kernel.replace('T* data', 'T* data, T x') + 'init<half><<<1,1>>>(a,b);',
             'half parameters must be pointers'),
        ]:
            with self.subTest(source=source), self.assertRaisesRegex(ValueError, message):
                hipvk.translate(source)

    @patch.object(hipvk, 'compile_shader', return_value=[1])
    def test_scalar_casts(self, compile_shader):
        source = (Path(__file__).parent / 'casts.hip').read_text()
        for validate in ([False, True] if shutil.which('clang++') else [False]):
            hipvk.translate(source, validate=validate)
            code = compile_shader.call_args.args[0]
            self.assertIn('float(v_i) * 0.25f', code)
            self.assertIn('uint(gl_WorkGroupID.x) * gl_WorkGroupSize.x', code)
            self.assertIn('int(-v_input[hipvk_offset_0 + (uint(v_order[hipvk_offset_1 + (v_i)]))]) + 2', code)
            self.assertIn('int(hipvk_fn_bias(v_input[hipvk_offset_0 + (v_j)], int((v_i % 5u))))', code)
            self.assertIn('float(int(v_input[hipvk_offset_0 + (v_j)])) * 0.5f', code)

    @patch.object(hipvk, 'compile_shader', return_value=[1])
    def test_static_casts(self, compile_shader):
        source = (Path(__file__).parent / 'static_casts.hip').read_text()
        for validate in ([False, True] if shutil.which('clang++') else [False]):
            compile_shader.reset_mock()
            host = hipvk.translate(source, validate=validate)
            self.assertIn('static_cast<int>(i) - 61', host)
            integer, floating = [call.args[0] for call in compile_shader.call_args_list]
            for code in (integer, floating):
                self.assertNotIn('static_cast', code)
                self.assertIn('return float(v_x * float(v_factor))', code)
                self.assertIn('uint(gl_WorkGroupID.x)', code)
                self.assertIn('uint(gl_LocalInvocationID.x)', code)
                self.assertIn('int(hipvk_fn_aurora_helper_weighted_float(', code)
            self.assertIn('= int(float(v_whole) + hipvk_fn_', integer)
            self.assertIn('= float(float(v_whole) + hipvk_fn_', floating)

    def test_mixed_static_casts(self):
        for source, expected in [
            ('static_cast < unsigned int > (a[b[i++]])', 'unsigned(a[b[i++]])'),
            ('static_cast<float>(f(g(x, y), static_cast<int>(z)))', 'float(f(g(x, y), int(z)))'),
            ('(int)static_cast<float>(a) + b', 'int(float(a)) + b'),
            ('static_cast<int>((float)-x + y)', 'int(float(-x) + y)'),
            ('static_cast<uint32_t>(a < b ? 1 : 0)', 'unsigned(a < b ? 1 : 0)'),
        ]:
            with self.subTest(source=source):
                self.assertEqual(hipvk.scalar_casts(source), expected)

    @patch.object(hipvk, 'compile_shader', return_value=[1])
    def test_static_cast_limits(self, compile_shader):
        for expr in ['static_cast<float*>(a)', 'static_cast<int&>(x)', 'static_cast<double>(x)',
                     'static_cast<half>(x)', 'static_cast<float2>(x)', 'static_cast<const int>(x)',
                     'static_cast<T>(x)', 'static_cast<>(x)', 'static_cast<float, int>(x)',
                     'static_cast(x)', 'static_cast<float>x', 'static_cast<float>()',
                     'static_cast<int>(x, x)', 'static_cast<int>((x, x))', 'static_cast<int>(a[1)',
                     'static_cast<int>(&x)', 'static_cast<int>(*a)', 'static_cast<float>(x',
                     'static_cast<int>(static_cast<double>(x))']:
            with self.subTest(expr=expr), self.assertRaisesRegex(ValueError, 'static_cast'):
                hipvk.scalar_casts(expr)
            # Clang may first diagnose a conversion at the assignment.
            with self.subTest(expr=expr), self.assertRaises(ValueError):
                hipvk.translate('__global__ void k(float* a, float x) { a[0] = ' + expr + '; }')
        compile_shader.assert_not_called()

    def test_cast_precedence(self):
        for source, expected in [
            ('(int)-x + y', 'int(-x) + y'),
            ('(unsigned int)(i + 2) * j', 'unsigned((i + 2)) * j'),
            ('(float)a[i++].x / 2', 'float(a[i++].x) / 2'),
            ('(int)++i + (int)i--', 'int(++i) + int(i--)'),
            ('(int)f(g(x, y), (float)z) < 0', 'int(f(g(x, y), float(z))) < 0'),
            ('(uint32_t)~b & 3u', 'unsigned(~b) & 3u'),
            ('return(float)(int)-1.5e-3f;', 'return float(int(-1.5e-3f));'),
            ('(float)!ok ? 2 : 3', 'float(!ok) ? 2 : 3'),
        ]:
            with self.subTest(source=source):
                self.assertEqual(hipvk.scalar_casts(source), expected)

    @patch.object(hipvk, 'compile_shader', return_value=[1])
    def test_unsupported_casts(self, compile_shader):
        for expr in ['(float*)a', '(float * const)a', '(const float)x', '(double)x',
                     '(long long)x', '(long double)x', '(half)x',
                     '(float2)x', '(int&)x', '(int)&x', '(int)*a', '(int)', '(float)()',
                     '(float)(x, x)', '(float)a[0', '(float)a', '(int)f(x, y]']:
            with self.subTest(expr=expr), self.assertRaises(ValueError):
                hipvk.translate('__global__ void k(float* a, float x) { a[0] = ' + expr + '; }')
        compile_shader.assert_not_called()

    @patch.object(hipvk, 'compile_shader', return_value=[1])
    def test_preprocessor_and_cast_boundaries(self, compile_shader):
        kernel = '__global__ void f(float* a) { a[0] = float(threadIdx.x); }'
        for guard in ['#ifndef HEADER', '#if !defined(HEADER)']:
            hipvk.translate(f'{guard}\n#define HEADER\n{kernel}\n#endif')
        hipvk.translate('#ifdef HOST\n#include <cstdio>\n#endif\n' + kernel)
        for source in [
            '#define a other\n' + kernel,
            '#define KERNEL ' + kernel,
            '#if 0\n' + kernel + '\n#endif',
            '#ifdef FEATURE\n' + kernel + '\n#endif',
            '#ifndef HEADER\n#define HEADER\n#else\n' + kernel + '\n#endif',
            kernel.replace('float(threadIdx.x)', '(double)threadIdx.x'),
            kernel.replace('float(threadIdx.x)', 'reinterpret_cast<float>(threadIdx.x)'),
            kernel.replace('float(threadIdx.x)', 'sizeof(int)'),
            kernel.replace('a[0]', '\n#if X\na[0]\n#endif\n'),
        ]:
            with self.subTest(source=source), self.assertRaises(ValueError):
                hipvk.translate(source)
        self.assertEqual(compile_shader.call_count, 3)

    @unittest.skipUnless(shutil.which('clang++'), 'optional Clang HIP validation')
    @patch.object(hipvk, 'compile_shader', return_value=[1])
    def test_clang_validation(self, compile_shader):
        for name in ['examples/vector_add.hip', 'src/blas.hip', 'tests/reduce.hip',
                     'tests/dynamic.hip', 'tests/subview.hip', 'tests/device.hip', 'tests/half.hip',
                     'tests/atomics.hip', 'tests/vectors.hip']:
            hipvk.translate((Path(__file__).resolve().parents[1] / name).read_text(), validate=True)
        with self.assertRaisesRegex(ValueError, 'Clang rejected'):
            hipvk.translate('__device__ float fail(float x) { return missing; }'
                            '__global__ void k(float* out) { out[0] = 0.0f; }', validate=True)
        for body, message in [
            ('const int i = 0; i = 1;', 'Clang rejected'),
            ('a[0] = unknown;', 'Clang rejected'),
            ('a[0] = threadIdx.x;', 'implicit IntegralToFloating'),
            ('a[0] = 0.5;', 'implicit FloatingCast'),
            ('a[0] = (a + 1)[0];', 'pointer arithmetic'),
            ('a[0] = (a[1], a[2]);', 'comma expressions'),
            ('switch (threadIdx.x) { case 0: break; }', 'SwitchStmt'),
        ]:
            with self.subTest(body=body), self.assertRaisesRegex(ValueError, message):
                hipvk.translate('__global__ void f(float* a) {' + body + '}', validate=True)

    @patch.object(hipvk, 'compile_shader', return_value=[1])
    def test_rejects_unsupported_input(self, compile_shader):
        for source in [
            '// __global__',
            '__global__ int f(float* a) {}',
            '__global__ void f(double* a) {}',
            '__global__ void f(float* a, float a) {}',
            '__global__ void f(float* a) { __syncwarp(); }',
            '__global__ void f(float* a) { __shared__ float tmp[N]; }',
            '__global__ void f(float* a) {} f<<<1>>>(a);',
            '__global__ void f(float* a) {} f<<<1,>>>(a);',
            '__global__ void f(float* a) {} f<<<1,2,3,4,5>>>(a);',
            '__global__ void f(float* a) {} f<<<1,2(a);',
            '__global__ void f(float* a) {',
        ]:
            with self.subTest(source=source), self.assertRaises(ValueError):
                hipvk.translate(source)


if __name__ == '__main__':
    unittest.main()
