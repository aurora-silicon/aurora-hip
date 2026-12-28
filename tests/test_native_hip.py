"""Check selected unmodified clients with an independent AMD HIP toolchain."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile


def main():
    compiler, arch = sys.argv[1:]
    flags = [compiler, '-std=c++17', '-x', 'hip']
    if arch:
        flags.append('--offload-arch=' + arch)
    root = Path(__file__).resolve().parents[1]
    # Intentionally omit Aurora include and link flags. The library clients
    # cover Aurora-specific invalid arguments that must not be executed on
    # other implementations, so only compile-check their SDK signatures.
    for source in ('tests/scan.cpp', 'tests/miopen.cpp', 'tests/softmax.cpp',
                   'tests/primitive_reduce.cpp', 'tests/select.cpp', 'tests/activation.cpp',
                   'tests/pooling.cpp', 'tests/spmm.cpp', 'tests/cgemm.cpp',
                   'tests/reduce_key.cpp', 'tests/geam.cpp', 'tests/scan_key.cpp',
                   'tests/fft3.cpp', 'tests/cvector.cpp',
                   'tests/sddmm.cpp', 'tests/rocsolver.cpp', 'tests/spmv_v2.cpp', 'tests/rocsparse.cpp',
                   'tests/rocrand.cpp', 'tests/layernorm.cpp',
                   'tests/op_tensor.cpp',
                   'tests/tensor_fill.cpp', 'tests/extrema.cpp',
                   'tests/transform_tensor.cpp', 'tests/conv_bias.cpp', 'tests/lrn.cpp',
                   'tests/qr.cpp', 'tests/syrk.cpp',
                   'tests/trsm.cpp', 'tests/solver.cpp', 'tests/run_length.cpp', 'tests/lu.cpp',
                   'tests/radix.cpp', 'tests/batchnorm.cpp'):
        subprocess.run([*flags, '-fsyntax-only', root / source], check=True)
    with tempfile.TemporaryDirectory(prefix='native-hip-') as directory:
        # Keep native runtime caches and artifacts private to this run.
        env = dict(os.environ, HOME=directory, XDG_CACHE_HOME=str(Path(directory) / 'cache'))
        # Build the same incremental attention implementation with AMD HIP.
        # Expose only our extension declaration, preserving AMD's HIP headers.
        (Path(directory) / 'aurora').symlink_to(root / 'include/aurora', target_is_directory=True)
        decoder = Path(directory) / 'cached'
        subprocess.run([*flags, '-I', directory, root / 'src/decode.hip', root / 'tests/decode.cpp',
                        '-o', decoder], check=True)
        subprocess.run([decoder], cwd=directory, env=env, check=True, timeout=60)
        for source, libs in [
            ('examples/vector_add.hip', []), ('examples/attention.hip', []),
            ('tests/vectors.hip', []), ('tests/templates.hip', []),
            ('tests/rtc_names.cpp', ['-lhiprtc']),
            ('tests/rtc_library.cpp', ['-lhiprtc']),
            ('tests/hipcub.cpp', []),
            ('tests/math.hip', []),
            ('tests/bits.hip', []), ('tests/block_vote.hip', []),
            ('tests/packed.hip', []), ('tests/bfloat.hip', []),
            ('examples/mlp.hip', ['-lhipblas']),
            ('examples/bf_projection.hip', ['-lhipblas']),
            ('examples/pagerank.cpp', ['-lhipsolver']),
            ('tests/local_array.hip', []), ('examples/least_squares.cpp', ['-lhipsolver', '-lhipblas']),
            ('examples/assemble.cpp', []),
            ('examples/trajectories.cpp', ['-lhipblas']), ('tests/tiled.hip', []),
            ('tests/launch_bounds.hip', []),
            ('tests/special_math.hip', []),
            ('tests/helper_template.hip', []),
            ('tests/helper_refs.hip', []),
            ('tests/constexpr.hip', []),
            ('tests/casts.hip', []),
            ('tests/static_casts.hip', []),
            ('tests/ldg.hip', []),
            ('tests/mixed_templates.hip', []),
            ('tests/typed_fill.cpp', []),
            ('tests/driver_memory.cpp', []),
            ('tests/volume_memory.cpp', []),
            ('tests/array_params.hip', []),
            ('tests/type_alias.hip', []),
            ('tests/explicit_graph.hip', []),
            ('tests/kernel_address.hip', []),
            ('tests/symbol.hip', []),
            ('tests/launch_config.hip', []),
            ('tests/graph_events.cpp', []),
            ('tests/graph_remove.cpp', []),
            ('tests/graph_upload.cpp', []),
            ('tests/graph_params.hip', []),
            ('tests/graph_volume.cpp', []),
            ('tests/graph_nodes.hip', []),
            ('tests/graph_update.hip', []),
            ('examples/int8_conv.hip', []), ('examples/int4_search.hip', []),
            ('examples/receiver.hip', []),
            ('examples/heat3d.hip', []),
            ('examples/transport.hip', []),
            ('tests/rotation.cpp', ['-lhipblas', '-lrocblas']),
            ('tests/rank_one.cpp', ['-lhipblas', '-lrocblas']),
            ('tests/syr.cpp', ['-lhipblas', '-lrocblas']),
            ('tests/syr2k.cpp', ['-lhipblas', '-lrocblas']),
            ('tests/symm.cpp', ['-lhipblas', '-lrocblas']),
            ('tests/dgmm.cpp', ['-lhipblas', '-lrocblas']),
            ('tests/trmm.cpp', ['-lhipblas', '-lrocblas']),
            ('tests/fast_math.hip', []),
            ('tests/compiler_guard.hip', []),
            ('tests/memory_info.cpp', []),
            ('tests/shared_atomic.hip', []),
            ('tests/float_exchange.hip', []),
            ('tests/shared_tile.hip', []), ('tests/capture_info.cpp', []),
            ('tests/packed_triangular.cpp', ['-lhipblas', '-lrocblas']),
            ('tests/fences.hip', []), ('tests/child_view.cpp', []),
            ('tests/packed_rank_two.cpp', ['-lhipblas', '-lrocblas']),
            ('tests/batch_copy.cpp', []), ('tests/device_ops.hip', []),
            ('tests/hemv.cpp', ['-lhipblas', '-lrocblas']),
            ('tests/hemv_batch.cpp', ['-lhipblas', '-lrocblas']),
            ('examples/power_iteration.cpp', ['-lhipblas']),
            ('tests/hermitian.cpp', ['-lhipblas', '-lrocblas']),
            ('tests/managed.hip', []), ('tests/intrinsics.hip', []),
            ('tests/complex_ger.cpp', ['-lhipblas', '-lrocblas']),
            ('tests/bitops.hip', []), ('tests/host_nodes.hip', []),
            ('tests/complex_math.hip', []), ('tests/user_objects.cpp', []),
            ('tests/complex_gemv.cpp', ['-lhipblas', '-lrocblas']),
            ('tests/generic_node.hip', []),
            ('tests/driver_graph.cpp', []),
            ('tests/shared_signed.hip', []), ('tests/driver_volume.cpp', []),
            ('tests/packed_symmetric.cpp', ['-lhipblas', '-lrocblas']),
            ('tests/pools.cpp', []), ('tests/shared_alias.hip', []),
            ('tests/triangular_band.cpp', ['-lhipblas', '-lrocblas']),
            ('tests/pool_threads.cpp', []),
            ('tests/async_alloc.hip', []), ('tests/funnel.hip', []),
            ('tests/sbmv.cpp', ['-lhipblas', '-lrocblas']),
            ('tests/conversions.hip', []), ('tests/gbmv.cpp', ['-lhipblas', '-lrocblas']),
            ('tests/graph_dot.hip', []),
            # The AMD header subtracts two signed ints in __sad before
            # converting to unsigned. Define that subtraction at the extrema.
            ('tests/integer_math.hip', ['-fwrapv']),
            ('tests/triangular_vector.cpp', ['-lhipblas', '-lrocblas']),
            ('tests/fixed_width.hip', []),
            ('tests/atomics.hip', []),
            ('examples/channel_gate.cpp', ['-lMIOpen']),
            ('examples/recommend.cpp', ['-lhipsparse']),
            ('examples/restore.cpp', ['-lrocsparse', '-lrocsolver', '-lrocblas']),
            ('examples/voxelize.hip', []), ('tests/float_atomic.hip', []),
            ('examples/buckets.hip', []),
            ('examples/noise.cpp', ['-lrocrand']),
            ('examples/token_norm.cpp', ['-lMIOpen']),
            ('examples/normalize.cpp', ['-lMIOpen']),
            ('examples/intervals.hip', []),
            ('examples/ridge.cpp', ['-lhipblas', '-lhipsolver']),
            ('examples/poisson.cpp', ['-lhipblas', '-lhipsparse']),
            ('examples/diffusion.cpp', ['-lhipsparse']),
            ('examples/register_volume.hip', ['-lhipfft', '-lhipblas']),
            ('examples/rocfft_volume.cpp', ['-lrocfft']),
            ('examples/rocblas_covariance.cpp', ['-lrocblas']),
            ('examples/spectral.cpp', ['-lhipblas', '-lhipfft']),
            ('tests/tensor_extrema.cpp', ['-lhipblas', '-lMIOpen']),
            ('examples/attention_graph.cpp', ['-lhipblas', '-lMIOpen']),
        ]:
            output = Path(directory) / Path(source).stem
            subprocess.run([*flags, root / source, *libs, '-o', output], check=True)
            subprocess.run([output], cwd=directory, env=env, check=True, timeout=60)


if __name__ == '__main__':
    main()
