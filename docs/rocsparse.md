# rocSPARSE source support

Include `<rocsparse/rocsparse.h>` from C++17 and link `AuroraHIP::sparse`
(`aurora_hipsparse` in this tree) or use the Aurora driver's `-lrocsparse`.
Recompile applications against Aurora's headers. Existing binaries linked
to AMD's rocSPARSE library require AMD's runtime.

The generic API computes **y = α A x + β y** with `rocsparse_spmv` and
**C = α A op(B) + β C** with `rocsparse_spmm`. Choose the default algorithm,
`rocsparse_datatype_f32_r` for all data and computation, and
`rocsparse_operation_none` for A. B can also be transposed. Dense matrices
can independently use row or column order with padding. Use signed i32
indices for both CSR arrays and base zero or one. Dimensions and the
final offset must fit signed 32-bit integers.

## Calling sequence

1. Create a handle with `rocsparse_create_handle`. Select a stream with
   `rocsparse_set_stream`. Scalars default to host pointers. Use
   `rocsparse_set_pointer_mode` for device scalars.
2. Create a CSR descriptor and dense vector or matrix descriptors using
   caller-owned device allocations. Const descriptors work for inputs.
   Keep output disjoint from input storage.
3. Call the operation with its buffer-size stage, a pointer to a
   `size_t` and null workspace. Allocate that many device bytes.
4. Pass the size and workspace to the preprocess stage. This validates
   row offsets and column bounds on the GPU and synchronizes the stream
   to read the result. Preprocess outside graph capture.
5. Submit the compute stage. Aurora accepts null workspace at this stage.
   Synchronize before reading results on the host or freeing storage.
   Recheck the structure after changing indices. Check every return code.

For v2 SpMV, create an operation descriptor and set the algorithm,
operation, scalar type and compute type with `rocsparse_spmv_set_input`.
Query each stage with `rocsparse_v2_spmv_buffer_size`. Run analysis before
compute and repeat analysis after changing the CSR structure. Destroy any
returned error object with `rocsparse_destroy_error`. Aurora tracks the
matrix descriptor and its row and column pointers. Changing just the
values pointer preserves the analysis. Rebinding either index pointer
invalidates it. For in-place edits to index contents, explicitly repeat
analysis before computing. A captured graph retains the original buffer
bindings, so capture again after changing pointers.

See [the underlying hipSPARSE implementation](sparse.md) for allocation
and capture rules. [The adapter test](../tests/rocsparse.cpp) exercises
both scalar modes and invalid CSR and workspace handling.
