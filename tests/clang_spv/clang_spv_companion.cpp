#include "clang_spv_registration.hh"

__global__ void external_empty() {}
const void* other_header_address() { return reinterpret_cast<const void*>(&header_empty); }
const void* other_local_address() { return reinterpret_cast<const void*>(&local_empty); }
