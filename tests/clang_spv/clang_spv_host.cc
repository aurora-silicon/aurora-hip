// hipcc -x hip also compiles host-only translation units in HIP projects.
#include <hip/hip_runtime.h>

int main() {
    int count = 0;
    return hipGetDeviceCount(&count) != hipSuccess || count < 1;
}
