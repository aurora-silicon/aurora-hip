include(CMakeFindDependencyMacro)
find_dependency(Vulkan 1.1)
include("${CMAKE_CURRENT_LIST_DIR}/AuroraHIPTargets.cmake")

# Convert a source into an ordinary C++ translation unit. Use the installed
# translator so downstream builds have no dependency on the source tree.
function(aurora_hip_source output input)
  get_filename_component(source "${input}" ABSOLUTE BASE_DIR "${CMAKE_CURRENT_SOURCE_DIR}")
  get_filename_component(prefix "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/../../.." ABSOLUTE)
  add_custom_command(OUTPUT "${output}"
    COMMAND "${prefix}/bin/hipvk.py" "${source}" "${output}"
    DEPENDS "${prefix}/bin/hipvk.py" "${source}" VERBATIM)
endfunction()
