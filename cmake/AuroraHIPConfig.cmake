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

# Build an external object for kernels that need preprocessing. Let the
# driver discover transitive headers so the build tool can track changes.
function(aurora_hip_object output input)
  get_filename_component(source "${input}" ABSOLUTE BASE_DIR "${CMAKE_CURRENT_SOURCE_DIR}")
  get_filename_component(object "${output}" ABSOLUTE BASE_DIR "${CMAKE_CURRENT_BINARY_DIR}")
  get_filename_component(directory "${object}" DIRECTORY)
  get_filename_component(prefix "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/../../.." ABSOLUTE)
  add_custom_command(OUTPUT "${object}"
    COMMAND "${CMAKE_COMMAND}" -E make_directory "${directory}"
    COMMAND "${CMAKE_COMMAND}" -E env "CXX=\"${CMAKE_CXX_COMPILER}\""
            "${prefix}/bin/hipcc" -c -x hip ${ARGN} -MMD -MF "${object}.d"
            -MQ "${object}" "${source}" -o "${object}"
    DEPFILE "${object}.d"
    DEPENDS "${prefix}/bin/hipcc" "${prefix}/bin/hipvk.py" "${source}"
    VERBATIM)
  set_source_files_properties("${object}" PROPERTIES GENERATED TRUE EXTERNAL_OBJECT TRUE)
endfunction()
