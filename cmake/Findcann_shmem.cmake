# Locate headers shipped by the pip package ``cann-shmem`` (import name ``shmem``).
#
# The install root is site-packages, not a source tree. Public headers are
# ``<shmem>/include`` (``shmem.h``). Device implementations included from
# those headers live in ``<shmem>/src/device``. memfabric_hybrid is not
# included by these headers or by the operators, so it is not a build input.
#
# Sets:
#   cann_shmem_FOUND
#   cann_shmem_ROOT
#   cann_shmem_INCLUDE_DIRS
#   cann_shmem_LIBRARY_DIR   (backends/950 or backends/910; may be empty)
#   imported target cann_shmem::headers

if(NOT Python3_EXECUTABLE)
    find_package(Python3 REQUIRED COMPONENTS Interpreter)
endif()

execute_process(
    COMMAND "${Python3_EXECUTABLE}" -c [=[
import importlib.util, os, sys

def loc(name):
    spec = importlib.util.find_spec(name)
    if spec is None or not spec.submodule_search_locations:
        return ""
    return spec.submodule_search_locations[0]

shmem = loc("shmem")
print(shmem)
a5 = os.environ.get("ENABLE_PLATFORM_A5", "") == "ON"
a3 = os.environ.get("ENABLE_PLATFORM_A3", "") == "ON"
lib = ""
if shmem:
    prefer = []
    if a5:
        prefer.append("950")
    if a3:
        prefer.append("910")
    if not prefer:
        prefer = ["950", "910"]
    for soc in prefer:
        candidate = os.path.join(shmem, "backends", soc)
        if os.path.isfile(os.path.join(candidate, "libshmem.so")):
            lib = candidate
            break
print(lib)
sys.exit(0 if shmem else 1)
]=]
    OUTPUT_VARIABLE _cann_shmem_raw
    OUTPUT_STRIP_TRAILING_WHITESPACE
    RESULT_VARIABLE _cann_shmem_rc
)

set(cann_shmem_ROOT "")
set(cann_shmem_INCLUDE_DIRS "")
set(cann_shmem_LIBRARY_DIR "")

if(_cann_shmem_rc EQUAL 0)
    string(REPLACE "\n" ";" _cann_shmem_lines "${_cann_shmem_raw}")
    list(LENGTH _cann_shmem_lines _cann_shmem_nlines)
    if(_cann_shmem_nlines GREATER 0)
        list(GET _cann_shmem_lines 0 cann_shmem_ROOT)
    endif()
    if(_cann_shmem_nlines GREATER 1)
        list(GET _cann_shmem_lines 1 cann_shmem_LIBRARY_DIR)
    endif()
endif()

if(cann_shmem_ROOT)
    set(_cann_shmem_public "${cann_shmem_ROOT}/include")
    set(_cann_shmem_device_src "${cann_shmem_ROOT}/src/device")
    if(EXISTS "${_cann_shmem_public}/shmem.h")
        list(APPEND cann_shmem_INCLUDE_DIRS "${_cann_shmem_public}")
    endif()
    # The 1.8.0 wheel ships src/device but not src/host_device. Device sources
    # include those headers with paths relative to src/device ("../host_device"
    # and "../../host_device"). Put a compat directory ahead of the package
    # src/device so those lookups resolve without a source checkout.
    if(NOT EXISTS "${cann_shmem_ROOT}/src/host_device/shmemi_host_device_constant.h")
        set(_cann_shmem_compat "${CMAKE_CURRENT_LIST_DIR}/cann_shmem_compat/src/device")
        if(IS_DIRECTORY "${_cann_shmem_compat}")
            list(APPEND cann_shmem_INCLUDE_DIRS "${_cann_shmem_compat}")
        endif()
    endif()
    if(IS_DIRECTORY "${_cann_shmem_device_src}")
        list(APPEND cann_shmem_INCLUDE_DIRS "${_cann_shmem_device_src}")
    endif()
    # Some device sources include "device/..." which is rooted at src/, not src/device.
    if(IS_DIRECTORY "${cann_shmem_ROOT}/src")
        list(APPEND cann_shmem_INCLUDE_DIRS "${cann_shmem_ROOT}/src")
    endif()
endif()

include(FindPackageHandleStandardArgs)
find_package_handle_standard_args(cann_shmem
    REQUIRED_VARS cann_shmem_ROOT cann_shmem_INCLUDE_DIRS
    FAIL_MESSAGE
        "cann-shmem headers were not found. Install the wheel into ${Python3_EXECUTABLE}, e.g.\n  pip install cann-shmem\nThe package must provide shmem/include/shmem.h."
)

if(cann_shmem_FOUND AND NOT TARGET cann_shmem::headers)
    add_library(cann_shmem::headers INTERFACE IMPORTED)
    set_target_properties(cann_shmem::headers PROPERTIES
        INTERFACE_INCLUDE_DIRECTORIES "${cann_shmem_INCLUDE_DIRS}"
    )
endif()

mark_as_advanced(cann_shmem_ROOT cann_shmem_LIBRARY_DIR)
