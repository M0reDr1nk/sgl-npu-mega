cmake_minimum_required(VERSION 3.15)
project(sgl-npu-mega LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Operators compile against the blockrt wheel, which ships the Blade headers,
# libraries and CANN payload. No megakernel source checkout is needed.
#
# Locate the installed payload through the package itself rather than an
# environment variable; find_package(megakernel) then sets MK_SOURCE_DIR so the
# existing ${MK_SOURCE_DIR}/blade/... include paths keep working.
find_package(Python3 REQUIRED COMPONENTS Interpreter)
# SHMEM headers come from the source tree named by SHMEM_HOME_PATH.
# Source layout: <root>/include/shmem.h, <root>/src/device, <root>/src/host_device.
# Install layout: <prefix>/shmem/include/shmem.h and <prefix>/shmem/src/...
if(NOT DEFINED ENV{SHMEM_HOME_PATH} OR "$ENV{SHMEM_HOME_PATH}" STREQUAL "")
    message(FATAL_ERROR
        "SHMEM_HOME_PATH is not set. Point it at the shmem source tree "
        "(the directory that contains include/shmem.h).")
endif()
set(SHMEM_HOME_PATH "$ENV{SHMEM_HOME_PATH}")
set(SHMEM_INCLUDE_DIRS "")
if(EXISTS "${SHMEM_HOME_PATH}/include/shmem.h")
    list(APPEND SHMEM_INCLUDE_DIRS
        "${SHMEM_HOME_PATH}/include"
        "${SHMEM_HOME_PATH}/src/device"
        "${SHMEM_HOME_PATH}/src")
elseif(EXISTS "${SHMEM_HOME_PATH}/shmem/include/shmem.h")
    list(APPEND SHMEM_INCLUDE_DIRS
        "${SHMEM_HOME_PATH}/shmem/include"
        "${SHMEM_HOME_PATH}/shmem/src/device"
        "${SHMEM_HOME_PATH}/shmem/src")
endif()
if(NOT SHMEM_INCLUDE_DIRS)
    message(FATAL_ERROR
        "SHMEM_HOME_PATH=${SHMEM_HOME_PATH} has neither include/shmem.h "
        "nor shmem/include/shmem.h.")
endif()
message(STATUS "SHMEM_HOME_PATH = ${SHMEM_HOME_PATH}")
message(STATUS "SHMEM includes  = ${SHMEM_INCLUDE_DIRS}")
# Walk sys.path instead of importing the first ``blockrt``. A megakernel source
# checkout is often on PYTHONPATH (its set_env.sh puts python/ there) and
# imports as blockrt, but the blade/cmake payload exists only in the installed
# wheel. The two trees are meant to be used together, so the payload-bearing
# install must win.
execute_process(
    COMMAND ${Python3_EXECUTABLE} -c [=[
import os, sys

def _payload(root):
    cfg = os.path.join(root, "blade", "cmake", "megakernelConfig.cmake")
    return cfg if os.path.isfile(cfg) else ""

chosen = ""
for entry in sys.path:
    if not entry:
        continue
    root = os.path.join(entry, "blockrt")
    if os.path.isfile(os.path.join(root, "__init__.py")) and _payload(root):
        chosen = root
        break
if not chosen:
    import blockrt
    chosen = os.path.dirname(os.path.abspath(blockrt.__file__))
print(chosen)
print(os.path.join(chosen, "blade", "cmake"))
]=]
    OUTPUT_VARIABLE _blockrt_paths
    OUTPUT_STRIP_TRAILING_WHITESPACE
    RESULT_VARIABLE _blockrt_query
)
if(NOT _blockrt_query EQUAL 0)
    message(FATAL_ERROR
        "blockrt is not importable. Install the runtime wheel first, e.g.\n"
        "  pip install blockrt-<version>-<platform>.whl")
endif()
string(REPLACE "\n" ";" _blockrt_lines "${_blockrt_paths}")
list(GET _blockrt_lines 0 _blockrt_pkg)
list(GET _blockrt_lines 1 _blockrt_cmake)
# megakernelConfig.cmake sits directly in this directory. On Linux, CMake does
# not search <prefix>/<Package>Config.cmake when the path is only on
# CMAKE_PREFIX_PATH, so point megakernel_DIR at the file's directory.
set(_blockrt_cmake_config "${_blockrt_cmake}/megakernelConfig.cmake")
if(NOT EXISTS "${_blockrt_cmake_config}")
    message(FATAL_ERROR
        "blockrt imported from ${_blockrt_pkg}, but the CMake package is missing:\n"
        "  ${_blockrt_cmake_config}\n"
        "Install the blockrt wheel into ${Python3_EXECUTABLE}. A megakernel "
        "source tree on PYTHONPATH shadows that wheel and has no blade/cmake payload.")
endif()
set(megakernel_DIR "${_blockrt_cmake}" CACHE PATH
    "Directory containing megakernelConfig.cmake" FORCE)
# CANN headers and libraries live under <toolkit>/<arch>-linux. The installed
# package reads ARCH_PREFIX from the environment when it fills
# MK_TOOLKIT_INCLUDES, so publish it before find_package.
if(NOT ARCH_PREFIX)
    if(DEFINED ENV{ARCH_PREFIX} AND NOT "$ENV{ARCH_PREFIX}" STREQUAL "")
        set(ARCH_PREFIX "$ENV{ARCH_PREFIX}")
    elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "^(aarch64|arm64)$")
        set(ARCH_PREFIX "aarch64-linux")
    else()
        set(ARCH_PREFIX "x86_64-linux")
    endif()
endif()
set(ENV{ARCH_PREFIX} "${ARCH_PREFIX}")
message(STATUS "ARCH_PREFIX = ${ARCH_PREFIX}")
find_package(megakernel REQUIRED CONFIG)
message(STATUS "blockrt package  = ${_blockrt_pkg}")

# megakernel_FOUND covers a missing payload (the package sets it itself). This
# extra check catches an older installed wheel whose config reported FOUND but
# exported nothing, which surfaces much later as "OpGraph does not name a type".
if(NOT MK_HOST_INCLUDES OR NOT MK_DEVICE_INCLUDES)
    message(FATAL_ERROR
        "find_package(megakernel) reported FOUND=${megakernel_FOUND} but exported no "
        "include directories. The installed blockrt wheel is incomplete or too old; "
        "rebuild and reinstall it.")
endif()
message(STATUS "MK_HOST_INCLUDES = ${MK_HOST_INCLUDES}")

if(NOT DEFINED ASCEND_TOOLKIT_HOME)
    if(DEFINED ENV{ASCEND_TOOLKIT_HOME})
        set(ASCEND_TOOLKIT_HOME "$ENV{ASCEND_TOOLKIT_HOME}" CACHE PATH "Ascend toolkit path")
    endif()
endif()
if(NOT ASCEND_TOOLKIT_HOME)
    message(FATAL_ERROR "ASCEND_TOOLKIT_HOME is not set. Please export ASCEND_TOOLKIT_HOME or pass -DASCEND_TOOLKIT_HOME=...")
endif()
message(STATUS "ASCEND_TOOLKIT_HOME = ${ASCEND_TOOLKIT_HOME}")
message(STATUS "MK_SOURCE_DIR = ${MK_SOURCE_DIR}")

set(MK_OUTPUT_DIR "${CMAKE_CURRENT_SOURCE_DIR}/output")
file(MAKE_DIRECTORY ${MK_OUTPUT_DIR})
# catlass stays in this repo. megakernel no longer vendors it.
set(3RDPARTY_SRC_DIR "${CMAKE_CURRENT_SOURCE_DIR}/3rdparty")
set(MK_OPERATOR_SOURCE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/sgl_npu_mega/operators/ascendc")

set(CCEC ${ASCEND_TOOLKIT_HOME}/tools/bisheng_compiler/bin/ccec)
set(ASCEND_LD ${ASCEND_TOOLKIT_HOME}/tools/bisheng_compiler/bin/ld.lld)

set(LIBMEGA_EXTRA_FLAGS "")
if ($ENV{ENABLE_PLATFORM_A3} MATCHES "ON")
    message(STATUS "ENABLE_PLATFORM_A3 is ON")
    set(LIBMEGA_EXTRA_FLAGS ${LIBMEGA_EXTRA_FLAGS} -DENABLE_PLATFORM_A3)
endif()
if ($ENV{ENABLE_PLATFORM_A5} MATCHES "ON")
    message(STATUS "ENABLE_PLATFORM_A5 is ON")
    set(LIBMEGA_EXTRA_FLAGS ${LIBMEGA_EXTRA_FLAGS} -DENABLE_PLATFORM_A5)
endif()
if ($ENV{ENABLE_PRE_DISPATCH} MATCHES "ON")
    message(STATUS "ENABLE_PRE_DISPATCH is ON")
    set(LIBMEGA_EXTRA_FLAGS ${LIBMEGA_EXTRA_FLAGS} -DENABLE_PRE_DISPATCH)
endif()
if (CMAKE_BUILD_TYPE STREQUAL "Debug")
    message(STATUS "DEBUG_ENABLE is ON")
    set(LIBMEGA_EXTRA_FLAGS ${LIBMEGA_EXTRA_FLAGS} -DDEBUG_ENABLE)
endif()
if (CMAKE_BUILD_TYPE STREQUAL "Dump")
    message(STATUS "DEBUG_DUMP is ON")
    set(LIBMEGA_EXTRA_FLAGS ${LIBMEGA_EXTRA_FLAGS} -DENABLE_TENSOR_DUMP)
endif()

find_package(Python3 REQUIRED COMPONENTS Interpreter Development)

execute_process(
    COMMAND ${Python3_EXECUTABLE} -c "
import importlib.util, pybind11
p = lambda n: (s := importlib.util.find_spec(n)) and s.submodule_search_locations and s.submodule_search_locations[0] or ''
print(pybind11.get_include())
print(pybind11.get_cmake_dir())
print(p('torch'))
print(p('torch_npu'))
"
    OUTPUT_VARIABLE _PY_OUT
    OUTPUT_STRIP_TRAILING_WHITESPACE
    RESULT_VARIABLE _PY_RES
)
if(NOT _PY_RES EQUAL 0)
    message(FATAL_ERROR "Python script failed. pybind11, torch, and torch_npu must be importable.")
endif()

string(REGEX REPLACE "\n" ";" _PY_LINES "${_PY_OUT}")
list(GET _PY_LINES 0 PYBIND11_INCLUDE_DIR)
list(GET _PY_LINES 1 PYBIND11_CMAKE_DIR)
list(GET _PY_LINES 2 TORCH_DIR)
list(GET _PY_LINES 3 TORCH_NPU_DIR)

set(PYBIND11_INCLUDE_DIR "${PYBIND11_INCLUDE_DIR}" CACHE PATH "" FORCE)
set(pybind11_DIR "${PYBIND11_CMAKE_DIR}" CACHE PATH "" FORCE)
set(TORCH_DIR "${TORCH_DIR}" CACHE PATH "" FORCE)
set(TORCH_NPU_DIR "${TORCH_NPU_DIR}" CACHE PATH "" FORCE)
set(TORCH_LIB_DIR "${TORCH_DIR}/lib" CACHE PATH "" FORCE)
set(TORCH_NPU_LIB_DIR "${TORCH_NPU_DIR}/lib" CACHE PATH "" FORCE)

find_package(pybind11 CONFIG REQUIRED)
set(Torch_DIR "${TORCH_DIR}/share/cmake/Torch" CACHE PATH "" FORCE)
find_package(Torch CONFIG REQUIRED)

# Blade headers and libraries come from the installed wheel; the runtime itself
# is not built here any more. BEFORE: "graph/graph.h" and "common/types.h" must
# resolve in the wheel, not in a toolkit directory added later.
include_directories(BEFORE ${MK_HOST_INCLUDES} ${MK_DEVICE_INCLUDES})
add_subdirectory(sgl_npu_mega/operators/ascendc examples/operators)
