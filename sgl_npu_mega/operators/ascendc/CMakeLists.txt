# Parent sgl-npu-mega build sets these. Standalone inclusion still resolves
# the vendored runtime instead of assuming this tree is megakernel.
if(NOT MK_SOURCE_DIR)
    get_filename_component(MK_SOURCE_DIR
        "${CMAKE_CURRENT_LIST_DIR}/../../../3rdparty/megakernel" ABSOLUTE)
endif()
if(NOT EXISTS "${MK_SOURCE_DIR}/blade/CMakeLists.txt")
    message(FATAL_ERROR
        "megakernel not found at ${MK_SOURCE_DIR}. "
        "Run: git submodule update --init --recursive 3rdparty/megakernel")
endif()
if(NOT MK_OUTPUT_DIR)
    get_filename_component(MK_OUTPUT_DIR
        "${CMAKE_CURRENT_LIST_DIR}/../../../output" ABSOLUTE)
endif()
if(NOT 3RDPARTY_SRC_DIR)
    get_filename_component(3RDPARTY_SRC_DIR
        "${CMAKE_CURRENT_LIST_DIR}/../../../3rdparty" ABSOLUTE)
endif()

if(CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64")
    set(ARCH_PREFIX "${ARCH_PREFIX}")
    set(CROSS_COMPILE ON)
else()
    set(ARCH_PREFIX "x86_64-linux")
    set(CROSS_COMPILE OFF)
endif()

option(AICORE_ARCH "AI Core architecture: c220 or c310" "c310")

if (AICORE_ARCH STREQUAL "c220")
    set(MK_CCE_COMMON_DEFINES # todo
        -DCATLASS_ARCH=2201
    )
elseif (AICORE_ARCH STREQUAL "c310")
    set(MK_CCE_COMMON_DEFINES # todo
        -DCATLASS_ARCH=3510
)
endif()

set(ASCENDC_OPS_DIR "${MK_OUTPUT_DIR}/examples/operators" CACHE PATH "AscendC kernel output dir")
set(CCEC ${ASCEND_TOOLKIT_HOME}/tools/bisheng_compiler/bin/ccec)
set(ASCEND_LD ${ASCEND_TOOLKIT_HOME}/tools/bisheng_compiler/bin/ld.lld)
set(SHMEM_HOME_PATH "$ENV{SHMEM_HOME_PATH}")

# ccec delegates host-example linking to lld.  On distro layouts where
# /usr/lib64/libm.so is a linker script containing absolute /lib64 paths but
# /lib64 itself is absent (for example this aarch64 container), prefer the
# multiarch directory containing the real libc shared objects.
set(CCEC_HOST_LIB_FLAGS "")
if(CMAKE_LIBRARY_ARCHITECTURE)
    set(CCEC_HOST_MULTIARCH_DIR "/usr/lib/${CMAKE_LIBRARY_ARCHITECTURE}")
elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "^(aarch64|arm64)$")
    set(CCEC_HOST_MULTIARCH_DIR "/usr/lib/aarch64-linux-gnu")
endif()
if(CCEC_HOST_MULTIARCH_DIR AND EXISTS "${CCEC_HOST_MULTIARCH_DIR}/libm.so.6")
    list(APPEND CCEC_HOST_LIB_FLAGS "-L${CCEC_HOST_MULTIARCH_DIR}")
endif()

option(BUILD_KERNELS "Recompile AscendC kernels with ccec" ON)
option(BUILD_BLOCKRT "Build PyTorch blockrt_ops extension" ON)

# ── 收集算子源文件的变量 ──────────────────────────────────────────
# 源文件分两类:
#   - C++ 注册和 tiling 源文件 → 编入 libmk_operators.a
#   - Python 绑定源文件 (op_api/*.cpp + torch_register.cpp) → 编入 blockrt_ops.so

set(_ALL_OPERATOR_INCLUDES "")
set(_BLOCKRT_OP_NAMES "")
set(_BLOCKRT_OP_PYBIND_SRCS "")      # Python 侧源文件 (for .so)
set(_BLOCKRT_OP_PYBIND_HEADERS "")
set(_BLOCKRT_KERNEL_OBJECTS "")

add_library(mk_operators STATIC)

# ── mk_add_operator function ───────────────────────────────────────────

function(mk_add_operator OP_NAME ARCH_KIND)
    # Optional 3rd arg: compile KERNEL_SRC_OP's device sources again under a
    # distinct OP_NAME / .o. Host tiling stays in the source operator.
    # register_${OP_NAME}.cpp must live next to the source op's register file.
    set(KERNEL_SRC_OP "${OP_NAME}")
    if(ARGC GREATER 2)
        set(KERNEL_SRC_OP "${ARGV2}")
    endif()
    set(OP_IS_KERNEL_ALIAS FALSE)
    if(NOT "${KERNEL_SRC_OP}" STREQUAL "${OP_NAME}")
        set(OP_IS_KERNEL_ALIAS TRUE)
    endif()

    if(ARCH_KIND STREQUAL "cube")
        if(AICORE_ARCH STREQUAL "c220")
            set(KERNEL_ARCH "dav-c220-cube")
        elseif(AICORE_ARCH STREQUAL "c310")
            set(KERNEL_ARCH "dav-c310-cube")
        endif()
    elseif(ARCH_KIND STREQUAL "vec")
        if(AICORE_ARCH STREQUAL "c220")
            set(KERNEL_ARCH "dav-c220-vec")
        elseif(AICORE_ARCH STREQUAL "c310")
            set(KERNEL_ARCH "dav-c310-vec")
        endif()
    elseif(ARCH_KIND STREQUAL "mix")
        if(AICORE_ARCH STREQUAL "c220")
            set(KERNEL_ARCH "dav-c220")
        elseif(AICORE_ARCH STREQUAL "c310")
            set(KERNEL_ARCH "dav-c310")
        endif()
    else()
        message(FATAL_ERROR "Unknown ARCH_KIND=${ARCH_KIND}, expected cube/vec/mix")
    endif()
    message(STATUS "Adding operator: ${OP_NAME}")

    set(OP_BASE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/${KERNEL_SRC_OP}")
    set(OP_REGISTER_DIR "${OP_BASE_DIR}/register")
    set(OP_HOST_DIR "${OP_REGISTER_DIR}/op_host")
    set(OP_API_DIR "${OP_HOST_DIR}/op_api")
    set(OP_KERNEL_DIR "${OP_REGISTER_DIR}/op_kernel")

    # ── C++ 侧源文件 (for .a / exe) ──────────────────────────────
    # 收集 register_<op>.cpp 和独立的 host tiling 实现，
    # 不包含 op_api 和 torch_register。
    # An alias reuses the source op's tiling TUs and only adds its own registrar.
    set(REGISTER_SRC "${OP_REGISTER_DIR}/register_${OP_NAME}.cpp")
    if(OP_IS_KERNEL_ALIAS)
        if(NOT EXISTS "${REGISTER_SRC}")
            message(FATAL_ERROR
                "mk_add_operator(${OP_NAME}): alias of ${KERNEL_SRC_OP} requires ${REGISTER_SRC}")
        endif()
        target_sources(mk_operators PRIVATE ${REGISTER_SRC})
    else()
        file(GLOB TILING_SRCS CONFIGURE_DEPENDS "${OP_HOST_DIR}/*tiling*.cpp")
        target_sources(mk_operators
            PRIVATE
                ${REGISTER_SRC}
                ${TILING_SRCS}
        )
    endif()

    # ── Python 侧源文件 (for blockrt_ops.so) ──────────────────────
    set(PYTORCH_REGISTER_SRC "${OP_HOST_DIR}/torch_register.cpp")
    set(PYTORCH_REGISTER_HDR "${OP_HOST_DIR}/torch_register.h")
    file(GLOB OP_API_SRCS "${OP_BASE_DIR}/register/op_host/op_api/*.cpp")

    message(PYTORCH_REGISTER_SRC:${PYTORCH_REGISTER_SRC})
    message(PYTORCH_REGISTER_HDR:${PYTORCH_REGISTER_HDR})
    message(OP_API_SRCS:${OP_API_SRCS})


    if(NOT OP_IS_KERNEL_ALIAS AND EXISTS ${PYTORCH_REGISTER_SRC} AND BUILD_BLOCKRT)
        list(APPEND _BLOCKRT_OP_NAMES ${OP_NAME})
        list(APPEND _BLOCKRT_OP_PYBIND_SRCS ${PYTORCH_REGISTER_SRC})
        list(APPEND _BLOCKRT_OP_PYBIND_SRCS ${OP_API_SRCS})
        list(APPEND _BLOCKRT_OP_PYBIND_HEADERS "${OP_NAME}/register/op_host/torch_register.h")
        set(_BLOCKRT_OP_NAMES "${_BLOCKRT_OP_NAMES}" PARENT_SCOPE)
        set(_BLOCKRT_OP_PYBIND_SRCS "${_BLOCKRT_OP_PYBIND_SRCS}" PARENT_SCOPE)
        set(_BLOCKRT_OP_PYBIND_HEADERS "${_BLOCKRT_OP_PYBIND_HEADERS}" PARENT_SCOPE)
    endif()
    message(_BLOCKRT_OP_NAMES:${_BLOCKRT_OP_NAMES})

    # 收集包含路径 (C++ 和 Python 侧共用)
    list(APPEND _ALL_OPERATOR_INCLUDES
        ${OP_BASE_DIR}
        ${OP_REGISTER_DIR}
        ${OP_HOST_DIR}
        ${OP_API_DIR}
        ${OP_KERNEL_DIR}
    )
    set(_ALL_OPERATOR_INCLUDES "${_ALL_OPERATOR_INCLUDES}" PARENT_SCOPE)

    # ── 编译内核 .o ──────────────────────────────────────────────────
    set(KERNEL_SRC "${OP_KERNEL_DIR}/${OP_NAME}.cpp")
    file(GLOB KERNEL_HEADERS
        "${OP_KERNEL_DIR}/*.hpp"
        "${OP_KERNEL_DIR}/*.h"
        "${OP_HOST_DIR}/*.hpp"
        "${OP_HOST_DIR}/*.h")

    if(OP_NAME MATCHES "^moe_(dispatch|combine|metadata_exchange)$")
        list(APPEND KERNEL_HEADERS "${CMAKE_CURRENT_SOURCE_DIR}/common/moe_ep_workspace.h")
    endif()

    set(KERNEL_TMP_OBJ "${CMAKE_CURRENT_BINARY_DIR}/${OP_NAME}/register/${OP_NAME}.tmp.o")
    set(KERNEL_OBJ "${CMAKE_CURRENT_BINARY_DIR}/${OP_NAME}/register/${OP_NAME}.o")

    if(BUILD_KERNELS)
        add_custom_command(
            OUTPUT ${KERNEL_OBJ}
            COMMAND ${CMAKE_COMMAND} -E make_directory
                "${CMAKE_CURRENT_BINARY_DIR}/${OP_NAME}/register"

            COMMAND ${CCEC}
                    ${MK_CCE_COMMON_FLAGS}
                    ${LIBMEGA_EXTRA_FLAGS}
                    --cce-aicore-arch=${KERNEL_ARCH}
                    ${MK_CCE_COMMON_INCLUDES}
                    ${MK_CCE_COMMON_DEFINES}
                    -o ${KERNEL_TMP_OBJ}
                    ${KERNEL_SRC}
            COMMAND ${ASCEND_LD}
                    -m aicorelinux
                    -Ttext=0
                    -static
                    -o ${KERNEL_OBJ}
                    ${KERNEL_TMP_OBJ}
            DEPENDS ${KERNEL_SRC} ${KERNEL_HEADERS}
                ${MK_SOURCE_DIR}/blade/runtime/include/pk_kernel_args.h
                ${MK_SOURCE_DIR}/blade/runtime/include/native_system_args.h
                ${MK_SOURCE_DIR}/blade/runtime/include/operator_sync.h
            WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
            COMMENT "Building ${OP_NAME} kernel object: ${KERNEL_OBJ}"
            VERBATIM
        )
    else()
        set(KERNEL_OBJ "${ASCENDC_OPS_DIR}/${OP_NAME}/${OP_NAME}.o")
        if(NOT EXISTS ${KERNEL_OBJ})
            message(FATAL_ERROR "Prebuilt kernel object not found: ${KERNEL_OBJ}\n"
                "Re-run: cmake -DBUILD_KERNELS=ON")
        endif()
        message(STATUS "Using prebuilt ${OP_NAME} kernel object (BUILD_KERNELS=OFF)")
    endif()

    add_custom_target(build_${OP_NAME}_kernel ALL
        DEPENDS ${KERNEL_OBJ}
    )
    set_property(TARGET build_${OP_NAME}_kernel PROPERTY MK_KERNEL_OBJECT "${KERNEL_OBJ}")

    list(APPEND _BLOCKRT_KERNEL_OBJECTS ${KERNEL_OBJ})
    set(_BLOCKRT_KERNEL_OBJECTS "${_BLOCKRT_KERNEL_OBJECTS}" PARENT_SCOPE)

    install(FILES ${KERNEL_OBJ}
        DESTINATION ${MK_OUTPUT_DIR}/examples/operators/${OP_NAME}
    )
endfunction()

# ── mk_add_example function ────────────────────────────────────────────
# C++ exe:
#   - ccec 编译 example 主程序 (不含全局构造函数的代码)
#   - 宿主编译器 (g++) 编译算子注册源文件 (含 MK_DEFINE_OP 全局构造函数)
#   - ccec 链接两者
# 注意: ccec/HiIPU 不支持全局构造函数, 所以含 MK_DEFINE_OP 的代码不能用 ccec 编译

option(BUILD_OPERATOR_EXAMPLES "Build standalone operator demo executables" OFF)
function(mk_add_example EXAMPLE_NAME)
    if(NOT BUILD_OPERATOR_EXAMPLES)
        return()
    endif()
    set(EXAMPLE_SRC ${CMAKE_CURRENT_SOURCE_DIR}/${EXAMPLE_NAME}/${EXAMPLE_NAME}.cpp)

    set(MK_BUILD_DIR ${CMAKE_BINARY_DIR})
    message(STATUS "MK_SOURCE_DIR = ${MK_SOURCE_DIR}")
    message(STATUS "TORCH_LIB_DIR = ${TORCH_LIB_DIR}")

    set(${EXAMPLE_NAME}_INCLUDE_DIR
        -I${MK_SOURCE_DIR}/blade/builder/include
        -I${MK_SOURCE_DIR}/blade/runtime/src/inc/common
        -I${MK_SOURCE_DIR}/blade/runtime/src/inc/device
        -I${MK_SOURCE_DIR}/blade/runtime/src/inc/host
        -I${MK_SOURCE_DIR}/blade/runtime/include
        -I${MK_SOURCE_DIR}/blade/callbacks
        -I${CMAKE_CURRENT_SOURCE_DIR}/${EXAMPLE_NAME}/register
        -I${ASCEND_TOOLKIT_HOME}
        -I${ASCEND_TOOLKIT_HOME}/${ARCH_PREFIX}/include
        -I${ASCEND_TOOLKIT_HOME}/${ARCH_PREFIX}/include/graph
        -I${ASCEND_TOOLKIT_HOME}/tools/tikicpulib/lib/include
        -I${ASCEND_TOOLKIT_HOME}/${ARCH_PREFIX}/include/experiment/msprof
        -I${ASCEND_TOOLKIT_HOME}/${ARCH_PREFIX}/include/aclnn/opdev
        -I${ASCEND_TOOLKIT_HOME}/${ARCH_PREFIX}/include/aclnn
        -I${ASCEND_TOOLKIT_HOME}/compiler/tikcpp/tikcfw
        -I${ASCEND_TOOLKIT_HOME}/acllib/include
        -I${ASCEND_TOOLKIT_HOME}/compiler/tikcpp/tikcfw/impl
        -I${ASCEND_TOOLKIT_HOME}/compiler/tikcpp/tikcfw/interface
        -I${ASCEND_TOOLKIT_HOME}/${ARCH_PREFIX}/pkg_inc
        -I${ASCEND_TOOLKIT_HOME}/${ARCH_PREFIX}/pkg_inc/profiling
        -I${ASCEND_TOOLKIT_HOME}/${ARCH_PREFIX}/tikcpp/tikcfw
    )

    set(${EXAMPLE_NAME}_EXE ${EXAMPLE_NAME}_exe)
    set(${EXAMPLE_NAME}_BUILD_DIR ${MK_BUILD_DIR}/examples/operators)

    file(MAKE_DIRECTORY ${${EXAMPLE_NAME}_BUILD_DIR})

    set(RPATH_VALUE "${MK_OUTPUT_DIR}/lib:${CMAKE_BINARY_DIR}/blade/runtime/core:${TORCH_LIB_DIR}")

    # 收集该算子的 C++ 注册源文件
    set(OP_BASE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/${EXAMPLE_NAME}")
    set(OP_REGISTER_DIR "${OP_BASE_DIR}/register")
    set(OP_HOST_DIR "${OP_REGISTER_DIR}/op_host")
    set(OP_API_DIR "${OP_HOST_DIR}/op_api")
    set(OP_KERNEL_DIR "${OP_REGISTER_DIR}/op_kernel")
    file(GLOB_RECURSE EXAMPLE_HEADERS
        "${OP_REGISTER_DIR}/*.h"
        "${OP_REGISTER_DIR}/*.hpp"
        "${OP_BASE_DIR}/tests/*.h"
        "${OP_BASE_DIR}/tests/*.hpp")

    set(REGISTER_SRC "${OP_REGISTER_DIR}/register_${EXAMPLE_NAME}.cpp")
    set(REGISTER_OBJ "${${EXAMPLE_NAME}_BUILD_DIR}/register_${EXAMPLE_NAME}.o")

    set(_EXAMPLE_REG_INC_DIRS
        -I${CMAKE_CURRENT_SOURCE_DIR}
        -I${OP_BASE_DIR}
        -I${OP_REGISTER_DIR}
        -I${OP_HOST_DIR}
        -I${OP_API_DIR}
        -I${OP_KERNEL_DIR}
    )

    # 步骤1: 用宿主编译器 (g++) 编译算子注册源文件为 .o
    # MK_DEFINE_OP 含全局构造函数, ccec/HiIPU 不支持, 必须用宿主编译器
    add_custom_command(
        OUTPUT ${REGISTER_OBJ}
        COMMAND ${CMAKE_CXX_COMPILER} -O2 -std=c++17 -fPIC -c
            ${_EXAMPLE_REG_INC_DIRS}
            ${${EXAMPLE_NAME}_INCLUDE_DIR}
            -DTORCH_EXTENSION_NAME=blockrt_ops
            ${LIBMEGA_EXTRA_FLAGS}
            -o ${REGISTER_OBJ}
            ${REGISTER_SRC}
        DEPENDS ${REGISTER_SRC} ${EXAMPLE_HEADERS}
            ${CMAKE_CURRENT_SOURCE_DIR}/common/matmul_dispatch_tiling.h
        WORKING_DIRECTORY ${${EXAMPLE_NAME}_BUILD_DIR}
        COMMENT "Compiling ${EXAMPLE_NAME} registration with host compiler"
        VERBATIM
    )

    # Sibling / alias registrars are not pulled from libmk_operators (example
    # link has no --whole-archive). Compile them next to the primary registrar
    # so MK_DEFINE_OP global ctors actually run in the exe.
    set(EXTRA_REGISTER_OBJS "")
    foreach(_alias_suffix cast fine)
        set(_alias_src "${OP_REGISTER_DIR}/register_${EXAMPLE_NAME}_${_alias_suffix}.cpp")
        if(EXISTS "${_alias_src}")
            set(_alias_obj "${${EXAMPLE_NAME}_BUILD_DIR}/register_${EXAMPLE_NAME}_${_alias_suffix}.o")
            list(APPEND EXTRA_REGISTER_OBJS "${_alias_obj}")
            add_custom_command(
                OUTPUT ${_alias_obj}
                COMMAND ${CMAKE_CXX_COMPILER} -O2 -std=c++17 -fPIC -c
                    ${_EXAMPLE_REG_INC_DIRS}
                    ${${EXAMPLE_NAME}_INCLUDE_DIR}
                    -DTORCH_EXTENSION_NAME=blockrt_ops
                    ${LIBMEGA_EXTRA_FLAGS}
                    -o ${_alias_obj}
                    ${_alias_src}
                DEPENDS ${_alias_src} ${EXAMPLE_HEADERS}
                    ${CMAKE_CURRENT_SOURCE_DIR}/common/matmul_dispatch_tiling.h
                WORKING_DIRECTORY ${${EXAMPLE_NAME}_BUILD_DIR}
                COMMENT "Compiling ${EXAMPLE_NAME}_${_alias_suffix} registration with host compiler"
                VERBATIM
            )
        endif()
    endforeach()

    add_custom_target(compile_${EXAMPLE_NAME}_register ALL
        DEPENDS ${REGISTER_OBJ} ${EXTRA_REGISTER_OBJS}
    )

    # 步骤2a: 用 ccec 编译 example 主程序 → .o
    set(EXAMPLE_OBJ "${${EXAMPLE_NAME}_BUILD_DIR}/${EXAMPLE_NAME}.o")
    add_custom_command(
        OUTPUT ${EXAMPLE_OBJ}
        COMMAND ${CCEC} -O2 -xcce -std=c++17 -c
            ${${EXAMPLE_NAME}_INCLUDE_DIR}
            ${LIBMEGA_EXTRA_FLAGS}
            -o ${EXAMPLE_OBJ}
            ${EXAMPLE_SRC}
        DEPENDS ${EXAMPLE_SRC} ${EXAMPLE_HEADERS}
        WORKING_DIRECTORY ${${EXAMPLE_NAME}_BUILD_DIR}
        COMMENT "ccec compile: ${EXAMPLE_NAME}.cpp → ${EXAMPLE_NAME}.o"
        VERBATIM
    )

    add_custom_target(compile_${EXAMPLE_NAME}_main ALL
        DEPENDS ${EXAMPLE_OBJ}
    )

    # 步骤2b: 用 ccec 链接 example.o + register.o → exe
    add_custom_target(build_${EXAMPLE_NAME} ALL
        DEPENDS ${EXAMPLE_OBJ} ${REGISTER_OBJ} ${EXTRA_REGISTER_OBJS}
        COMMAND ${CCEC}
            ${EXAMPLE_OBJ}
            ${REGISTER_OBJ}
            ${EXTRA_REGISTER_OBJS}
            ${CCEC_HOST_LIB_FLAGS}
            -L${TORCH_LIB_DIR}
            -L${ASCEND_TOOLKIT_HOME}/${ARCH_PREFIX}/lib64
            -L${MK_OUTPUT_DIR}/lib
            -L${CMAKE_BINARY_DIR}/blade/builder/src
            -L${CMAKE_BINARY_DIR}/blade/runtime
            -L${CMAKE_BINARY_DIR}/examples/operators
            -Wl,--disable-new-dtags
            -Wl,-rpath,${RPATH_VALUE}
            -lmk_operators
            -lmk_system_builder
            -lascendcl -lruntime -lmega -lstdc++ -lnnopbase -lm
            -lasrtc -lascendalog -lacl_rtc
            -lascend_dump -lascendc_runtime
            -o ${${EXAMPLE_NAME}_EXE}
        WORKING_DIRECTORY ${${EXAMPLE_NAME}_BUILD_DIR}
        VERBATIM
    )

    add_dependencies(build_${EXAMPLE_NAME}
        compile_${EXAMPLE_NAME}_register
        compile_${EXAMPLE_NAME}_main
        build_libmega
        mk_operators
        mk_system_builder
    )
endfunction()

# ── mk_add_example_with_shmem function ─────────────────────────────────

function(mk_add_example_with_shmem EXAMPLE_NAME)
    if(NOT BUILD_OPERATOR_EXAMPLES)
        return()
    endif()
    set(MK_BUILD_DIR ${CMAKE_BINARY_DIR})

    set(EXAMPLE_SRC ${CMAKE_CURRENT_SOURCE_DIR}/${EXAMPLE_NAME}/${EXAMPLE_NAME}.cpp)

    set(${EXAMPLE_NAME}_EXE ${EXAMPLE_NAME}_exe)
    set(${EXAMPLE_NAME}_BUILD_DIR ${MK_BUILD_DIR}/examples/operators)
    file(MAKE_DIRECTORY ${${EXAMPLE_NAME}_BUILD_DIR})
    set(RPATH_VALUE "${MK_OUTPUT_DIR}/lib:${CMAKE_BINARY_DIR}/blade/runtime/core:${TORCH_LIB_DIR}")

    if(SHMEM_INSTALL_DIR)
        set(SHMEM_INC_FLAGS
            -I${SHMEM_INSTALL_DIR}/shmem/include
            -I${SHMEM_INSTALL_DIR}/shmem/include/host
            -I${SHMEM_INSTALL_DIR}/shmem/include/host_device
            -I${SHMEM_INSTALL_DIR}/shmem/include/device
        )
        set(SHMEM_LIB_FLAGS
            -L${SHMEM_INSTALL_DIR}/shmem/lib
            -lshmem
        )
    endif()

    # 收集该算子的 C++ 注册源文件
    set(OP_BASE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/${EXAMPLE_NAME}")
    set(OP_REGISTER_DIR "${OP_BASE_DIR}/register")
    set(OP_HOST_DIR "${OP_REGISTER_DIR}/op_host")
    set(OP_API_DIR "${OP_HOST_DIR}/op_api")
    set(OP_KERNEL_DIR "${OP_REGISTER_DIR}/op_kernel")
    file(GLOB_RECURSE EXAMPLE_HEADERS
        "${OP_REGISTER_DIR}/*.h"
        "${OP_REGISTER_DIR}/*.hpp")

    set(REGISTER_SRC "${OP_REGISTER_DIR}/register_${EXAMPLE_NAME}.cpp")
    set(REGISTER_OBJ "${${EXAMPLE_NAME}_BUILD_DIR}/register_${EXAMPLE_NAME}.o")

    set(_EXAMPLE_REG_INC_DIRS
        -I${CMAKE_CURRENT_SOURCE_DIR}
        -I${OP_BASE_DIR}
        -I${OP_REGISTER_DIR}
        -I${OP_HOST_DIR}
        -I${OP_API_DIR}
        -I${OP_KERNEL_DIR}
    )

    # 步骤1: 用宿主编译器 (g++) 编译算子注册源文件为 .o
    add_custom_command(
        OUTPUT ${REGISTER_OBJ}
        COMMAND ${CMAKE_CXX_COMPILER} -O2 -std=c++17 -fPIC -c
            -I${MK_SOURCE_DIR}/blade/builder/include
            -I${MK_SOURCE_DIR}/blade/runtime/src/inc/common
        -I${MK_SOURCE_DIR}/blade/runtime/src/inc/device
        -I${MK_SOURCE_DIR}/blade/runtime/src/inc/host
        -I${MK_SOURCE_DIR}/blade/runtime/include
            -I${MK_SOURCE_DIR}/blade/callbacks
            -I${CMAKE_CURRENT_SOURCE_DIR}/${EXAMPLE_NAME}/register
            -I${ASCEND_TOOLKIT_HOME}
            -I${ASCEND_TOOLKIT_HOME}/${ARCH_PREFIX}/include
            -I${MK_INCLUDE_DIR}
            -I${MK_SOURCE_DIR}
            ${_EXAMPLE_REG_INC_DIRS}
            -DTORCH_EXTENSION_NAME=blockrt_ops
            ${LIBMEGA_EXTRA_FLAGS}
            -o ${REGISTER_OBJ}
            ${REGISTER_SRC}
        DEPENDS ${REGISTER_SRC} ${EXAMPLE_HEADERS}
            ${CMAKE_CURRENT_SOURCE_DIR}/common/matmul_dispatch_tiling.h
        WORKING_DIRECTORY ${${EXAMPLE_NAME}_BUILD_DIR}
        COMMENT "Compiling ${EXAMPLE_NAME} registration with host compiler"
        VERBATIM
    )

    add_custom_target(compile_${EXAMPLE_NAME}_register ALL
        DEPENDS ${REGISTER_OBJ}
    )

    # 步骤2a: 用 ccec 编译 example 主程序 → .o
    set(EXAMPLE_OBJ "${${EXAMPLE_NAME}_BUILD_DIR}/${EXAMPLE_NAME}.o")
    add_custom_command(
        OUTPUT ${EXAMPLE_OBJ}
        COMMAND ${CCEC} -O2 -g -xcce -std=c++17 -c
            -I${MK_SOURCE_DIR}/blade/builder/include
            -I${MK_SOURCE_DIR}/blade/runtime/src/inc/common
        -I${MK_SOURCE_DIR}/blade/runtime/src/inc/device
        -I${MK_SOURCE_DIR}/blade/runtime/src/inc/host
        -I${MK_SOURCE_DIR}/blade/runtime/include
            -I${MK_SOURCE_DIR}/blade/callbacks
            -I${CMAKE_CURRENT_SOURCE_DIR}/${EXAMPLE_NAME}/register
            -I${ASCEND_TOOLKIT_HOME}
            -I${ASCEND_TOOLKIT_HOME}/${ARCH_PREFIX}/include
            -I${ASCEND_TOOLKIT_HOME}/tools/tikicpulib/lib/include
            -I${ASCEND_TOOLKIT_HOME}/${ARCH_PREFIX}/include/experiment/msprof
            -I${ASCEND_TOOLKIT_HOME}/${ARCH_PREFIX}/include/aclnn/opdev
            -I${ASCEND_TOOLKIT_HOME}/${ARCH_PREFIX}/include/aclnn
            -I${ASCEND_TOOLKIT_HOME}/compiler/tikcpp/tikcfw
            -I${ASCEND_TOOLKIT_HOME}/acllib/include
            -I${ASCEND_TOOLKIT_HOME}/compiler/tikcpp/tikcfw/impl
            -I${ASCEND_TOOLKIT_HOME}/compiler/tikcpp/tikcfw/interface
            -I${ASCEND_TOOLKIT_HOME}/${ARCH_PREFIX}/pkg_inc
            -I${ASCEND_TOOLKIT_HOME}/${ARCH_PREFIX}/pkg_inc/profiling
            -I${ASCEND_TOOLKIT_HOME}/${ARCH_PREFIX}/tikcpp/tikcfw
            -I${MK_INCLUDE_DIR}
            -I${MK_SOURCE_DIR}
            # all_reduce/register is needed by examples that chain into
            # ops::all_reduce (e.g. matmulA5_fp8_2d's Bug-B repro mode).
            -I${CMAKE_CURRENT_SOURCE_DIR}/all_reduce/register
            # dynamic_mx_quant/register likewise for the quant -> matmul chain.
            -I${CMAKE_CURRENT_SOURCE_DIR}/dynamic_mx_quant/register
            ${SHMEM_INC_FLAGS}
            ${LIBMEGA_EXTRA_FLAGS}
            -o ${EXAMPLE_OBJ}
            ${EXAMPLE_SRC}
        DEPENDS ${EXAMPLE_SRC} ${EXAMPLE_HEADERS}
        WORKING_DIRECTORY ${${EXAMPLE_NAME}_BUILD_DIR}
        COMMENT "ccec compile: ${EXAMPLE_NAME}.cpp → ${EXAMPLE_NAME}.o"
        VERBATIM
    )

    add_custom_target(compile_${EXAMPLE_NAME}_main ALL
        DEPENDS ${EXAMPLE_OBJ}
    )

    # 步骤2b: 用 ccec 链接 example.o + register.o → exe
    # NOTE: ${REGISTER_OBJ} is intentionally NOT linked here: with
    # --whole-archive the identical member inside libmk_operators.a is
    # already force-linked, and pulling in the separately-built copy would
    # produce duplicate-symbol errors (e.g. defineAllReduceSchema).
    add_custom_target(build_${EXAMPLE_NAME} ALL
        COMMAND ${CCEC}
            ${EXAMPLE_OBJ}
            ${CCEC_HOST_LIB_FLAGS}
            -L${TORCH_LIB_DIR}
            -L${ASCEND_TOOLKIT_HOME}/${ARCH_PREFIX}/lib64
            -L${MK_OUTPUT_DIR}/lib
            -L${CMAKE_BINARY_DIR}/blade/builder/src
            -L${CMAKE_BINARY_DIR}/blade/runtime
            -L${CMAKE_BINARY_DIR}/examples/operators
            ${SHMEM_LIB_FLAGS}
            -Wl,--disable-new-dtags
            -Wl,-rpath,${RPATH_VALUE}
            # --whole-archive: MK_DEFINE_OP registrations live in static
            # initializers of libmk_operators members. Without forcing the
            # archive members in, unreferenced registrations (e.g.
            # register_all_reduce.o from a matmul->AR test graph) are
            # dropped and the op is missing from the registry at runtime.
            -Wl,--whole-archive
            -lmk_operators
            -Wl,--no-whole-archive
            -lmk_system_builder
            -lascendcl -lruntime -lmega -lstdc++ -lnnopbase -lm
            -lasrtc -lascendalog -lacl_rtc
            -lascend_dump -lascendc_runtime
            -o ${${EXAMPLE_NAME}_EXE}
        WORKING_DIRECTORY ${${EXAMPLE_NAME}_BUILD_DIR}
        VERBATIM
    )

    add_dependencies(build_${EXAMPLE_NAME}
        compile_${EXAMPLE_NAME}_register
        compile_${EXAMPLE_NAME}_main
        build_libmega
        mk_operators
        mk_system_builder
    )
endfunction()

# ── Common compiler settings for AscendC kernels ──────────────────────

# set(MK_CCE_COMMON_DEFINES
#     -DCATLASS_ARCH=2201
# )

set(SHMEM_INSTALL_DIR "$ENV{SHMEM_HOME_PATH}")
message("OP SHMEM_INSTALL_DIR:${SHMEM_INSTALL_DIR}")

if (DEFINED ENV{ENABLE_PLATFORM_A5} AND "$ENV{ENABLE_PLATFORM_A5}" STREQUAL "ON")
    set(CATLASS_DIR ${3RDPARTY_SRC_DIR}/catlass_a5)
else()
    set(CATLASS_DIR ${3RDPARTY_SRC_DIR}/catlass)
endif()

set(MK_CCE_COMMON_INCLUDES
    -I${ASCEND_TOOLKIT_HOME}/compiler/tikcpp/tikcfw
    -I${ASCEND_TOOLKIT_HOME}/acllib/include
    -I${ASCEND_TOOLKIT_HOME}
    -I${ASCEND_TOOLKIT_HOME}/include
    -I${ASCEND_TOOLKIT_HOME}/compiler/tikcpp/tikcfw/impl
    -I${ASCEND_TOOLKIT_HOME}/compiler/tikcpp/tikcfw/interface
    -I${ASCEND_TOOLKIT_HOME}/${ARCH_PREFIX}/pkg_inc/runtime/runtime
    -I${ASCEND_TOOLKIT_HOME}/${ARCH_PREFIX}/include
    -I${ASCEND_TOOLKIT_HOME}/${ARCH_PREFIX}/include/aclnn/opdev
    -I${ASCEND_TOOLKIT_HOME}/${ARCH_PREFIX}/tikcpp/tikcfw
    -I${CATLASS_DIR}/include
    -I${ASCEND_TOOLKIT_HOME}/opp/built-in/op_impl/ai_core/tbe/impl/ascendc/common/catlass/include
    -I${ASCEND_TOOLKIT_HOME}/${ARCH_PREFIX}/include/graph/
    -I${SHMEM_INSTALL_DIR}/shmem/include
    -I${SHMEM_INSTALL_DIR}/memfabric_hybrid/include/smem/device
    -I${SHMEM_INSTALL_DIR}/shmem/src/device
    -I${MK_SOURCE_DIR}/blade/builder/include
    -I${MK_SOURCE_DIR}/blade/runtime/src/inc/common
        -I${MK_SOURCE_DIR}/blade/runtime/src/inc/device
        -I${MK_SOURCE_DIR}/blade/runtime/src/inc/host
        -I${MK_SOURCE_DIR}/blade/runtime/include
    -I${MK_SOURCE_DIR}/blade/callbacks
)

if (DEFINED ENV{ENABLE_PLATFORM_A5} AND "$ENV{ENABLE_PLATFORM_A5}" STREQUAL "ON")

set(MK_CCE_COMMON_INCLUDES
    ${MK_CCE_COMMON_INCLUDES}
    -I${3RDPARTY_SRC_DIR}/catlass_a5/include
    -I${ASCEND_TOOLKIT_HOME}/opp/built-in/op_impl/ai_core/tbe/impl/ascendc/common/catlass/include
)

else()

set(MK_CCE_COMMON_INCLUDES
    ${MK_CCE_COMMON_INCLUDES}
    -I${3RDPARTY_SRC_DIR}/catlass/include
    -I${ASCEND_TOOLKIT_HOME}/opp/built-in/op_impl/ai_core/tbe/impl/ascendc/common/catlass/include
)

endif()

set(MK_CCE_COMMON_FLAGS
    -c
    -O2
    -xcce
    -std=c++17
    --cce-aicore-only
    -Wno-macro-redefined
    # -D__ENABLE_ASCENDC_PRINTF__
    # -DASCENDC_DUMP
)

# ── 构建 libmk_operators.a 静态库（给 C++ exe 用）──────────────────
# 包含 C++ 注册代码和 host tiling 实现，不含 Python 绑定代码

target_include_directories(mk_operators
    PUBLIC
        "${MK_SOURCE_DIR}/blade/builder/include"
        "${MK_SOURCE_DIR}/blade/runtime/include"
        "${ASCEND_TOOLKIT_HOME}/${ARCH_PREFIX}/include"
        "${ASCEND_TOOLKIT_HOME}/${ARCH_PREFIX}/include/graph"
        "${ASCEND_TOOLKIT_HOME}/tools/tikicpulib/lib/include"
        "${CMAKE_CURRENT_SOURCE_DIR}"
        "${CMAKE_CURRENT_BINARY_DIR}"
        ${_ALL_OPERATOR_INCLUDES}
)

target_compile_options(mk_operators
    PRIVATE
        ${LIBMEGA_EXTRA_FLAGS}
        -fPIC
)

target_link_libraries(mk_operators
    PUBLIC
        mk_system_builder
)

set_target_properties(mk_operators PROPERTIES
    ARCHIVE_OUTPUT_DIRECTORY "${MK_OUTPUT_DIR}/lib"
    POSITION_INDEPENDENT_CODE ON
)

if (DEFINED ENV{ENABLE_PLATFORM_A5} AND "$ENV{ENABLE_PLATFORM_A5}" STREQUAL "ON")
    mk_add_operator(gather_v2 vec)
    mk_add_operator(matmul_mxfp8 cube)
    mk_add_operator(rms_norm_dynamic_mxfp8 vec)
    mk_add_operator(quant_lightning_indexer mix)
    mk_add_operator(moe_gating_topk vec)
    mk_add_operator(matmulA5 cube)
    mk_add_operator(matmulA5_fp8 cube)
    mk_add_operator(matmulA5_w4a8 mix)
    mk_add_operator(swiglu_group_quant vec)
    mk_add_operator(rms_norm_rope_scatter vec)
    mk_add_operator(dynamic_quant_v2 vec)
    mk_add_operator(kv_quant_sparse_flash_attention mix)
    mk_add_operator(grouped_matmul_w4a8 mix)
    mk_add_operator(grouped_matmul_w8a8 cube)
    mk_add_operator(matmul_transpose cube)
    mk_add_operator(dynamic_mx_quant vec)
    mk_add_operator(matmul_rope mix)
    # Cast half of matmul_rope (alias of its source tree): the workSpace is a
    # real graph tensor between cast and matmul, so no in-kernel CrossCore.
    mk_add_operator(matmul_rope_cast vec matmul_rope)
    # Fine-grained single-op path (MK_MATMUL_ROPE_CAST_IN_PREV=1): X is BF16
    # from q_b_proj's fixpipe cast; no cast half, no workSpace.
    mk_add_operator(matmul_rope_fine mix matmul_rope)
    mk_add_operator(indexer_rope vec)
    mk_add_example(gather_v2)
    mk_add_example(matmul_mxfp8)
    mk_add_example(rms_norm_dynamic_mxfp8)
    mk_add_example(quant_lightning_indexer)
    mk_add_example_with_shmem(all_gather)
    mk_add_operator(all_gather vec)
    mk_add_example_with_shmem(moe_dispatch)
    mk_add_operator(moe_dispatch vec)
    mk_add_example_with_shmem(moe_combine)
    mk_add_operator(moe_combine vec)
    mk_add_example_with_shmem(moe_metadata_exchange)
    mk_add_operator(moe_metadata_exchange vec)
    mk_add_operator(moe_finalize_routing_v2 vec)
    mk_add_operator(add_rms_norm vec)
    mk_add_example_with_shmem(all_reduce)
    mk_add_operator(all_reduce vec)
    mk_add_example(moe_gating_topk)
    mk_add_example(matmulA5)
    mk_add_example(matmulA5_fp8)
    mk_add_operator(matmulA5_fp8_2d cube)
    mk_add_example_with_shmem(matmulA5_fp8_2d)
    mk_add_example(matmulA5_w4a8)
    mk_add_example(swiglu_group_quant)
    mk_add_example(rms_norm_rope_scatter)
    mk_add_example(dynamic_quant_v2)
    mk_add_example(kv_quant_sparse_flash_attention)
    mk_add_example(grouped_matmul_w4a8)
    mk_add_example(grouped_matmul_w8a8)
    mk_add_example(matmul_transpose)
    mk_add_example(dynamic_mx_quant)
    mk_add_example(add_rms_norm)
    mk_add_operator(rms_norm vec)
    mk_add_example(rms_norm)
    mk_add_example(matmul_rope)
    mk_add_operator(moe_token_unpermute vec)
    mk_add_operator(swiglu vec)
    mk_add_example(moe_token_unpermute)
    mk_add_operator(cumsum vec)
    mk_add_example(cumsum)
    mk_add_operator(compact_active_experts vec)
    mk_add_example(moe_finalize_routing_v2)
    mk_add_operator(moe_init_routing_v3 vec)
    mk_add_example(moe_init_routing_v3)
    mk_add_operator(moe_sort_expertidx_and_token_count vec)
    mk_add_example(moe_sort_expertidx_and_token_count)
    mk_add_operator(abs vec)
    mk_add_example(abs)
    mk_add_operator(add vec)
    mk_add_example(add)
    mk_add_operator(layer_norm_v4 vec)
    mk_add_example(layer_norm_v4)
    mk_add_operator(layer_norm_v4_a5 vec)
    mk_add_example(layer_norm_v4_a5)
    mk_add_operator(scatter_update vec)
    mk_add_example(scatter_update)
    mk_add_operator(arg_max_v2 vec)
    mk_add_example(arg_max_v2)
    mk_add_operator(equal vec)
    mk_add_example(equal)
    mk_add_operator(index vec)
    mk_add_example(index)
    mk_add_operator(scatter_update_scalar vec)
    mk_add_example(scatter_update_scalar)
    mk_add_operator(select_v2 vec)
    mk_add_example(select_v2)
    mk_add_operator(zeros_like vec)
    mk_add_example(zeros_like)
    mk_add_operator(concat_D vec)
    mk_add_example(concat_D)
    mk_add_operator(mask_embedding vec)
    mk_add_example(mask_embedding)
    mk_add_operator(masked_fill vec)
    mk_add_example(masked_fill)
else()
    mk_add_operator(matmul cube)
    mk_add_operator(grouped_matmul cube)
    mk_add_operator(add_rms_norm vec)
    mk_add_operator(rms_norm vec)
    mk_add_operator(gather_v2 vec)
    mk_add_operator(swiglu_forward vec)
    mk_add_operator(rope vec)
    mk_add_operator(reshape_and_cache_nd vec)
    mk_add_operator(moe_init_routing vec)
    mk_add_operator(moe_finalize_routing_v2 vec)
    mk_add_operator(moe_compute_expert_tokens vec)
    mk_add_operator(moe_gating_topk_softmax vec)
    mk_add_operator(flash_attention_infer mix)
    mk_add_operator(all_reduce vec)
    mk_add_operator(all_gather vec)
    mk_add_operator(rain_fusion_attention mix)
    mk_add_example(matmul)
    mk_add_example(grouped_matmul)
    mk_add_example(add_rms_norm)
    mk_add_example(rms_norm)
    mk_add_example(gather_v2)
    mk_add_example(swiglu_forward)
    mk_add_example(rope)
    mk_add_example(reshape_and_cache_nd)
    mk_add_example(moe_init_routing)
    mk_add_example(moe_finalize_routing_v2)
    mk_add_example(moe_compute_expert_tokens)
    mk_add_example(moe_gating_topk_softmax)
    mk_add_example(flash_attention_infer)
    mk_add_example(rain_fusion_attention)
    mk_add_example_with_shmem(all_reduce)
    mk_add_example_with_shmem(all_gather)
endif()

# _ALL_OPERATOR_INCLUDES is populated by mk_add_operator() above; attach it to
# mk_operators now (at line 612 it was still empty).
target_include_directories(mk_operators
    PUBLIC
        ${_ALL_OPERATOR_INCLUDES}
)


# ── 构建 blockrt_ops.so 动态库（给 Python 用）──────────────────────
# 包含 Python 绑定代码 (torch_register.cpp + op_api/*.cpp)，
# 不含 C++ 注册代码 (register_*.cpp)，因为 Python 侧不走 blade graph 路径

message("[BUILD_BLOCKRT]enable:${BUILD_BLOCKRT}")
message("[_BLOCKRT_OP_NAMES]:${_BLOCKRT_OP_NAMES}")

if(BUILD_BLOCKRT AND _BLOCKRT_OP_NAMES)
    # 生成 registration_generated.h
    set(_REG_H "${CMAKE_CURRENT_BINARY_DIR}/registration_generated.h")
    file(WRITE ${_REG_H} "// Auto-generated by CMake\n#pragma once\n\n")
    file(APPEND ${_REG_H} "#include <pybind11/pybind11.h>\n\n")

    foreach(h ${_BLOCKRT_OP_PYBIND_HEADERS})
        file(APPEND ${_REG_H} "#include \"${h}\"\n")
    endforeach()

    file(APPEND ${_REG_H} "\nnamespace py = pybind11;\n\n")
    file(APPEND ${_REG_H} "inline void register_all_pybind(py::module_& m) {\n")
    foreach(name ${_BLOCKRT_OP_NAMES})
        file(APPEND ${_REG_H} "    register_${name}_pybind(m);\n")
    endforeach()
    file(APPEND ${_REG_H} "}\n")

    message(STATUS "Generated PyTorch registration for operators: ${_BLOCKRT_OP_NAMES}")

    add_library(blockrt_ops SHARED
        ${CMAKE_CURRENT_SOURCE_DIR}/registration.cpp
        ${_BLOCKRT_OP_PYBIND_SRCS}
    )

    target_compile_definitions(blockrt_ops
        PRIVATE
            TORCH_EXTENSION_NAME=blockrt_ops
    )
    message("TORCH_DIR=${TORCH_DIR}")
    message("TORCH_NPU_DIR=${TORCH_NPU_DIR}")
    target_include_directories(blockrt_ops
        PRIVATE
            ${CMAKE_CURRENT_BINARY_DIR}
            ${CMAKE_CURRENT_SOURCE_DIR}
            ${TORCH_NPU_DIR}/include
            ${TORCH_INCLUDE_DIRS}
            ${PYBIND11_INCLUDE_DIR}
            ${Python3_INCLUDE_DIRS}
            ${_ALL_OPERATOR_INCLUDES}
            ${MK_SOURCE_DIR}/blade/builder/include
            ${MK_SOURCE_DIR}/blade/runtime/include
            ${ASCEND_TOOLKIT_HOME}/include
            ${ASCEND_TOOLKIT_HOME}/include/experiment/runtime
            ${ASCEND_TOOLKIT_HOME}/pkg_inc
            ${ASCEND_TOOLKIT_HOME}/pkg_inc/profiling
            ${ASCEND_TOOLKIT_HOME}/${ARCH_PREFIX}/include
            ${PYTHON_SITE_PACKAGES}/torch_npu/include
    )

    target_compile_options(blockrt_ops
        PRIVATE
            ${LIBMEGA_EXTRA_FLAGS}
            -fPIC
    )

    target_link_directories(blockrt_ops
        PRIVATE
            ${TORCH_NPU_LIB_DIR}
            ${ASCEND_TOOLKIT_HOME}/${ARCH_PREFIX}/lib
            ${ASCEND_TOOLKIT_HOME}/lib64
            ${ASCEND_TOOLKIT_HOME}/${ARCH_PREFIX}/lib64
            ${Python3_LIBRARY_DIRS}
    )

    target_link_libraries(blockrt_ops
        PRIVATE
            -Wl,--whole-archive mk_operators -Wl,--no-whole-archive
            mk_system_builder
            ${Python3_LIBRARIES}
            ascendcl
            runtime
            stdc++
            pthread
            dl
            torch
            ${TORCH_DIR}/lib/libtorch_python.so
            ${TORCH_NPU_DIR}/lib/libtorch_npu.so
    )

    # Build directly into a relocatable output/lib with local MK libraries first.
    set_target_properties(blockrt_ops PROPERTIES
        LIBRARY_OUTPUT_DIRECTORY "${MK_OUTPUT_DIR}/lib"
        OUTPUT_NAME "blockrt_ops"
        PREFIX ""
        SUFFIX ".so"
        BUILD_WITH_INSTALL_RPATH TRUE
        INSTALL_RPATH "$ORIGIN"
        INSTALL_RPATH_USE_LINK_PATH TRUE
    )

    # add_dependencies(blockrt_ops build_add_rms_norm_kernel)
    # Add kernel build dependencies from all registered operators
    get_property(_kernel_deps GLOBAL PROPERTY BLOCKRT_KERNEL_DEPS)
    foreach(dep ${_kernel_deps})
        add_dependencies(blockrt_ops ${dep})
    endforeach()
endif()

# ── Create registration.cpp if it doesn't exist ───────────────────────

if(BUILD_BLOCKRT AND NOT EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/registration.cpp")
    file(WRITE "${CMAKE_CURRENT_SOURCE_DIR}/registration.cpp"
        "// Auto-generated registration stub\n"
        "#include \"registration_generated.h\"\n\n"
        "PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {\n"
        "    register_all_pybind(m);\n"
        "}\n")
endif()

# Native compiler/runtime support is part of the standard platform build.
if("$ENV{ENABLE_PLATFORM_A3}" STREQUAL "ON" OR "$ENV{ENABLE_PLATFORM_A5}" STREQUAL "ON")
    # Keep SDK headers separate from MK's graph/*.h. This helper initializes
    # the CANN compiler only; graph capture/inference belongs to MK and Torch.
    add_library(native_torch_compiler OBJECT EXCLUDE_FROM_ALL
        ${MK_SOURCE_DIR}/blade/builder/python/pybind/native_compiler.cpp)
    set_target_properties(native_torch_compiler PROPERTIES POSITION_INDEPENDENT_CODE ON)
    target_link_libraries(native_torch_compiler PRIVATE pybind11::module)
    target_compile_options(native_torch_compiler PRIVATE ${LIBMEGA_EXTRA_FLAGS})
    target_include_directories(native_torch_compiler PRIVATE
        ${ASCEND_TOOLKIT_HOME}/${ARCH_PREFIX}/include)
    pybind11_add_module(native_torch_rt MODULE
        ${MK_SOURCE_DIR}/blade/builder/python/pybind/native_bind.cpp
        ${MK_SOURCE_DIR}/blade/builder/python/pybind/native_capture.cpp
        ${MK_SOURCE_DIR}/blade/builder/python/pybind/native_collective.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/add_rms_norm/register/register_add_rms_norm.cpp
        $<TARGET_OBJECTS:native_torch_compiler>)
    set_target_properties(native_torch_rt PROPERTIES
        LIBRARY_OUTPUT_DIRECTORY "${MK_OUTPUT_DIR}/lib"
        BUILD_WITH_INSTALL_RPATH TRUE
        INSTALL_RPATH "$ORIGIN"
        INSTALL_RPATH_USE_LINK_PATH TRUE)
    file(MAKE_DIRECTORY ${MK_OUTPUT_DIR}/include)
    configure_file(${MK_SOURCE_DIR}/blade/runtime/include/native_system_args.h
        ${MK_OUTPUT_DIR}/include/native_system_args.h COPYONLY)
    configure_file(${MK_SOURCE_DIR}/blade/runtime/src/inc/common/native_sync.h
        ${MK_OUTPUT_DIR}/include/native_sync.h COPYONLY)
    target_compile_options(native_torch_rt PRIVATE ${LIBMEGA_EXTRA_FLAGS})
    target_include_directories(native_torch_rt PRIVATE
        ${MK_SOURCE_DIR}/blade/builder/include ${MK_SOURCE_DIR}/blade/runtime/include
        ${MK_SOURCE_DIR}/blade/runtime/src/inc/host
        ${CMAKE_CURRENT_SOURCE_DIR}/add_rms_norm/register
        ${ASCEND_TOOLKIT_HOME}/${ARCH_PREFIX}/include/aclnn
        ${ASCEND_TOOLKIT_HOME}/${ARCH_PREFIX}/include/aclnn/opdev)
    mk_target_cann_runtime_headers(native_torch_rt)
    mk_target_cann_capture_features(native_torch_rt)
    target_link_directories(native_torch_rt PRIVATE ${ASCEND_TOOLKIT_HOME}/${ARCH_PREFIX}/lib64)
    target_link_libraries(native_torch_rt PRIVATE mk_system_builder
        ${CMAKE_BINARY_DIR}/blade/runtime/libmega.so ascendcl runtime graph ge_compiler ${CMAKE_DL_LIBS})
    add_dependencies(native_torch_rt build_libmega build_add_rms_norm_kernel mk_capture)
    add_custom_command(TARGET native_torch_rt POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E make_directory ${MK_OUTPUT_DIR}/examples/operators/add_rms_norm
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
            $<TARGET_PROPERTY:build_add_rms_norm_kernel,MK_KERNEL_OBJECT>
            ${MK_OUTPUT_DIR}/examples/operators/add_rms_norm/add_rms_norm.o)
endif()
