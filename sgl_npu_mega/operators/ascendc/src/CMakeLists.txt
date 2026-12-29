# Parent sgl-npu-mega build sets MK_SOURCE_DIR through find_package(megakernel),
# pointing at the installed bladert package.
if(NOT MK_SOURCE_DIR)
    message(FATAL_ERROR
        "MK_SOURCE_DIR is not set. Configure through the parent project, which "
        "calls find_package(megakernel) from the installed bladert wheel.")
endif()
if(NOT EXISTS "${MK_BLADE_ROOT}/runtime/include/pk_kernel.h")
    message(FATAL_ERROR
        "Blade payload not found at ${MK_SOURCE_DIR}. "
        "Install the bladert wheel for this platform.")
endif()
if(NOT MK_OUTPUT_DIR)
    get_filename_component(MK_OUTPUT_DIR
        "${CMAKE_CURRENT_LIST_DIR}/../../../output" ABSOLUTE)
endif()

if(NOT ARCH_PREFIX)
    if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(aarch64|arm64)$")
        set(ARCH_PREFIX "aarch64-linux")
    else()
        set(ARCH_PREFIX "x86_64-linux")
    endif()
endif()

set(AICORE_ARCH "c310" CACHE STRING "AI Core architecture (A5 only)")
if(NOT AICORE_ARCH STREQUAL "c310")
    message(FATAL_ERROR "Handwritten AscendC operators support A5 (c310) only")
endif()

set(ASCENDC_RUNTIME_DIR "${MK_OUTPUT_DIR}/ascendc")
set(ASCENDC_KERNELS_DIR "${ASCENDC_RUNTIME_DIR}/kernels")
file(MAKE_DIRECTORY ${ASCENDC_RUNTIME_DIR} ${ASCENDC_KERNELS_DIR})
set(CCEC ${ASCEND_TOOLKIT_HOME}/tools/bisheng_compiler/bin/ccec)
set(ASCEND_LD ${ASCEND_TOOLKIT_HOME}/tools/bisheng_compiler/bin/ld.lld)

option(BUILD_KERNELS "Recompile AscendC kernels with ccec" ON)
option(BUILD_BLOCKRT "Build the PyTorch ascendc_ops extension" ON)

set(MK_CCE_COMMON_INCLUDES
    -I${MK_BLADE_ROOT}/builder/include
    -I${MK_BLADE_ROOT}/runtime/include
    -I${MK_BLADE_ROOT}/runtime/src/inc/host
    -I${MK_BLADE_ROOT}/runtime/src/inc/device
    -I${MK_BLADE_ROOT}/runtime/src/inc/common
    -I${MK_BLADE_ROOT}/callbacks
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
    -I${ASCEND_TOOLKIT_HOME}/${ARCH_PREFIX}/include/graph/
)

set(MK_CCE_COMMON_FLAGS
    -c -O2 -xcce -std=c++17 --cce-aicore-only -Wno-macro-redefined
)

set(_ALL_OPERATOR_INCLUDES "")
add_library(mk_operators STATIC)

function(mk_add_operator OP_NAME ARCH_KIND)
    if(ARCH_KIND STREQUAL "cube")
        set(KERNEL_ARCH "dav-c310-cube")
    elseif(ARCH_KIND STREQUAL "vec")
        set(KERNEL_ARCH "dav-c310-vec")
    elseif(ARCH_KIND STREQUAL "mix")
        set(KERNEL_ARCH "dav-c310")
    else()
        message(FATAL_ERROR "Unknown ARCH_KIND=${ARCH_KIND}, expected cube/vec/mix")
    endif()

    set(OP_BASE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/${OP_NAME}")
    set(OP_REGISTER_DIR "${OP_BASE_DIR}/register")
    set(OP_HOST_DIR "${OP_REGISTER_DIR}/op_host")
    set(OP_KERNEL_DIR "${OP_REGISTER_DIR}/op_kernel")

    file(GLOB TILING_SRCS CONFIGURE_DEPENDS "${OP_HOST_DIR}/*tiling*.cpp")
    target_sources(mk_operators PRIVATE "${OP_REGISTER_DIR}/register_${OP_NAME}.cpp" ${TILING_SRCS})

    list(APPEND _ALL_OPERATOR_INCLUDES ${OP_BASE_DIR} ${OP_REGISTER_DIR} ${OP_HOST_DIR} ${OP_KERNEL_DIR})
    set(_ALL_OPERATOR_INCLUDES "${_ALL_OPERATOR_INCLUDES}" PARENT_SCOPE)

    set(KERNEL_SRC "${OP_KERNEL_DIR}/${OP_NAME}.cpp")
    file(GLOB KERNEL_HEADERS
        "${OP_KERNEL_DIR}/*.hpp" "${OP_KERNEL_DIR}/*.h"
        "${OP_HOST_DIR}/*.hpp" "${OP_HOST_DIR}/*.h")
    set(KERNEL_TMP_OBJ "${CMAKE_CURRENT_BINARY_DIR}/${OP_NAME}/register/${OP_NAME}.tmp.o")
    set(KERNEL_OBJ "${CMAKE_CURRENT_BINARY_DIR}/${OP_NAME}/register/${OP_NAME}.o")

    if(BUILD_KERNELS)
        add_custom_command(
            OUTPUT ${KERNEL_OBJ}
            COMMAND ${CMAKE_COMMAND} -E make_directory "${CMAKE_CURRENT_BINARY_DIR}/${OP_NAME}/register"
            COMMAND ${CCEC} ${MK_CCE_COMMON_FLAGS} ${LIBMEGA_EXTRA_FLAGS}
                    --cce-aicore-arch=${KERNEL_ARCH} ${MK_CCE_COMMON_INCLUDES}
                    -o ${KERNEL_TMP_OBJ} ${KERNEL_SRC}
            COMMAND ${ASCEND_LD} -m aicorelinux -Ttext=0 -static -o ${KERNEL_OBJ} ${KERNEL_TMP_OBJ}
            DEPENDS ${KERNEL_SRC} ${KERNEL_HEADERS} ${MK_BLADE_ROOT}/runtime/include/pk_kernel.h
            WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
            COMMENT "Building ${OP_NAME} kernel object"
            VERBATIM
        )
    else()
        set(KERNEL_OBJ "${ASCENDC_KERNELS_DIR}/${OP_NAME}.o")
        if(NOT EXISTS ${KERNEL_OBJ})
            message(FATAL_ERROR "Prebuilt kernel object not found: ${KERNEL_OBJ}")
        endif()
    endif()

    add_custom_target(build_${OP_NAME}_kernel ALL DEPENDS ${KERNEL_OBJ})
    set_property(GLOBAL APPEND PROPERTY BLOCKRT_KERNEL_DEPS build_${OP_NAME}_kernel)
    install(FILES ${KERNEL_OBJ} DESTINATION ${ASCENDC_KERNELS_DIR} RENAME ${OP_NAME}.o)
endfunction()

# Capture-only AscendC operators (registered via MK_DEFINE_OP in libmk_operators.a).
mk_add_operator(moe_init_routing vec)
mk_add_operator(pack_scatter_dsa_c8_kv vec)
mk_add_operator(pack_scatter_dsa_index_k vec)
mk_add_operator(pack_scatter_dsa_index_k_fold vec)
mk_add_operator(split_last_dim vec)

target_include_directories(mk_operators
    PUBLIC
        "${MK_BLADE_ROOT}/builder/include"
        "${MK_BLADE_ROOT}/runtime/include"
        "${ASCEND_TOOLKIT_HOME}/${ARCH_PREFIX}/include"
        "${ASCEND_TOOLKIT_HOME}/${ARCH_PREFIX}/include/graph"
        "${ASCEND_TOOLKIT_HOME}/tools/tikicpulib/lib/include"
        "${CMAKE_CURRENT_SOURCE_DIR}"
        "${CMAKE_CURRENT_BINARY_DIR}"
        ${_ALL_OPERATOR_INCLUDES}
)
target_compile_options(mk_operators PRIVATE ${LIBMEGA_EXTRA_FLAGS} -fPIC)
target_link_libraries(mk_operators PUBLIC bladert_builder)
set_target_properties(mk_operators PROPERTIES
    ARCHIVE_OUTPUT_DIRECTORY "${MK_OUTPUT_DIR}/lib"
    POSITION_INDEPENDENT_CODE ON
)

if(BUILD_BLOCKRT)
    add_library(ascendc_ops SHARED "${CMAKE_CURRENT_SOURCE_DIR}/registration.cpp")
    target_compile_definitions(ascendc_ops PRIVATE TORCH_EXTENSION_NAME=ascendc_ops)
    target_include_directories(ascendc_ops
        PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}
            ${MK_BLADE_ROOT}/builder/include
            ${MK_BLADE_ROOT}/runtime/include
            ${_ALL_OPERATOR_INCLUDES}
            ${TORCH_NPU_DIR}/include
            ${TORCH_INCLUDE_DIRS}
            ${PYBIND11_INCLUDE_DIR}
            ${Python3_INCLUDE_DIRS}
            ${ASCEND_TOOLKIT_HOME}/include
            ${ASCEND_TOOLKIT_HOME}/include/experiment/runtime
            ${ASCEND_TOOLKIT_HOME}/pkg_inc
            ${ASCEND_TOOLKIT_HOME}/pkg_inc/profiling
            ${ASCEND_TOOLKIT_HOME}/${ARCH_PREFIX}/include
    )
    target_compile_options(ascendc_ops PRIVATE ${LIBMEGA_EXTRA_FLAGS} -fPIC)
    target_link_directories(ascendc_ops
        PRIVATE
            ${TORCH_NPU_LIB_DIR}
            ${ASCEND_TOOLKIT_HOME}/${ARCH_PREFIX}/lib
            ${ASCEND_TOOLKIT_HOME}/lib64
            ${ASCEND_TOOLKIT_HOME}/${ARCH_PREFIX}/lib64
            ${Python3_LIBRARY_DIRS}
    )
    target_link_libraries(ascendc_ops
        PRIVATE
            -Wl,--whole-archive mk_operators -Wl,--no-whole-archive
            bladert_builder
            ${Python3_LIBRARIES}
            ascendcl runtime stdc++ pthread dl
            torch
            ${TORCH_DIR}/lib/libtorch_python.so
            ${TORCH_NPU_DIR}/lib/libtorch_npu.so
    )
    # $ORIGIN covers libraries next to this file; do not record host build RPATHs.
    set_target_properties(ascendc_ops PROPERTIES
        LIBRARY_OUTPUT_DIRECTORY "${ASCENDC_RUNTIME_DIR}"
        OUTPUT_NAME "ascendc_ops"
        PREFIX ""
        SUFFIX ".so"
        BUILD_WITH_INSTALL_RPATH TRUE
        INSTALL_RPATH "$ORIGIN"
        INSTALL_RPATH_USE_LINK_PATH FALSE
    )
    get_property(_kernel_deps GLOBAL PROPERTY BLOCKRT_KERNEL_DEPS)
    foreach(dep ${_kernel_deps})
        add_dependencies(ascendc_ops ${dep})
    endforeach()
    install(TARGETS ascendc_ops
        LIBRARY DESTINATION ${ASCENDC_RUNTIME_DIR}
        RUNTIME DESTINATION ${ASCENDC_RUNTIME_DIR}
    )
endif()
