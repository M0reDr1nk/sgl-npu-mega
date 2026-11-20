# ── Kernel source list ──────────────────────────────────────────────────────
# add_rms_norm has a single vec kernel; list all kernel .cpp here

set(ADD_RMS_NORM_KERNEL_SOURCES
    ${CMAKE_CURRENT_SOURCE_DIR}/register/op_kernel/add_rms_norm.cpp
)

# ── ccec compiler flags ─────────────────────────────────────────────────────

set(OPS_CCEC_FLAGS
    -O2 -g -xcce -std=c++17
    --cce-aicore-only
    --cce-aicore-arch=dav-c220-vec
    -DCATLASS_ARCH=2201
)

file(GLOB_RECURSE ADD_RMS_NORM_KERNEL_HEADERS CONFIGURE_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/register/op_kernel/*.h"
    "${CMAKE_CURRENT_SOURCE_DIR}/register/op_kernel/*.hpp"
)

set(OPS_CCEC_INCLUDE_DIR
    -I${ASCEND_TOOLKIT_HOME}/compiler/tikcpp/tikcfw
    -I${ASCEND_TOOLKIT_HOME}/acllib/include
    -I${ASCEND_TOOLKIT_HOME}
    -I${ASCEND_TOOLKIT_HOME}/include
    -I${ASCEND_TOOLKIT_HOME}/compiler/tikcpp/tikcfw/impl
    -I${ASCEND_TOOLKIT_HOME}/compiler/tikcpp/tikcfw/interface
    -I${ASCEND_TOOLKIT_HOME}/aarch64-linux/pkg_inc/runtime/runtime
    -I${ASCEND_TOOLKIT_HOME}/aarch64-linux/include
    -I${ASCEND_TOOLKIT_HOME}/aarch64-linux/include/aclnn/opdev
    -I${ASCEND_TOOLKIT_HOME}/aarch64-linux/tikcpp/tikcfw
    -I${3RDPARTY_SRC_DIR}/catlass/include
    -I${ASCEND_TOOLKIT_HOME}/opp/built-in/op_impl/ai_core/tbe/impl/ascendc/common/catlass/include
    -I${ASCEND_TOOLKIT_HOME}/aarch64-linux/include/graph/
    -I${SHMEM_INSTALL_DIR}/shmem/include
    -I${SHMEM_INSTALL_DIR}/memfabric_hybrid/include/smem/device
    -I${SHMEM_INSTALL_DIR}/shmem/src/device
    -I${MK_SOURCE_DIR}/blade/builder/include
    -I${MK_SOURCE_DIR}/blade/runtime/include
    -I${MK_SOURCE_DIR}/examples/callbacks
    -I${CMAKE_CURRENT_SOURCE_DIR}/register/op_host
    -I${CMAKE_CURRENT_SOURCE_DIR}/register/op_kernel
)

# ── ccec compiles AscendC kernel .cpp → kernel .o ───────────────────────────

set(_objs "")
foreach(kernel_src ${ADD_RMS_NORM_KERNEL_SOURCES})
    get_filename_component(src_name ${kernel_src} NAME_WE)
    set(kernel_tmp_obj "${ASCENDC_OPS_DIR}/add_rms_norm/${src_name}.tmp.o")
    set(kernel_obj "${ASCENDC_OPS_DIR}/add_rms_norm/${src_name}.o")
    list(APPEND _objs ${kernel_obj})

    if(BUILD_KERNELS)
        add_custom_command(
            OUTPUT ${kernel_obj}
            COMMAND ${CMAKE_COMMAND} -E make_directory ${ASCENDC_OPS_DIR}/add_rms_norm
            COMMAND ${CCEC} ${OPS_CCEC_FLAGS} ${OPS_CCEC_INCLUDE_DIR}
                -c -o ${kernel_tmp_obj} ${kernel_src}
            COMMAND ${ASCEND_LD}
                -m aicorelinux -Ttext=0 -static
                -o ${kernel_obj} ${kernel_tmp_obj}
            DEPENDS ${kernel_src} ${ADD_RMS_NORM_KERNEL_HEADERS}
            COMMENT "ccec: ${src_name}.cpp → ${src_name}.o"
        )
    endif()
endforeach()

if(NOT BUILD_KERNELS)
    foreach(kobj ${_objs})
        if(NOT EXISTS ${kobj})
            message(FATAL_ERROR "Prebuilt kernel object not found: ${kobj}\n"
                "Re-run: cmake -DBUILD_KERNELS=ON")
        endif()
    endforeach()
    message(STATUS "Using prebuilt add_rms_norm kernel objects (BUILD_KERNELS=OFF)")
endif()

add_custom_target(add_rms_norm_kernels ALL DEPENDS ${_objs})

# ── Host library ─────────────────────────────────────────────────────────────
# Contains op_api + torch_register, for Python binding via blockrt_ops.so

add_library(add_rms_norm_host STATIC
    ${CMAKE_CURRENT_SOURCE_DIR}/register/op_host/op_api/add_rms_norm.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/register/op_host/torch_register.cpp
)

if(TARGET blockrt_ops)
    target_link_libraries(add_rms_norm_host PUBLIC blockrt_ops)
endif()

target_include_directories(add_rms_norm_host PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/register/op_host
    ${CMAKE_CURRENT_SOURCE_DIR}/register/op_host/op_api
    ${CMAKE_CURRENT_SOURCE_DIR}/register
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${Python3_INCLUDE_DIRS}
    ${TORCH_INCLUDE_DIRS}
    ${PYBIND11_INCLUDE_DIR}
    ${ASCEND_TOOLKIT_HOME}/include
    ${ASCEND_TOOLKIT_HOME}/include/experiment/runtime
    ${ASCEND_TOOLKIT_HOME}/aarch64-linux/include
    ${PYTHON_SITE_PACKAGES}/torch_npu/include
    ${ASCEND_TOOLKIT_HOME}/pkg_inc
    ${ASCEND_TOOLKIT_HOME}/pkg_inc/profiling
)

target_compile_options(add_rms_norm_host PRIVATE -fPIC)

# ── Register with the top-level aggregation ──────────────────────────────────

set_property(GLOBAL APPEND PROPERTY BLOCKRT_HOST_LIBS add_rms_norm_host)
set_property(GLOBAL APPEND PROPERTY BLOCKRT_KERNEL_OBJECTS ${_objs})
set_property(GLOBAL APPEND PROPERTY BLOCKRT_KERNEL_DEPS add_rms_norm_kernels)
set_property(GLOBAL APPEND PROPERTY BLOCKRT_OP_NAMES add_rms_norm)
file(RELATIVE_PATH _rel_header ${CMAKE_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/register/op_host/torch_register.h)
set_property(GLOBAL APPEND PROPERTY BLOCKRT_OP_PYBIND_HEADERS ${_rel_header})