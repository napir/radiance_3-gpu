# libr2d -- RDNA2 (gfx1030 / gfx1031 / gfx1032, `gfx10-3-generic`) kernel library.
#
# RDNA2 is the last AMD GPU family with no matrix cores: no MFMA, no WMMA, no fp8. Every matrix op
# runs on the VALU, and the only acceleration available is the VOP3P dot family -- v_dot2_f32_f16
# and v_dot4_i32_i8 -- at two to four MACs a lane a cycle. The kernels here are wave32, and stage their
# tiles in the 64 KiB of LDS every RDNA2 CU has.
#
# A build targeting other cards skips libr2d. It declares itself for `^gfx103` and for the family
# target the engine compiles its own device code for (`gfx10-3-generic`), so one code object per
# family serves gfx1030/1031/1032: those chips differ in CU count and clocks, not in the
# instructions these kernels issue.
#
# Every hardware-neutral op is delegated to libgeneric (rad_plugin_uses_generic -> 1), which the
# loader ranks right behind this library; the rows here name only what libr2d implements itself.
#
# Built in radiance's tree, or standalone against an installed radiance:
#   cmake -S libr2d -B build-r2d -DCMAKE_PREFIX_PATH=/opt/radiance -DRAD_GPU_TARGETS=gfx1031
if(NOT COMMAND rad_add_plugin)
  cmake_minimum_required(VERSION 3.21)
  project(libr2d LANGUAGES CXX HIP)
  find_package(radiance REQUIRED)
  rad_plugin_defaults()
endif()

rad_plugin_gpu_targets(R2D_GPU_TARGETS "^gfx103" "^gfx10-3")
if(NOT R2D_GPU_TARGETS)
  message(STATUS
    "libr2d: RDNA2 (gfx103x, gfx10-3-generic) only, and this build targets ${RAD_GPU_TARGETS} -- not built")
  return()
endif()

# Every unit is compiled -ffp-contract=off (rad_hipify sets it on all HIP sources): libref
# accumulates in f32 with no FMA and no reassociation, and a contracted kernel would disagree with
# that oracle. Each unit holds its kernels, their entry points and their operand descriptions.
set(R2D_HIP_SRCS
  ${CMAKE_CURRENT_SOURCE_DIR}/r2d_gemm_bf16.hip
  ${CMAKE_CURRENT_SOURCE_DIR}/r2d_gemm_i8a8h.hip
  ${CMAKE_CURRENT_SOURCE_DIR}/r2d_gemm_bias_bf16.hip
  ${CMAKE_CURRENT_SOURCE_DIR}/r2d_moe_gemm.hip
  ${CMAKE_CURRENT_SOURCE_DIR}/r2d_moe_i8.hip
  ${CMAKE_CURRENT_SOURCE_DIR}/r2d_moe_iqr.hip
  ${CMAKE_CURRENT_SOURCE_DIR}/r2d_moe_w4nl.hip
  ${CMAKE_CURRENT_SOURCE_DIR}/r2d_moe_ggml.hip
  ${CMAKE_CURRENT_SOURCE_DIR}/r2d_attn_paged.hip
  ${CMAKE_CURRENT_SOURCE_DIR}/r2d_attn_dense.hip
  ${CMAKE_CURRENT_SOURCE_DIR}/r2d_attn_dense_q.hip
  ${CMAKE_CURRENT_SOURCE_DIR}/r2d_sam_attn.hip
  ${CMAKE_CURRENT_SOURCE_DIR}/r2d_gdn.hip
  ${CMAKE_CURRENT_SOURCE_DIR}/r2d_gdn_recurrent.hip
  ${CMAKE_CURRENT_SOURCE_DIR}/r2d_gdn_conv_recurrent.hip
  ${CMAKE_CURRENT_SOURCE_DIR}/r2d_logits.hip
  ${CMAKE_CURRENT_SOURCE_DIR}/r2d_moe_gather.hip
  ${CMAKE_CURRENT_SOURCE_DIR}/r2d_logits_i8.hip
  ${CMAKE_CURRENT_SOURCE_DIR}/r2d_moe_scatter.hip
  ${CMAKE_CURRENT_SOURCE_DIR}/r2d_router.hip
  ${CMAKE_CURRENT_SOURCE_DIR}/r2d_quant_had.hip
)

set(R2D_DECL_SRCS
  r2d_rows.cpp
  r2d_shapes.cpp
  r2d_layout.cpp
  r2d_layout_i8.cpp
  r2d_iqr_layout.cpp
  r2d_w4nl_layout.cpp
)

# Native GGUF-block grouped expert GEMM (moe_gemm_ggml: DeepSeek-V4.1 experts): layout hooks use
# libquant's one definition of the blocks when built inside radiance's tree.
set(R2D_GGML_DIR ${CMAKE_CURRENT_SOURCE_DIR}/../libquant)
if(EXISTS ${R2D_GGML_DIR}/lq_ggml_planes.cpp)
  list(APPEND R2D_DECL_SRCS
    r2d_ggml_layout.cpp
    ${R2D_GGML_DIR}/lq_ggml_planes.cpp
    ${R2D_GGML_DIR}/lq_ggml_dequant.cpp
    ${R2D_GGML_DIR}/lq_ggml_tables.cpp
  )
  set(R2D_HAVE_GGML 1)
else()
  list(REMOVE_ITEM R2D_HIP_SRCS ${CMAKE_CURRENT_SOURCE_DIR}/r2d_moe_ggml.hip)
endif()

rad_add_plugin(libr2d kernels
  SOURCES     ${R2D_DECL_SRCS}
  HIP_SOURCES ${R2D_HIP_SRCS}
  GPU_TARGETS ${R2D_GPU_TARGETS}
  INCLUDES    ${CMAKE_CURRENT_SOURCE_DIR})

target_include_directories(libr2d PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../kernelcommon)
if(R2D_HAVE_GGML)
  target_compile_definitions(libr2d PRIVATE R2D_HAVE_GGML=1)
  target_include_directories(libr2d PRIVATE ${R2D_GGML_DIR})
endif()

string(REPLACE ";" " " R2D_BUILD_TARGET "${R2D_GPU_TARGETS}")
target_compile_definitions(libr2d PRIVATE R2D_BUILD_TARGET="${R2D_BUILD_TARGET}")
set_target_properties(libr2d PROPERTIES HIP_STANDARD 17 HIP_STANDARD_REQUIRED ON)
