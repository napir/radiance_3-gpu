# libgfx1030 serves the gfx103x family (RDNA2: Navi 21/22/23/24, Radeon Pro V620 / RX 6000),
# declared here and nowhere else. Its kernels rely on wave32, replicated-half 16x16x16 matrix
# fragments emulated with DPP lane reads (`v_dot4c_i32_i8_dpp`, `v_dot2c_f32_f16_dpp`,
# `v_fmac_f32_dpp`), software E4M3 conversions, `s_waitcnt_vscnt` store waits, and
# `hipDeviceMallocUncached` P2P scratch/flags. RAD_GPU_TARGETS must name a gfx103x part (or
# gfx10-3-generic).
#
# Built in radiance's tree, or standalone against an installed radiance
# (`cmake -S libgfx1030 -B build -DCMAKE_PREFIX_PATH=<radiance prefix>`, naming the HIP compiler as for
# the tree); see cmake/RadAddPlugin.cmake.
if(NOT COMMAND rad_add_plugin)
  cmake_minimum_required(VERSION 3.21)
  project(libgfx1030 LANGUAGES CXX HIP)
  find_package(radiance REQUIRED)
  rad_plugin_defaults()
endif()

rad_plugin_gpu_targets(R2D_GPU_TARGETS "^gfx103" "^gfx10-3-generic")
if(NOT R2D_GPU_TARGETS)
  message(STATUS
    "libgfx1030: gfx103x (RDNA2) only, and this build targets ${RAD_GPU_TARGETS} -- not built")
  return()
endif()

# R2D_UNITS is generated: libgfx1030/gen_stubs.py writes the list below from the r2d_*.hip files
# present (each "unit|extra flags", mirroring libr4d's R4D_UNITS), so add a unit by adding its
# .hip, not by editing the list. Heaviest units are ordered first so Ninja starts long compiles
# at t=0. Every unit compiles -ffp-contract=off (rad_hipify): the quantised all-reduce requires it,
# for the reason libr4d/CMakeLists.txt gives.
set(R2D_UNITS
  "r2d_ds41_ggml_iq1_s_md_r4f5|"
  "r2d_ds41_ggml_iq1_s_md_chain_r4f5|"
  "r2d_ds41_ggml_iq1_s_md_chain_r2f8|"
  "r2d_ds41_ggml_iq1_s_md_r2f8|"
  "r2d_ds41_ggml_iq2_xxs_md_r4f5|"
  "r2d_gemm_mxfp4a8_tiled|"
  "r2d_gemm_iqr_v1|"
  "r2d_ds41_ggml_iq3_xxs|"
  "r2d_ds41_ggml_iq2_xxs_md_r2f8|"
  "r2d_attn_paged_window_h512|"
  "r2d_attn_paged_window_h256_ta|"
  "r2d_ds41_ggml_iq2_xxs|"
  "r2d_gemm_iqr_rowf32_b23|"
  "r2d_ds41_sparse|"
  "r2d_gemm_w4a8_nt_m64_asym|-Wno-pass-failed"
  "r2d_gemm_fp8a8|"
  "r2d_ds41_ggml_iq1_s|"
  "r2d_ds41_elem|"
  "r2d_attn_paged_h256_gqa6_bs4|"
  "r2d_ds41_ggml_mr_q5_k|"
  "r2d_gdn_recurrent_update_k128_v128_bf16_fp32state|"
  "r2d_gemm_w4a8_nt_m64|-Wno-pass-failed"
  "r2d_ds41_ggml_mr_q6_k_bf16|"
  "r2d_mla|"
  "r2d_ds41_ggml_mr_q6_k_f32|"
  "r2d_gemm_iqr_bf16_b67|"
  "r2d_gemm_iqr_rowf32_b67|"
  "r2d_attn_paged_h256_gqa4_bs4|"
  "r2d_gemm_iqr_bf16_b45|"
  "r2d_gemm_iqr_rowf32_b45|"
  "r2d_rmsnorm_quant_i8|"
  "r2d_attn_paged_window|"
  "r2d_ar_entry|"
  "r2d_ar_gather_2rank|"
  "r2d_ar_gather_Nrank|"
  "r2d_ar_ln_had_quant_i8|"
  "r2d_ar_mhc_pcn|"
  "r2d_ar_oneshot_2rank_exact|"
  "r2d_ar_oneshot_2rank_wht6|"
  "r2d_ar_oneshot_Nrank_exact|"
  "r2d_ar_twoshot_Nrank_exact|"
  "r2d_ar_twoshot_Nrank_ti8|"
  "r2d_attn_dense_bf16|"
  "r2d_attn_dense_f32|"
  "r2d_attn_dense_rope_h64|"
  "r2d_attn_embed_h128_bf16|"
  "r2d_attn_embed_h64_bf16|"
  "r2d_attn_gen|"
  "r2d_attn_kv_sink_h256|"
  "r2d_attn_paged_gqa8|"
  "r2d_attn_paged_h128_gqa1|"
  "r2d_attn_paged_h128_gqa16|"
  "r2d_attn_paged_h128_gqa2|"
  "r2d_attn_paged_h128_gqa2w|"
  "r2d_attn_paged_h128_gqa4|"
  "r2d_attn_paged_h128_gqa7|"
  "r2d_attn_paged_h128_gqa8w|"
  "r2d_attn_paged_h256_gqa12|"
  "r2d_attn_paged_h256_gqa2|"
  "r2d_attn_paged_h256_gqa2_bs4|"
  "r2d_attn_paged_h256_gqa3_bs4|"
  "r2d_attn_paged_h256_gqa4|"
  "r2d_attn_paged_h256_gqa6|"
  "r2d_attn_paged_h256_gqa8_bs4|"
  "r2d_attn_paged_window_h256|"
  "r2d_attn_paged_window_h256_ahead|"
  "r2d_attn_paged_window_h256_gqa48|"
  "r2d_attn_paged_window_h512_ta|"
  "r2d_attn_rel|"
  "r2d_attn_vit_h72_bf16|"
  "r2d_attn_window_small_h64|"
  "r2d_audio|"
  "r2d_conv2d_nhwc|"
  "r2d_conv_t1d|"
  "r2d_dflash_conv_fused|"
  "r2d_dfly|"
  "r2d_ds41_ggml|"
  "r2d_ds41_ggml_f32|"
  "r2d_ds41_ggml_iq1_s_md|"
  "r2d_ds41_ggml_iq1_s_md_chain|"
  "r2d_ds41_ggml_iq1_s_mdd|"
  "r2d_ds41_ggml_iq2_xxs_md|"
  "r2d_ds41_ggml_iq2_xxs_mdd|"
  "r2d_ds41_ggml_iq4_nl|"
  "r2d_ds41_ggml_mr|"
  "r2d_ds41_ggml_mr_q8_0|"
  "r2d_ds41_ggml_q5_k|"
  "r2d_ds41_ggml_q6_k|"
  "r2d_ds41_ggml_q8_0|"
  "r2d_ds41_walk|"
  "r2d_dsa|"
  "r2d_engram_bf16|"
  "r2d_fused_quant_fp8|"
  "r2d_gdn_chunk_scan|"
  "r2d_gdn_conv_w4_h128_bf16|"
  "r2d_gdn_gated_rmsnorm_h128_bf16|"
  "r2d_gdn_kkt_solve|"
  "r2d_gemm_bf16_nt_m16|"
  "r2d_gemm_bf16_nt_m64|"
  "r2d_gemm_bf16_nt_tiled|"
  "r2d_gemm_fp8_f32scale|"
  "r2d_gemm_fp8a16_m1|"
  "r2d_gemm_iqr|"
  "r2d_gemm_mxfp4a8_decode|"
  "r2d_gemm_mxfp4a8_gated|"
  "r2d_gemm_mxfp4a8_gemv|"
  "r2d_gemm_mxfp4a8_nt_m64|-Wno-pass-failed"
  "r2d_gemm_mxfp4a8_tiled2_big|"
  "r2d_gemm_mxfp4a8_tiled2_small|"
  "r2d_gemm_nt_bias|"
  "r2d_gemm_nt_f32|"
  "r2d_gemm_w2a8_nt|"
  "r2d_gemm_w4a16_nt_m64|-Wno-pass-failed"
  "r2d_gemm_w4a8_tiled|"
  "r2d_gemm_w5a16_nt_m64|-Wno-pass-failed"
  "r2d_gemm_w8a16_nt_m64|-Wno-pass-failed"
  "r2d_gemm_w8a8_nt_m64|"
  "r2d_gemm_w8a8_tiled|"
  "r2d_gemm_wpa8i8_tiled|"
  "r2d_givens_dense|"
  "r2d_givens_rotate|"
  "r2d_hc_bf16|"
  "r2d_hc_read|"
  "r2d_idx_pool_gated_f32|"
  "r2d_idx_score_bf16|"
  "r2d_ihc_bf16|"
  "r2d_logits_gemm|-Wno-pass-failed"
  "r2d_logits_vocab|"
  "r2d_lora_bf16|"
  "r2d_mla_kv_bf16|"
  "r2d_mla_sink|"
  "r2d_model_bf16|"
  "r2d_moe|"
  "r2d_moe_gemm_bf16|"
  "r2d_moe_gemm_q|"
  "r2d_moe_gemv|"
  "r2d_moe_iqr|"
  "r2d_moe_mxfp4|"
  "r2d_mtp_enter|"
  "r2d_nemochonk|"
  "r2d_nemotron_bf16|"
  "r2d_ngram_ids|"
  "r2d_p2p_copy2d|"
  "r2d_prefetch|"
  "r2d_qk_norm_rope_gate|"
  "r2d_qsa_score_bf16|"
  "r2d_qsa_select_bf16|"
  "r2d_qsa_work_bkey_tail_bf16|"
  "r2d_quant_act_fp8|"
  "r2d_router_gemm_scatter|"
  "r2d_router_scatter|"
  "r2d_router_sigmoid_topk_f32|"
  "r2d_router_topk_bf16|"
  "r2d_rowtopk_bf16|"
  "r2d_sam_attn_bf16|"
  "r2d_scale_rows_bf16|"
  "r2d_upscaler|"
  "r2d_vsa|"
)
# The 7 GEMM/logits units above carry -Wno-pass-failed to silence LLVM's
# -Wpass-failed=transform-warning on their largest software-WMMA (MT, NPW) / MT template
# instantiations while preserving #pragma unroll on all smaller decode/verify instantiations.

set(R2D_SRC "")
foreach(u ${R2D_UNITS})
  string(REPLACE "|" ";" parts "${u}")
  list(GET parts 0 unit)
  list(LENGTH parts n)
  set(extra "")
  if(n GREATER 1)
    list(GET parts 1 extra)
  endif()
  set(src "${CMAKE_CURRENT_SOURCE_DIR}/${unit}.hip")
  if(NOT EXISTS "${src}")
    message(FATAL_ERROR "libgfx1030 unit ${unit}.hip is missing from ${CMAKE_CURRENT_SOURCE_DIR}")
  endif()
  if(extra)
    set_source_files_properties("${src}" PROPERTIES COMPILE_OPTIONS "${extra}")
  endif()
  list(APPEND R2D_SRC "${src}")
endforeach()

# The host sources are declaration only: the row table, weight layouts and relayouts, operand
# descriptions and fusion claims, plus the weak stub file (0 stubs when complete). They are pure
# host C++ that includes neither r2d.h nor hip_runtime.h, so these tables compile and can be
# inspected without ROCm.
set(R2D_DECLARATION r2d_rows.cpp r2d_layout.cpp r2d_fp8_layout.cpp r2d_iqr_layout.cpp
                    r2d_shapes.cpp r2d_fuse.cpp r2d_stubs.cpp r2d_hsimd.cpp)
include(${CMAKE_CURRENT_LIST_DIR}/../cmake/RadSimdLevels.cmake)
rad_simd_level_objects(r2d_hsimd ${CMAKE_CURRENT_SOURCE_DIR}/r2d_hsimd_kernels.cpp R2D_HSIMD_OBJS
                       DEFINE R2D_HSIMD_LEVEL INCLUDES ${CMAKE_CURRENT_SOURCE_DIR})
list(APPEND R2D_DECLARATION ${R2D_HSIMD_OBJS})

# The native-block GEMMs' layout (planes -> llama.cpp's blocks) uses libquant's one definition of the
# blocks, compiled in when libquant's sources are beside libgfx1030 (in radiance's tree).
set(R2D_GGML_DIR ${CMAKE_CURRENT_SOURCE_DIR}/../libquant)
if(EXISTS ${R2D_GGML_DIR}/lq_ggml_planes.cpp)
  list(APPEND R2D_DECLARATION r2d_ds41_ggml_layout.cpp ${R2D_GGML_DIR}/lq_ggml_planes.cpp
       ${R2D_GGML_DIR}/lq_ggml_dequant.cpp ${R2D_GGML_DIR}/lq_ggml_tables.cpp)
  set(R2D_HAVE_GGML 1)
endif()

rad_add_plugin(libgfx1030 kernels
  SOURCES     ${R2D_DECLARATION}
  HIP_SOURCES ${R2D_SRC}
  GPU_TARGETS ${R2D_GPU_TARGETS}
  INCLUDES    ${CMAKE_CURRENT_SOURCE_DIR})

if(R2D_HAVE_GGML)
  target_compile_definitions(libgfx1030 PRIVATE R2D_HAVE_GGML=1)
  target_include_directories(libgfx1030 PRIVATE ${R2D_GGML_DIR})
endif()

# rad_plugin_info's build_target is this build's own target list, spelled as the device reports its
# arch, because the loader warns when a plugin claims a card the running device is not
# (core/plugin/loader.cpp, target_covers).
string(REPLACE ";" " " R2D_BUILD_TARGET "${R2D_GPU_TARGETS}")
target_compile_definitions(libgfx1030 PRIVATE R2D_BUILD_TARGET="${R2D_BUILD_TARGET}")

# Catalogue & fusion dump: prints every row and, on a card, calls each launch with a minimal valid
# input and checks declared fusion chains against their component ops.
add_executable(r2d_selftest ${CMAKE_CURRENT_SOURCE_DIR}/r2d_selftest.cpp)
target_link_libraries(r2d_selftest PRIVATE radiance::abi ${CMAKE_DL_LIBS} ${RAD_HIP_RUNTIME})
target_include_directories(r2d_selftest PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
set_target_properties(r2d_selftest PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
install(TARGETS r2d_selftest RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})

# Interface parity with libr4d (r2d_parity.cpp): schemas, rows, constraints, tunables and the
# concurrency/collective promises, compared table against table. Built when both targets exist.
if(TARGET libr4d)
  add_executable(r2d_parity ${CMAKE_CURRENT_SOURCE_DIR}/r2d_parity.cpp)
  target_link_libraries(r2d_parity PRIVATE radiance::abi ${CMAKE_DL_LIBS})
  set_target_properties(r2d_parity PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
endif()

# C++17 matches libr4d/libhalo across all ported device translation units.
set_target_properties(libgfx1030 PROPERTIES HIP_STANDARD 17 HIP_STANDARD_REQUIRED ON)
