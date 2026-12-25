# Tests are discovered from *_test.cpp; unit, server, scheduler, E2E, and specialized-link tests
# are grouped into domain runner binaries (rad_suite_*) to avoid linking librad_core.a dozens of
# times.
#
# The tiers are labels:
#   unit     a harness binary (rad_test.h) on the host backend
#   perf     a binary's perf_ cases, which assert wall-clock costs; RUN_SERIAL
#   slow     minutes: the kernel replays, the device selftest, the long sweeps
#   gpu      needs a card; RESOURCE_LOCK card
#   oot      rebuilds every bundled plugin out of tree against an install
#   parity   table-parity check between libr4d and libhalo (not in fast)
#   e2e      subprocess engine/converter integration tests
#   kbench   rad-kbench fixture replays
#   fast     every test with none of slow, gpu, oot, perf, e2e, kbench or parity, set at the end
#            of this file: the inner loop (`ctest --preset fast`, or `ctest -L fast`)
#
# The tests named in RAD_TESTS_NO_CORE below do not link rad_core: they supply
# their own recording fake of the declare-phase C ABI (arch_fakes.h), so plugins are tested without
# depending on core/build/'s builder. With the archive linked, a new ABI call missing from the fake
# would pull in rad_builder.cpp.o and collide on every rad_decl_* symbol; without it the error is a
# single undefined reference.
set(RAD_TESTS_NO_CORE qwen3vl_arch_test minimaxh3_limits_test ltx2_vocoder_names_test wan_arch_test wan_vae_test wan_denoiser_test wan_conditioning_test arch_test bailing_hybrid_arch_test breeze_arch_test voxcpm2_arch_test fishomni_arch_test flint_arch_test glm5next_test deepseek41_test ernie55_test ernie55_ffn_test ernie55_attn_test ernie55_dspark_test museglimmer_test nemochonk_test nemotron35_test spark25_arch_test laguna_arch_test relicy2k_test nemotronh_test qwen25_vit_test zimage_arch_test mossimage_arch_test seedvr2_test flashvsr_arch_test kandinskyimagesr_arch_test moe_calib_rows_test mistrallarge5_moe_test mistrallarge5_sdsa_test mistrallarge5_test mistrallarge5_vision_test)

# Pure header-only / standalone host tests grouped into rad_suite_standalone (zero rad_core link).
set(RAD_SUITE_STANDALONE_TESTS
    wan_patch_test wan_unipc_test convert_work_queue_test r4d_bf16_gemm_rows_test
    expert_restore_test r4d_ar_links_test v20_signed_iqr_test rank_cards_test calib_rows_test
    philox_dist_test)

# Shared core/util/rad_util.cpp object compiled once for all no-core tests and standalone GPU helpers.
add_library(rad_test_util OBJECT ${CMAKE_SOURCE_DIR}/core/util/rad_util.cpp)
target_include_directories(rad_test_util PRIVATE ${CMAKE_SOURCE_DIR}/core ${CMAKE_SOURCE_DIR}/abi
                                                 ${CMAKE_BINARY_DIR}/rad_include)

# Grouped domain runner binaries so librad_core.a (~512 MiB) is linked ~12 times instead of ~130
# times. Each test file still registers its own CTest entry (and shards / perf_ entries) via
# `--suite <name>`, keeping per-test isolation, CPU budgets, and `ctest -R <name>` unchanged.
set(RAD_SUITE_CORE_TESTS
    abi_layout_test advance_test async_dma_guard_test build_test caps_cache_test ckpt_store_test
    config_test cputail_test cvec_test diag_test diagnose_test engine_base_refill_test
    engine_memory_guard_test engine_quiet_test fleet_config_test fleet_guard_test gguf_pair_test gpu_family_test hostbench_test
    hostmem_test issue_div_test kernel_contract_test kld_test kv_i4r_test kv_prefix_state_test
    kv_window_test mtp_block_test mtp_rrs_test p4b_kv_ring_test place_test plugin_options_test
    plugin_test shard_auto_test share_test spechub_wiring_test systemone_test xstats_test yarn_test
    calib_rows_device_test)
set(RAD_SUITE_TEXT_TESTS
    adversarial_input_test chat_test chatparse_harmony_test ernie55_chat_test json_test
    mistrallarge5_chat_test
    precompiled_test readout_test spark25_chat_test text_split_test text_test tokenizer_regex_test
    trigger_test wire_test)
set(RAD_SUITE_FORMAT_TESTS
    checkpoint_test encoding_test format_test gen_config_test gen_lora_test ggml_dequant_test
    hf_model_test lora_ops_test lora_test quant_algo_test quant_ggml_test quant_m2xfp_test
    quant_test radfile_keep_test recipe_test torch_zip_test)
set(RAD_SUITE_MISC_TESTS
    clef_test history_test hsdecide_test inkling2_vision_test kandinsky6sr_test laya_test mica_test
    mm_test mtp_couple_plan_test projection_test seedvr2_parity_test spechub_accept_test
    spechub_cooperative_test spechub_couple_test spechub_dflash_couple_test)
set(RAD_SUITE_SERVER_TESTS
    dashboard_test documents_test front_test images_test lifecycle_test server_test shapes_test
    speech_align_test speech_stream_test speech_test stream_test transport_test videos_test)
set(RAD_SUITE_SCHED_TESTS
    audio_gen_test gen_test sched_test shape_test video_gen_test)
set(RAD_SUITE_E2E_TESTS
    engine_e2e_test convert_test clef_decision_test laya_decision_test readout_decision_test
    spark25_convert_test modernbert_e2e_test)
set(RAD_SUITE_LEGACY_TESTS
    chatparse_test chatparse_gemma4_test chatparse_inkling2_test)
set(RAD_SUITE_TOOLS_TESTS
    fixture_test kbench_test tools_test)
set(RAD_SUITE_TOKREF_TESTS
    tokenizer_test tokenizer_perf_test)
set(RAD_SUITE_GBNF_TESTS
    sample_test gbnf_test)
set(RAD_SUITE_R4D_HOST_TESTS
    relayout_parity_test relayout_iqr_test)

set(RAD_GROUPED_TESTS
    ${RAD_SUITE_CORE_TESTS} ${RAD_SUITE_TEXT_TESTS} ${RAD_SUITE_FORMAT_TESTS}
    ${RAD_SUITE_MISC_TESTS} ${RAD_SUITE_SERVER_TESTS} ${RAD_SUITE_SCHED_TESTS}
    ${RAD_SUITE_E2E_TESTS} ${RAD_SUITE_LEGACY_TESTS} ${RAD_SUITE_TOOLS_TESTS}
    ${RAD_SUITE_TOKREF_TESTS} ${RAD_SUITE_GBNF_TESTS} ${RAD_SUITE_R4D_HOST_TESTS}
    ${RAD_SUITE_STANDALONE_TESTS})

# Pure GPU-only *_test.cpp binaries: compiled ONLY when RAD_HIP_FOUND and registered ONLY under
# `gpu` (never as host-skipping `fast;unit` entries).
set(RAD_TESTS_GPU_ONLY
    spechub_device_test r4d_swiglu_rows_device_test nemotron35_device_test
    r4d_ggml_wmma_device_test r4d_bf16_capacity_test glm_device_test
    quant_ggml_gpu_test quant_tcq_gpu_test)

# kbench_mutant_test runs rad-kbench itself against known-bad kernel libraries and exports core
# symbols (ENABLE_EXPORTS ON), so it stays standalone beside rad_suite_tools.
set(RAD_TESTS_WITH_TOOLS kbench_mutant_test)
set(RAD_TESTS_WITH_IFACE "")
set(RAD_TESTS_WITH_TOKREF "")
set(RAD_TESTS_WITH_GBNF_ORACLE "")

# The legacy reply parser as an oracle for core/text/chatparse.h: reuses the objects compiled once
# in tools/CMakeLists.txt (rad_legacy_toolparse_objs).
add_library(rad_legacy_toolparse STATIC $<TARGET_OBJECTS:rad_legacy_toolparse_objs>)
target_link_libraries(rad_legacy_toolparse PUBLIC rad_core)
target_include_directories(rad_legacy_toolparse PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/legacy)
set(RAD_TESTS_WITH_LEGACY "")

# relayout_parity_test and relayout_iqr_test check libr4d's host-only layout sources compiled once
# in rad_test_r4d_host with -ffp-contract=off (grouped into rad_suite_r4d_host).
set(RAD_TESTS_WITH_R4D_HOST "")
add_executable(r3d_moe_iqr_host r3d_moe_iqr_host.cpp ../libr3d/r3dh_moe_iqr_layout.cpp)
target_link_libraries(r3d_moe_iqr_host PRIVATE radiance::abi)
add_test(NAME r3d_moe_iqr_host COMMAND r3d_moe_iqr_host)
set_tests_properties(r3d_moe_iqr_host PROPERTIES LABELS unit)
if(TARGET libr3d)
  add_executable(r3d_moe_iqr_gpu r3d_moe_iqr_gpu.cpp $<TARGET_OBJECTS:rad_test_util>)
  target_link_libraries(r3d_moe_iqr_gpu PRIVATE radiance::abi ${RAD_HIP_RUNTIME} ${CMAKE_DL_LIBS})
  target_compile_options(r3d_moe_iqr_gpu PRIVATE -ffp-contract=off)
  add_dependencies(r3d_moe_iqr_gpu libr3d)
  add_test(NAME r3d_moe_iqr_catalogue COMMAND r3d_moe_iqr_gpu $<TARGET_FILE:libr3d> --catalogue-only)
  set_tests_properties(r3d_moe_iqr_catalogue PROPERTIES LABELS unit)
  add_test(NAME r3d_moe_iqr_gpu COMMAND r3d_moe_iqr_gpu $<TARGET_FILE:libr3d>)
  set_tests_properties(r3d_moe_iqr_gpu PROPERTIES LABELS gpu RESOURCE_LOCK card SKIP_RETURN_CODE 77)
  # sample_topk's radix select against the pool pass it replaces: the decode shapes the engine
  # sends (M 1-2, 157184 logits, a 1024-wide candidate buffer) at the whole width and the narrow
  # top_k values, over random rows, exact ties across the k boundary, a NaN first element and
  # masked tails, held byte for byte to a second library and to a host oracle. A second library
  # argument makes it an A/B (tests/r3d_sample_topk_ab.cpp documents the call). It skips on a card
  # that is not gfx1100.
  add_executable(r3d_sample_topk_ab r3d_sample_topk_ab.cpp)
  target_link_libraries(r3d_sample_topk_ab PRIVATE radiance::abi ${RAD_HIP_RUNTIME} ${CMAKE_DL_LIBS})
  target_compile_options(r3d_sample_topk_ab PRIVATE -ffp-contract=off)
  add_dependencies(r3d_sample_topk_ab libgeneric)
  add_test(NAME r3d_sample_topk_ab COMMAND r3d_sample_topk_ab $<TARGET_FILE:libgeneric>)
  set_tests_properties(r3d_sample_topk_ab PROPERTIES LABELS gpu RESOURCE_LOCK card SKIP_RETURN_CODE 77)
endif()

# NemoChonk indexer microbenchmark (tests/dsa_indexer_bench.cpp): dsa_token_score and
# dsa_token_select timed at N keys by M rows, slot-checksummed, and checked against libref when
# BENCH_REF names a libref.so. Not a correctness gate; the gpu label keeps it out of the default run.
if(RAD_HIP_FOUND AND TARGET libr4d AND TARGET libref)
  add_executable(dsa_indexer_bench dsa_indexer_bench.cpp)
  target_include_directories(dsa_indexer_bench PRIVATE ${CMAKE_SOURCE_DIR}/core ${CMAKE_SOURCE_DIR}/abi
                                             ${CMAKE_BINARY_DIR}/rad_include)
  find_path(RAD_HIP_INCLUDE hip/hip_runtime.h HINTS /opt/rocm/include ENV ROCM_PATH)
  target_include_directories(dsa_indexer_bench SYSTEM PRIVATE ${RAD_HIP_INCLUDE})
  target_compile_definitions(dsa_indexer_bench PRIVATE RAD_HAVE_HIP=1 __HIP_PLATFORM_AMD__=1)
  target_link_libraries(dsa_indexer_bench PRIVATE ${RAD_TEST_CORE} ${RAD_HIP_RUNTIME} ${CMAKE_DL_LIBS})
  add_dependencies(dsa_indexer_bench libr4d libref)
  add_test(NAME dsa_indexer_bench COMMAND dsa_indexer_bench ${RAD_PLUGIN_OUT}/kernels/libr4d.so
                                  2048,131072 1,24 new)
  set_tests_properties(dsa_indexer_bench PROPERTIES LABELS gpu SKIP_RETURN_CODE 77
                       ENVIRONMENT "BENCH_REF=${RAD_PLUGIN_OUT}/kernels/libref.so")
endif()
# Their relayouts' vector loops, at every CPU level (libr4d/r4d_hsimd.h), built for these tests
# whether or not libr4d itself is.
include(${CMAKE_SOURCE_DIR}/cmake/RadSimdLevels.cmake)
rad_simd_level_objects(r4d_hsimd_test ${CMAKE_SOURCE_DIR}/libr4d/r4d_hsimd_kernels.cpp
                       R4D_HSIMD_TEST_OBJS DEFINE R4D_HSIMD_LEVEL
                       INCLUDES ${CMAKE_SOURCE_DIR}/libr4d)
rad_simd_level_objects(r3dh_hsimd_test ${CMAKE_SOURCE_DIR}/libr3d/r3dh_hsimd_kernels.cpp
                       R3DH_HSIMD_TEST_OBJS DEFINE R3DH_HSIMD_LEVEL
                       INCLUDES ${CMAKE_SOURCE_DIR}/libr3d)
add_library(rad_test_r4d_host STATIC
  ${CMAKE_SOURCE_DIR}/libr4d/r4d_layout.cpp
  ${CMAKE_SOURCE_DIR}/libr4d/r4d_fp8_layout.cpp
  ${CMAKE_SOURCE_DIR}/libr4d/r4d_hsimd.cpp
  ${R4D_HSIMD_TEST_OBJS})
target_include_directories(rad_test_r4d_host PUBLIC
  ${CMAKE_SOURCE_DIR}/libr4d ${CMAKE_SOURCE_DIR}/abi ${CMAKE_SOURCE_DIR}/core)
target_compile_options(rad_test_r4d_host PRIVATE -ffp-contract=off)

# ref2va_pack_test checks the Ref2VA sequence packing (arch/minimaxh3/rad_ref2va_pack.cpp, a
# device-free TU of the plugin) against golden vectors generated from the reference implementation
# by tests/data/ref2va/gen_golden.py. It is pure host arithmetic, so like arch_test it links no
# core; only rad_json (the JSON DOM its golden reader uses).
set(RAD_TESTS_WITH_PACK ref2va_pack_test)

# vae_geom_test checks the encode geometry (arch/minimaxh3/rad_vae_geom.cpp) the same way: golden
# vectors generated by running the reference VAEs' own encoders on CPU
# (tests/data/vae_geom/gen_golden.py). Also device-free, also links no core.
set(RAD_TESTS_WITH_VAE_GEOM vae_geom_test)

# Chat templates (copied from the model repositories) and media samples, passed by absolute path so
# test binaries can run from anywhere.
set(RAD_CHAT_FIXTURES ${CMAKE_CURRENT_SOURCE_DIR}/data/chat)
set(RAD_MEDIA_FIXTURES ${CMAKE_CURRENT_SOURCE_DIR}/data/media)
# Checked-in golden blobs (tests/data/golden), read at test time (tests/uocr_resample_golden.h).
set(RAD_GOLDEN_FIXTURES ${CMAKE_CURRENT_SOURCE_DIR}/data/golden)

# libstdc++ before rad_core on every test's link line. lld extracts archive members to resolve a
# shared library's imports too: ROCm 10.1's libamdhip64 imports std::string::reserve, which g++-14
# emits weak in rad_graph.cpp.o, and that object pulls in dispatch.cpp.o, whose strong device calls
# silently replace the weak fakes sched_test, ref_test and runtime_test rely on.
set(RAD_TEST_CORE stdc++ rad_core)

# harness_test runs harness_fixture's cases through the harness's command line (rad_test.h).
set(RAD_TESTS_HARNESS harness_test)
add_executable(harness_fixture ${CMAKE_CURRENT_SOURCE_DIR}/harness_fixture.cpp)
set_target_properties(harness_fixture PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/tests)

# Binaries registered as several entries, <bin>_shard<k> running `<bin> --shard k/n`, so their
# cases run in parallel and no entry is the fast tier's long pole.
set(RAD_TEST_SHARDS_gbnf_test 4)
set(RAD_TEST_SHARDS_mtp_block_test 4)
set(RAD_TEST_SHARDS_mtp_rrs_test 14)  # chi-square statistics: ~5 CPU minutes in all (unit;slow)

# ------------------------------------------------------------------ the environment of every test
#
# OMP_WAIT_POLICY=passive and a team of 4: libref, libquant and libavx open OpenMP regions over
# small loops, and with libgomp's default wait every thread of a 32-thread team spins at each
# barrier. Beside other processes that costs 10-100x (a 0.2 s binary takes a minute). Four threads
# keep the multi-threaded paths, rows split across a team, under test.
#
# ROCR_VISIBLE_DEVICES=99 hides every card, so a unit test runs on the host backend on every
# machine: the same code everywhere, and nothing touches a card a server is using. The _card
# entries below run the device tests on a card.
#
# RAD_TEST_STRICT=1: a plugin or fixture this build makes is never legitimately absent, so a test
# that cannot find one fails rather than skips. RAD_TEST_TMPDIR puts radtest::tmpdir() in the build
# tree, on disk, where O_DIRECT works.
#
# RAD_TEST_CPU_BUDGET: a unit binary that spends more CPU seconds than this fails (rad_test.h), so
# a slow case or a spinning thread pool is caught when it lands. Sanitised and Debug builds run
# several times slower and have no budget.
set(RAD_TEST_OMP_THREADS 4)
set(RAD_TEST_TIMEOUT 120 CACHE STRING "Per-test CTest timeout in seconds")
set(RAD_TEST_CPU_BUDGET 10)
set(RAD_TEST_SAN_ENV "")
if(RAD_ASAN)
  list(APPEND RAD_TEST_SAN_ENV "ASAN_OPTIONS=detect_leaks=1" "UBSAN_OPTIONS=print_stacktrace=1")
elseif(RAD_TSAN)
  # libgomp is not instrumented, so its synchronisation would read as races: one thread.
  set(RAD_TEST_OMP_THREADS 1)
  list(APPEND RAD_TEST_SAN_ENV "TSAN_OPTIONS=halt_on_error=1:second_deadlock_stack=1")
endif()
if(RAD_ASAN OR RAD_TSAN OR CMAKE_BUILD_TYPE STREQUAL "Debug")
  set(RAD_TEST_TIMEOUT 600)
  set(RAD_TEST_CPU_BUDGET 0)
endif()
file(MAKE_DIRECTORY ${CMAKE_BINARY_DIR}/tmp)
set(RAD_TEST_OMP_ENV "OMP_WAIT_POLICY=passive" "OMP_NUM_THREADS=${RAD_TEST_OMP_THREADS}")
set(RAD_TEST_CARD_ENV "RADIANCE_HOME=${CMAKE_BINARY_DIR}/radiance_home" ${RAD_TEST_OMP_ENV}
                      "RAD_TEST_STRICT=1" "RAD_TEST_TMPDIR=${CMAKE_BINARY_DIR}/tmp"
                      ${RAD_TEST_SAN_ENV})
set(RAD_TEST_ENV ${RAD_TEST_CARD_ENV} "ROCR_VISIBLE_DEVICES=99")

# Binaries that need more CPU than the default budget, and what costs it. Lower an entry when its
# cost comes down, so the tripwire stays tight.
set(RAD_TEST_CPU_BUDGET_mtp_rrs_test 100)  # chi-square over 2e5..4e5 seeds a case
set(RAD_TEST_CPU_BUDGET_mtp_block_test 40)  # exact enumeration (g up to 4) plus ~1.6e6 chi-square steps over the real shared verify code
set(RAD_TEST_CPU_BUDGET_quant_ggml_test 25)  # llama.cpp's iq1_s and iq2_* grid searches, ~13 s
set(RAD_TEST_CPU_BUDGET_tokenizer_test 20)  # the reference encoder over every corpus: ~3 s built by GCC 16, ~10.5 s by GCC 14 (the image's Ubuntu)
set(RAD_TEST_CPU_BUDGET_arch_test 15)  # every plugin's graph declared; ~10.8 s with the batched-tower case
set(RAD_TEST_CPU_BUDGET_device_test 50)  # the host fallback stubs rad::aql::chains, so this binary links at all and its 83 cases run: the disk-tier park and refill cases are 7 s and 3 s of that, and 40-46 s of CPU is what main and this branch both measure here
set(RAD_TEST_CPU_BUDGET_glm5next_test 20)  # GLM-5.3-Flash's graphs and op schemas: ~4.8 s built by GCC 16, ~10.1 s by GCC 14 (the image's Ubuntu)
set(RAD_TEST_CPU_BUDGET_declare_matrix_test 40)  # full 3-backend (libr4d/libr3d/libhalo) declare matrix across 60 cases (~20.3 s CPU under GCC 14)

# Binaries whose OpenMP team is busy for most of their run, so a parallel ctest counts them as a
# team's worth of slots rather than one.
set(RAD_TESTS_THREADED quant_ggml_test relayout_parity_test)

# A harness binary as a ctest entry, `<bin> -perf_ ARGS...`, labelled unit. Its perf_ cases run in
# <bin>_perf instead (below).
function(rad_unit_test name bin)
  set(_suite "")
  list(FIND ARGN "--suite" _si)
  if(_si GREATER_EQUAL 0)
    math(EXPR _sn "${_si} + 1")
    list(LENGTH ARGN _al)
    if(_sn LESS _al)
      list(GET ARGN ${_sn} _suite)
    endif()
  endif()
  set(budget ${RAD_TEST_CPU_BUDGET})
  if(budget AND DEFINED RAD_TEST_CPU_BUDGET_${name})
    set(budget ${RAD_TEST_CPU_BUDGET_${name}})
  elseif(budget AND _suite AND DEFINED RAD_TEST_CPU_BUDGET_${_suite})
    set(budget ${RAD_TEST_CPU_BUDGET_${_suite}})
  elseif(budget AND DEFINED RAD_TEST_CPU_BUDGET_${bin})
    set(budget ${RAD_TEST_CPU_BUDGET_${bin}})
  endif()
  add_test(NAME ${name} COMMAND ${bin} -perf_ ${ARGN})
  # 77 is the harness's "nothing was checked" (rad_test.h).
  set_tests_properties(${name} PROPERTIES
    LABELS unit
    SKIP_RETURN_CODE 77
    TIMEOUT ${RAD_TEST_TIMEOUT}
    ENVIRONMENT "${RAD_TEST_ENV};RAD_TEST_CPU_BUDGET=${budget}")
  if(bin IN_LIST RAD_TESTS_THREADED OR name IN_LIST RAD_TESTS_THREADED OR (_suite AND _suite IN_LIST RAD_TESTS_THREADED))
    set_tests_properties(${name} PROPERTIES PROCESSORS ${RAD_TEST_OMP_THREADS})
  endif()
endfunction()

# The script CTestTestfile.cmake includes to register the perf_ entries (below).
set(RAD_PERF_SCRIPT "set(RAD_TEST_ENV [==[${RAD_TEST_ENV}]==])\nset(RAD_TEST_TIMEOUT ${RAD_TEST_TIMEOUT})\n")
string(APPEND RAD_PERF_SCRIPT "include([==[${CMAKE_CURRENT_SOURCE_DIR}/perf_entries.cmake]==])\n")

# shipped_plugins_test loads the shipped architecture plugins, which bind the plugin-facing C ABI
# back to the host at dlopen, so like the engine it carries all of rad_core and exports it.
set(RAD_TESTS_WHOLE_CORE shipped_plugins_test generator_lora_engine_test)

# Grouped domain runner binaries: compile each test TU with RAD_TEST_NO_MAIN + RAD_TEST_SUITE
# and link rad_core once per domain instead of once per test file. Supports per-test sharding
# (RAD_TEST_SHARDS_<n>) and perf_ case registration via perf_entries.cmake.
function(rad_add_test_suite suite_bin)
  cmake_parse_arguments(S "NO_CORE" "" "TESTS;EXTRA_SRCS;EXTRA_LIBS;EXTRA_DEFS;EXTRA_INCS" ${ARGN})
  set(srcs ${CMAKE_CURRENT_SOURCE_DIR}/suite_main.cpp ${S_EXTRA_SRCS})
  foreach(n ${S_TESTS})
    set(src ${CMAKE_CURRENT_SOURCE_DIR}/${n}.cpp)
    if(EXISTS ${src})
      list(APPEND srcs ${src})
      set(defs "RAD_TEST_NO_MAIN=1;RAD_TEST_SUITE=\"${n}\"")
      if(S_EXTRA_DEFS)
        list(APPEND defs ${S_EXTRA_DEFS})
      endif()
      set_source_files_properties(${src} PROPERTIES COMPILE_DEFINITIONS "${defs}")
    endif()
  endforeach()
  add_executable(${suite_bin} ${srcs})
  if(S_NO_CORE)
    target_link_libraries(${suite_bin} PRIVATE radiance::abi Threads::Threads ${S_EXTRA_LIBS})
  else()
    target_link_libraries(${suite_bin} PRIVATE ${S_EXTRA_LIBS} ${RAD_TEST_CORE} ${CMAKE_DL_LIBS})
  endif()
  target_compile_definitions(${suite_bin} PRIVATE RAD_CHAT_FIXTURES="${RAD_CHAT_FIXTURES}"
                                                  RAD_MEDIA_FIXTURES="${RAD_MEDIA_FIXTURES}"
                                                  RAD_GOLDEN_FIXTURES="${RAD_GOLDEN_FIXTURES}")
  target_include_directories(${suite_bin} PRIVATE ${CMAKE_SOURCE_DIR}/core ${CMAKE_SOURCE_DIR}/abi
                                                  ${CMAKE_BINARY_DIR}/rad_include ${S_EXTRA_INCS})
  set_target_properties(${suite_bin} PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/tests)
  set(_perf_append "")
  foreach(n ${S_TESTS})
    set(src ${CMAKE_CURRENT_SOURCE_DIR}/${n}.cpp)
    if(EXISTS ${src})
      if(DEFINED RAD_TEST_SHARDS_${n})
        math(EXPR _last "${RAD_TEST_SHARDS_${n}} - 1")
        foreach(k RANGE ${_last})
          rad_unit_test(${n}_shard${k} ${suite_bin} --suite ${n} --shard ${k}/${RAD_TEST_SHARDS_${n}})
        endforeach()
      else()
        rad_unit_test(${n} ${suite_bin} --suite ${n})
      endif()
      string(APPEND _perf_append
             "rad_perf_entry(${n} [==[${src}]==] [==[${CMAKE_BINARY_DIR}/tests/${suite_bin}]==] [==[${n}]==])\n")
    endif()
  endforeach()
  set(RAD_PERF_SCRIPT "${RAD_PERF_SCRIPT}${_perf_append}" PARENT_SCOPE)
endfunction()

rad_add_test_suite(rad_suite_core
  TESTS ${RAD_SUITE_CORE_TESTS}
  EXTRA_SRCS ${CMAKE_CURRENT_SOURCE_DIR}/abi_c_test.c
  EXTRA_INCS ${CMAKE_SOURCE_DIR}/plugin/spechub)
set_source_files_properties(${CMAKE_CURRENT_SOURCE_DIR}/abi_c_test.c PROPERTIES
  COMPILE_OPTIONS "-std=c11;-pedantic-errors;-Wall;-Wextra")
rad_add_test_suite(rad_suite_text   TESTS ${RAD_SUITE_TEXT_TESTS})
rad_add_test_suite(rad_suite_format TESTS ${RAD_SUITE_FORMAT_TESTS} EXTRA_INCS ${CMAKE_SOURCE_DIR}/libquant)
rad_add_test_suite(rad_suite_misc   TESTS ${RAD_SUITE_MISC_TESTS})
rad_add_test_suite(rad_suite_server TESTS ${RAD_SUITE_SERVER_TESTS})
rad_add_test_suite(rad_suite_sched
  TESTS ${RAD_SUITE_SCHED_TESTS}
  EXTRA_SRCS ${CMAKE_CURRENT_SOURCE_DIR}/sched_fakes.cpp
  EXTRA_DEFS "SCHED_FAKES_EXTERN=1")
rad_add_test_suite(rad_suite_e2e    TESTS ${RAD_SUITE_E2E_TESTS})
rad_add_test_suite(rad_suite_legacy TESTS ${RAD_SUITE_LEGACY_TESTS} EXTRA_LIBS rad_legacy_toolparse)
rad_add_test_suite(rad_suite_tools  TESTS ${RAD_SUITE_TOOLS_TESTS}  EXTRA_LIBS rad_tool_shared)
rad_add_test_suite(rad_suite_tokref TESTS ${RAD_SUITE_TOKREF_TESTS} EXTRA_LIBS rad_tokref)
rad_add_test_suite(rad_suite_gbnf   TESTS ${RAD_SUITE_GBNF_TESTS}   EXTRA_LIBS rad_test_gbnf_oracle)
target_compile_definitions(rad_suite_gbnf PRIVATE RAD_GBNF_TEST_DATA="${CMAKE_CURRENT_SOURCE_DIR}/data/chat")
rad_add_test_suite(rad_suite_r4d_host
  TESTS ${RAD_SUITE_R4D_HOST_TESTS}
  EXTRA_SRCS ${CMAKE_SOURCE_DIR}/libr4d/r4d_iqr_layout.cpp
  EXTRA_LIBS rad_test_r4d_host rad_tool_shared)
target_compile_options(rad_suite_r4d_host PRIVATE -ffp-contract=off)

set(_standalone_srcs "")
set(_standalone_incs "${CMAKE_SOURCE_DIR}/libr4d")
set(_standalone_libs "")
if(TARGET OpenMP::OpenMP_CXX)
  list(APPEND _standalone_libs OpenMP::OpenMP_CXX)
endif()
if(EXISTS "${CMAKE_SOURCE_DIR}/libv20/v20_iqr.h")
  list(APPEND _standalone_srcs ${CMAKE_SOURCE_DIR}/libv20/v20_iqr_layout.cpp)
  list(APPEND _standalone_incs ${CMAKE_SOURCE_DIR}/libv20)
endif()
rad_add_test_suite(rad_suite_standalone
  NO_CORE
  TESTS ${RAD_SUITE_STANDALONE_TESTS}
  EXTRA_SRCS ${_standalone_srcs}
  EXTRA_LIBS ${_standalone_libs}
  EXTRA_INCS ${_standalone_incs})

if(TARGET libref)
  add_dependencies(rad_suite_core libref)
  add_dependencies(rad_suite_format libref)
  add_dependencies(rad_suite_misc libref)
  add_dependencies(rad_suite_gbnf libref)
endif()
if(TARGET libavx)
  add_dependencies(rad_suite_core libavx)
endif()
if(TARGET libquant)
  add_dependencies(rad_suite_format libquant)
endif()

file(GLOB RAD_TESTS CONFIGURE_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/*_test.cpp)
if(NOT RAD_HIP_FOUND)
  list(FILTER RAD_TESTS EXCLUDE REGEX "/(dspark|attn_rel|vsa|gdp|sdsa)_device_test\\.cpp$")
endif()
# A card test takes a plugin's path and is registered below, on the card only.
list(FILTER RAD_TESTS EXCLUDE REGEX "/(sconv|cdna_lora|cdna_w4a8|cdna_moe_iqr|cdna_ink_fused|l2clip|posemb|r3d_iqr|r3dh_iqr_head|r2d_tile|r2d_moe|v20_attn_dense|v20_iqr_prefill|v20_gemm_bias_bf16|v20_group256|v20_moe|v20_fp8|v20_mxfp4|r4d_ds41_pf_small)_device_test\\.cpp$")
# CMake initializes HIP_ARCHITECTURES from CMAKE_HIP_ARCHITECTURES even on host-only targets when
# HIP is enabled; query spechub's own compile definition so non-gfx11/gfx12 builds stay host-only.
set(_spechub_with_device OFF)
if(TARGET spechub)
  get_target_property(_spechub_defs spechub COMPILE_DEFINITIONS)
  if(_spechub_defs AND "RAD_SPECHUB_WITH_DEVICE=1" IN_LIST _spechub_defs)
    set(_spechub_with_device ON)
  endif()
endif()
foreach(t ${RAD_TESTS})
  get_filename_component(n ${t} NAME_WE)
  if(n IN_LIST RAD_GROUPED_TESTS)
    continue()
  elseif(n IN_LIST RAD_TESTS_GPU_ONLY AND NOT RAD_HIP_FOUND)
    continue()
  elseif(n IN_LIST RAD_TESTS_NO_CORE)
    add_executable(${n} ${t} $<TARGET_OBJECTS:rad_test_util>)
    if(n STREQUAL "flashvsr_arch_test")
      # The parity case reads the release itself.
      target_sources(${n} PRIVATE ${CMAKE_SOURCE_DIR}/core/format/safetensors.cpp
                                 ${CMAKE_SOURCE_DIR}/core/format/torch_zip.cpp)
      target_link_libraries(${n} PRIVATE rad_json rad_simd)
    endif()
    if(n STREQUAL "mistrallarge5_vision_test")
      # The tower on host kernels, mistral_common's processor, and (opt-in) the release itself.
      target_sources(${n} PRIVATE ${CMAKE_SOURCE_DIR}/core/mm/processor.cpp
                                 ${CMAKE_SOURCE_DIR}/core/mm/imaging.cpp
                                 ${CMAKE_SOURCE_DIR}/core/util/rowpool.cpp
                                 ${CMAKE_SOURCE_DIR}/core/mm/item.cpp
                                 ${CMAKE_SOURCE_DIR}/core/mm/media.cpp
                                 ${CMAKE_SOURCE_DIR}/core/format/safetensors.cpp)
      target_compile_options(${n} PRIVATE -ffunction-sections -fdata-sections)
      target_link_options(${n} PRIVATE -Wl,--gc-sections)
      target_link_libraries(${n} PRIVATE rad_json rad_simd ${CMAKE_DL_LIBS})
      add_dependencies(${n} libref)
    endif()
    if(n STREQUAL "nemotron35_test")
      target_sources(${n} PRIVATE ${CMAKE_SOURCE_DIR}/core/mm/processor.cpp
                                 ${CMAKE_SOURCE_DIR}/core/util/rowpool.cpp
                                 ${CMAKE_SOURCE_DIR}/core/mm/item.cpp
                                 ${CMAKE_SOURCE_DIR}/core/mm/media.cpp
                                 ${CMAKE_SOURCE_DIR}/core/server/adapters/nemotron35.cpp
                                 ${CMAKE_SOURCE_DIR}/core/server/oai.cpp
                                 ${CMAKE_SOURCE_DIR}/core/server/documents.cpp)
      # Exercise the actual request parser without pulling the unrelated core runtime into the
      # recording-builder test. Unused completion/response helpers are discarded at link time.
      target_compile_options(${n} PRIVATE -ffunction-sections -fdata-sections)
      target_link_options(${n} PRIVATE -Wl,--gc-sections)
      file(GLOB NEMOTRON_TEST_TOKENIZER CONFIGURE_DEPENDS
           ${CMAKE_SOURCE_DIR}/core/text/tokenizer*.cpp ${CMAKE_SOURCE_DIR}/core/text/unicode_norm*.cpp)
      target_sources(${n} PRIVATE ${NEMOTRON_TEST_TOKENIZER})
      # The tokenizer translation units call the dispatched SIMD helpers (core/util/simd.h),
      # which the no-core link would otherwise lack. oai.cpp reads request bodies with yyjson.
      target_link_libraries(${n} PRIVATE rad_vendor_llama rad_json rad_simd)
      target_link_libraries(${n} PRIVATE ${CMAKE_DL_LIBS})
      target_include_directories(${n} PRIVATE ${CMAKE_SOURCE_DIR}/vendor)
      add_dependencies(${n} libref)
      if(TARGET libavx)
        add_dependencies(${n} libavx)
        target_compile_definitions(${n} PRIVATE RAD_NEMOTRON_TEST_AVX=1)
      endif()
    endif()
  elseif(n STREQUAL "r3d_iqr_test")
    add_executable(${n} ${t} ${CMAKE_SOURCE_DIR}/libr3d/r3d_iqr_layout.cpp
                             ${CMAKE_SOURCE_DIR}/libr3d/r3dh_iqr_layout.cpp
                             ${CMAKE_SOURCE_DIR}/libr3d/r3dh_hsimd.cpp
                             ${R3DH_HSIMD_TEST_OBJS})
    target_include_directories(${n} PRIVATE ${CMAKE_SOURCE_DIR}/libr3d)
  elseif(n STREQUAL "r3d_iqr_selection_test")
    add_library(r3d_iqr_fixture MODULE r3d_iqr_fixture.cpp)
    target_link_libraries(r3d_iqr_fixture PRIVATE radiance::abi)
    if(TARGET libr3d)
      target_compile_definitions(r3d_iqr_fixture PRIVATE R3D_IQR_SHIPPED_CATALOGUE)
      target_link_libraries(r3d_iqr_fixture PRIVATE -Wl,--no-as-needed $<TARGET_FILE:libr3d> -Wl,--as-needed)
      add_dependencies(r3d_iqr_fixture libr3d)
    else()
      target_sources(r3d_iqr_fixture PRIVATE ${CMAKE_SOURCE_DIR}/libr3d/r3d_iqr_layout.cpp
                                              ${CMAKE_SOURCE_DIR}/libr3d/r3d_shapes.cpp)
      target_include_directories(r3d_iqr_fixture PRIVATE ${CMAKE_SOURCE_DIR}/libr3d)
      target_compile_definitions(r3d_iqr_fixture PRIVATE R3D_DENSE_IQR)
    endif()
    add_executable(${n} ${t})
    target_link_libraries(${n} PRIVATE ${RAD_TEST_CORE})
    target_include_directories(${n} PRIVATE ${CMAKE_SOURCE_DIR}/libr3d)
    target_compile_definitions(${n} PRIVATE R3D_IQR_FIXTURE="$<TARGET_FILE:r3d_iqr_fixture>")
    add_dependencies(${n} r3d_iqr_fixture)
  elseif(n IN_LIST RAD_TESTS_HARNESS)
    add_executable(${n} ${t})
    add_dependencies(${n} harness_fixture)
    target_compile_definitions(${n} PRIVATE RAD_HARNESS_FIXTURE="$<TARGET_FILE:harness_fixture>")
  elseif(n IN_LIST RAD_TESTS_WITH_TOKREF)
    add_executable(${n} ${t})
    target_link_libraries(${n} PRIVATE rad_tokref ${RAD_TEST_CORE})
  elseif(n IN_LIST RAD_TESTS_WITH_TOOLS)
    add_executable(${n} ${t})
    target_link_libraries(${n} PRIVATE rad_tool_shared ${RAD_TEST_CORE} ${CMAKE_DL_LIBS})
  elseif(n IN_LIST RAD_TESTS_WITH_IFACE)
    add_executable(${n} ${t})
    target_link_libraries(${n} PRIVATE rad_tool_shared ${RAD_TEST_CORE})
  elseif(n IN_LIST RAD_TESTS_WITH_R4D_HOST)
    add_executable(${n} ${t})
    target_link_libraries(${n} PRIVATE rad_test_r4d_host ${RAD_TEST_CORE} ${CMAKE_DL_LIBS})
    target_compile_options(${n} PRIVATE -ffp-contract=off)
    # relayout_parity_test also holds tools/opshapes.cpp's fallback table to these hooks' byte
    # totals, so it needs the table's source too.
    if(n STREQUAL relayout_parity_test)
      target_link_libraries(${n} PRIVATE rad_tool_shared)
    endif()
    if(n STREQUAL relayout_iqr_test)
      target_sources(${n} PRIVATE ${CMAKE_SOURCE_DIR}/libr4d/r4d_iqr_layout.cpp)
    endif()
  elseif(n STREQUAL "r4d_attn_prefill_gqa1_shape_test")
    # The h256 gqa1 prefill row's declare, checked against the bench's own shape: the
    # declare is pure host C++, so only r4d_shapes.cpp is compiled in.
    add_executable(${n} ${t} ${CMAKE_SOURCE_DIR}/libr4d/r4d_shapes.cpp)
    target_link_libraries(${n} PRIVATE ${RAD_TEST_CORE})
    target_include_directories(${n} PRIVATE ${CMAKE_SOURCE_DIR}/libr4d ${CMAKE_SOURCE_DIR}/kernelcommon)
  elseif(n IN_LIST RAD_TESTS_WITH_PACK)
    add_executable(${n} ${t} ${CMAKE_SOURCE_DIR}/arch/minimaxh3/rad_ref2va_pack.cpp)
    target_link_libraries(${n} PRIVATE rad_json)
    target_include_directories(${n} PRIVATE ${CMAKE_SOURCE_DIR}/arch/minimaxh3
                                            ${CMAKE_SOURCE_DIR}/vendor)
    target_compile_definitions(${n} PRIVATE
      RAD_REF2VA_GOLDEN="${CMAKE_CURRENT_SOURCE_DIR}/data/ref2va")
  elseif(n IN_LIST RAD_TESTS_WITH_VAE_GEOM)
    add_executable(${n} ${t} ${CMAKE_SOURCE_DIR}/arch/minimaxh3/rad_vae_geom.cpp)
    target_link_libraries(${n} PRIVATE rad_json)
    target_include_directories(${n} PRIVATE ${CMAKE_SOURCE_DIR}/arch/minimaxh3
                                            ${CMAKE_SOURCE_DIR}/vendor)
    target_compile_definitions(${n} PRIVATE
      RAD_VAE_GOLDEN="${CMAKE_CURRENT_SOURCE_DIR}/data/vae_geom")
  elseif(n IN_LIST RAD_TESTS_WHOLE_CORE)
    add_executable(${n} ${t})
    target_link_libraries(${n} PRIVATE stdc++ "$<LINK_LIBRARY:WHOLE_ARCHIVE,rad_core>")
    set_target_properties(${n} PROPERTIES ENABLE_EXPORTS ON)
  elseif(n IN_LIST RAD_TESTS_WITH_GBNF_ORACLE)
    add_executable(${n} ${t})
    target_link_libraries(${n} PRIVATE rad_test_gbnf_oracle ${RAD_TEST_CORE})
    # Chat templates whose tool-call grammars are checked against the oracle (checked in; the
    # tokenizers are too large).
    target_compile_definitions(${n} PRIVATE
      RAD_GBNF_TEST_DATA="${CMAKE_CURRENT_SOURCE_DIR}/data/chat")
  else()
    add_executable(${n} ${t})
    target_link_libraries(${n} PRIVATE ${RAD_TEST_CORE})
  endif()
  if(n IN_LIST RAD_TESTS_WITH_LEGACY)
    target_link_libraries(${n} PRIVATE rad_legacy_toolparse)
  endif()
  target_compile_definitions(${n} PRIVATE RAD_CHAT_FIXTURES="${RAD_CHAT_FIXTURES}"
                                          RAD_MEDIA_FIXTURES="${RAD_MEDIA_FIXTURES}"
                                          RAD_GOLDEN_FIXTURES="${RAD_GOLDEN_FIXTURES}")
  # Normally inherited from rad_core; tests that do not link it still need the ABI headers.
  target_include_directories(${n} PRIVATE ${CMAKE_SOURCE_DIR}/core ${CMAKE_SOURCE_DIR}/abi
                                          ${CMAKE_BINARY_DIR}/rad_include)
  set_target_properties(${n} PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/tests)
  # mem_test loads a kernel plugin that calls back into the device API, so it exports it like the
  # engine binary.
  if(n STREQUAL "mem_test")
    set_target_properties(${n} PROPERTIES ENABLE_EXPORTS ON)
  endif()
  if(n STREQUAL "mtp_block_test" OR n STREQUAL "mtp_rrs_test" OR n STREQUAL "spechub_device_test")
    target_include_directories(${n} PRIVATE ${CMAKE_SOURCE_DIR}/plugin/spechub)
  endif()
  if(n IN_LIST RAD_TESTS_GPU_ONLY)
    # GPU-only binaries are registered below under their `*_card` (or `spechub_device_test`) `gpu`
    # entries and never as host-skipping `fast;unit` entries.
    if(n STREQUAL "spechub_device_test" AND RAD_HIP_FOUND AND _spechub_with_device)
      add_test(NAME ${n} COMMAND ${n})
      set_tests_properties(${n} PROPERTIES
        LABELS gpu
        SKIP_RETURN_CODE 77
        TIMEOUT ${RAD_TEST_TIMEOUT}
        ENVIRONMENT "${RAD_TEST_CARD_ENV}")
    endif()
  elseif(n STREQUAL "dspark_device_test")
    if(RAD_HIP_FOUND AND TARGET libr4d AND TARGET libgeneric)
      add_dependencies(${n} libr4d libgeneric)
      add_test(NAME ${n} COMMAND ${n} ${RAD_PLUGIN_OUT}/kernels/libr4d.so)
      set_tests_properties(${n} PROPERTIES
        LABELS gpu
        SKIP_RETURN_CODE 77
        TIMEOUT ${RAD_TEST_TIMEOUT}
        ENVIRONMENT "${RAD_TEST_CARD_ENV}")
    endif()
  elseif(n STREQUAL "vsa_device_test")
    # vsa_select and attn_vsa's libr4d rows against libref on the card; `--perf` times them.
    if(RAD_HIP_FOUND AND TARGET libr4d AND TARGET libref)
      add_dependencies(${n} libr4d libref)
      add_test(NAME ${n} COMMAND ${n} ${RAD_PLUGIN_OUT}/kernels/libr4d.so
                                 ${RAD_PLUGIN_OUT}/kernels/libref.so)
      set_tests_properties(${n} PROPERTIES
        LABELS gpu
        SKIP_RETURN_CODE 77
        TIMEOUT ${RAD_TEST_TIMEOUT}
        ENVIRONMENT "${RAD_TEST_CARD_ENV}")
    endif()
  elseif(n STREQUAL "gdp_device_test")
    # NemoChonk's gdp_update / gdp_chunk libr4d rows, and the libgeneric rows the rest of its mixer
    # reaches, against libref on the card (tests/gdp_device_test.cpp; `--perf` times them).
    if(RAD_HIP_FOUND AND TARGET libr4d AND TARGET libref AND TARGET libgeneric)
      add_dependencies(${n} libr4d libref libgeneric)
      add_test(NAME ${n} COMMAND ${n} ${RAD_PLUGIN_OUT}/kernels/libr4d.so
                                 ${RAD_PLUGIN_OUT}/kernels/libref.so)
      set_tests_properties(${n} PROPERTIES
        LABELS gpu
        SKIP_RETURN_CODE 77
        TIMEOUT ${RAD_TEST_TIMEOUT}
        ENVIRONMENT "${RAD_TEST_CARD_ENV}")
    endif()
    # The same test over libr3d's rows of these ops, on gfx110x.
    if(RAD_HIP_FOUND AND TARGET libr3d AND TARGET libref AND TARGET libgeneric)
      add_dependencies(${n} libr3d libref libgeneric)
      add_test(NAME ${n}_r3d COMMAND ${n} ${RAD_PLUGIN_OUT}/kernels/libr3d.so
                                     ${RAD_PLUGIN_OUT}/kernels/libref.so)
      set_tests_properties(${n}_r3d PROPERTIES
        LABELS gpu
        SKIP_RETURN_CODE 77
        TIMEOUT ${RAD_TEST_TIMEOUT}
        ENVIRONMENT "${RAD_TEST_CARD_ENV}")
    endif()
  elseif(n STREQUAL "sdsa_device_test")
    # NemoChonk's sparse attention rows (mqa_attn_sparse, kv_store_fp8ds, dsa_quant and the indexer
    # at 4 heads, top 2048) against libref on the card (tests/sdsa_device_test.cpp); `--perf`
    # times them.
    if(RAD_HIP_FOUND AND TARGET libr4d AND TARGET libref)
      add_dependencies(${n} libr4d libref)
      add_test(NAME ${n} COMMAND ${n} ${RAD_PLUGIN_OUT}/kernels/libr4d.so
                                 ${RAD_PLUGIN_OUT}/kernels/libref.so)
      set_tests_properties(${n} PROPERTIES
        LABELS gpu
        SKIP_RETURN_CODE 77
        TIMEOUT ${RAD_TEST_TIMEOUT}
        ENVIRONMENT "${RAD_TEST_CARD_ENV}")
    endif()
    # The same test over libr3d's rows of these ops, on gfx110x.
    if(RAD_HIP_FOUND AND TARGET libr3d AND TARGET libref)
      add_dependencies(${n} libr3d libref)
      add_test(NAME ${n}_r3d COMMAND ${n} ${RAD_PLUGIN_OUT}/kernels/libr3d.so
                                     ${RAD_PLUGIN_OUT}/kernels/libref.so)
      set_tests_properties(${n}_r3d PROPERTIES
        LABELS gpu
        SKIP_RETURN_CODE 77
        TIMEOUT ${RAD_TEST_TIMEOUT}
        ENVIRONMENT "${RAD_TEST_CARD_ENV}")
    endif()
  elseif(n STREQUAL "attn_rel_device_test")
    # attn_paged_rel's libr4d rows against libref on the card (tests/attn_rel_device_test.cpp).
    if(RAD_HIP_FOUND AND TARGET libr4d AND TARGET libref)
      add_dependencies(${n} libr4d libref)
      add_test(NAME ${n} COMMAND ${n} ${RAD_PLUGIN_OUT}/kernels/libr4d.so
                                 ${RAD_PLUGIN_OUT}/kernels/libref.so)
      set_tests_properties(${n} PROPERTIES
        LABELS gpu
        SKIP_RETURN_CODE 77
        TIMEOUT ${RAD_TEST_TIMEOUT}
        ENVIRONMENT "${RAD_TEST_CARD_ENV}")
    endif()
    # ...and libhalo's, the same cases and split counts.
    if(RAD_HIP_FOUND AND TARGET libhalo AND TARGET libref)
      add_dependencies(${n} libhalo libref)
      add_test(NAME ${n}_halo COMMAND ${n} ${RAD_PLUGIN_OUT}/kernels/libhalo.so
                                     ${RAD_PLUGIN_OUT}/kernels/libref.so halo)
      set_tests_properties(${n}_halo PROPERTIES
        LABELS gpu
        SKIP_RETURN_CODE 77
        TIMEOUT ${RAD_TEST_TIMEOUT}
        ENVIRONMENT "${RAD_TEST_CARD_ENV}")
    endif()
  else()
    if(DEFINED RAD_TEST_SHARDS_${n})
      math(EXPR last "${RAD_TEST_SHARDS_${n}} - 1")
      foreach(k RANGE ${last})
        rad_unit_test(${n}_shard${k} ${n} --shard ${k}/${RAD_TEST_SHARDS_${n}})
      endforeach()
    else()
      rad_unit_test(${n} ${n})
    endif()
    string(APPEND RAD_PERF_SCRIPT
           "rad_perf_entry(${n} [==[${t}]==] [==[${CMAKE_BINARY_DIR}/tests/${n}]==])\n")
  endif()
endforeach()

# documents_test (in rad_suite_server) runs the real rad-pdf on the PDFs it writes when available.
if(TARGET rad_suite_server AND RAD_PDFIUM_FOUND)
  target_compile_definitions(rad_suite_server PRIVATE RAD_PDF_EXE="${CMAKE_BINARY_DIR}/bin/rad-pdf")
  add_dependencies(rad_suite_server rad-pdf)
endif()

# rad_core already includes libquant/lq_ggml_{planes,dequant,tables}.cpp, so ref_test only needs
# the libquant include path (rad_suite_format already carries it). Only nemotronh_test (NO_CORE)
# needs rad_test_lq_ggml.
if(TARGET ref_test)
  target_include_directories(ref_test PRIVATE ${CMAKE_SOURCE_DIR}/libquant)
endif()

if(TARGET nemotronh_test)
  add_library(rad_test_lq_ggml STATIC
    ${CMAKE_SOURCE_DIR}/libquant/lq_ggml_planes.cpp
    ${CMAKE_SOURCE_DIR}/libquant/lq_ggml_dequant.cpp
    ${CMAKE_SOURCE_DIR}/libquant/lq_ggml_tables.cpp)
  target_include_directories(rad_test_lq_ggml PUBLIC
    ${CMAKE_SOURCE_DIR}/libquant ${CMAKE_SOURCE_DIR}/abi ${CMAKE_SOURCE_DIR}/core)
  target_link_libraries(nemotronh_test PRIVATE rad_test_lq_ggml)
  target_compile_definitions(nemotronh_test PRIVATE RAD_ARCH_HAVE_GGML=1)
endif()

# mtp_rrs_test runs 14 chi-square Monte Carlo shards (~5 CPU minutes total): keep it in host/full
# CI (unit;slow) rather than the fast inner loop.
if(DEFINED RAD_TEST_SHARDS_mtp_rrs_test)
  math(EXPR _rrs_last "${RAD_TEST_SHARDS_mtp_rrs_test} - 1")
  foreach(k RANGE ${_rrs_last})
    if(TEST mtp_rrs_test_shard${k})
      set_tests_properties(mtp_rrs_test_shard${k} PROPERTIES LABELS "unit;slow")
    endif()
  endforeach()
endif()

# gguf_pair_test holds a produced .rad to the GGUF it was converted from, byte for byte. The run is
# optional (RAD_GGUF_PAIR names the pair) and long -- a 100+ GiB pair takes hours -- so it
# is `slow`: the fast tier never waits on it, `ctest -L slow` runs it alone, and its entry allows
# the whole run (a day) with the CPU budget off.
if(TEST gguf_pair_test)
  set_tests_properties(gguf_pair_test PROPERTIES
    LABELS "unit;slow"
    TIMEOUT 86400
    ENVIRONMENT "${RAD_TEST_ENV};RAD_TEST_CPU_BUDGET=0")
endif()

# ================================================================== perf_ cases
#
# A case named perf_... asserts a wall-clock cost, which tests running beside it would distort. The
# unit entries leave those cases out, and <bin>_perf runs them alone (RUN_SERIAL, label perf).
# Which binaries have one is read from their sources whenever ctest loads the tests
# (perf_entries.cmake), so a new perf_ case is registered without reconfiguring.
file(WRITE ${CMAKE_CURRENT_BINARY_DIR}/rad_perf_tests.cmake "${RAD_PERF_SCRIPT}")
set_property(DIRECTORY APPEND PROPERTY TEST_INCLUDE_FILES
             ${CMAKE_CURRENT_BINARY_DIR}/rad_perf_tests.cmake)

if(TARGET libr3d)
  add_executable(r3d_iqr_device_test r3d_iqr_device_test.cpp)
  target_link_libraries(r3d_iqr_device_test PRIVATE ${RAD_TEST_CORE} ${CMAKE_DL_LIBS})
  target_compile_options(r3d_iqr_device_test PRIVATE -ffp-contract=off)
  set_target_properties(r3d_iqr_device_test PROPERTIES ENABLE_EXPORTS ON RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/tests)
  add_dependencies(r3d_iqr_device_test libr3d)
  add_test(NAME r3d_iqr_catalogue_test COMMAND r3d_iqr_device_test $<TARGET_FILE:libr3d> --catalogue-only)
  set_tests_properties(r3d_iqr_catalogue_test PROPERTIES LABELS unit ENVIRONMENT "${RAD_TEST_ENV}")
  add_test(NAME r3d_iqr_device_test_card COMMAND r3d_iqr_device_test $<TARGET_FILE:libr3d>)
  set_tests_properties(r3d_iqr_device_test_card PROPERTIES LABELS gpu RESOURCE_LOCK card
    SKIP_RETURN_CODE 77 TIMEOUT ${RAD_TEST_TIMEOUT} ENVIRONMENT "${RAD_TEST_CARD_ENV}")
  add_executable(r3dh_iqr_head_device_test r3dh_iqr_head_device_test.cpp)
  target_link_libraries(r3dh_iqr_head_device_test PRIVATE ${RAD_TEST_CORE} ${CMAKE_DL_LIBS})
  target_compile_options(r3dh_iqr_head_device_test PRIVATE -ffp-contract=off)
  set_target_properties(r3dh_iqr_head_device_test PROPERTIES ENABLE_EXPORTS ON RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/tests)
  add_dependencies(r3dh_iqr_head_device_test libr3d libgeneric)
  add_test(NAME r3dh_iqr_head_catalogue_test COMMAND r3dh_iqr_head_device_test $<TARGET_FILE:libr3d> $<TARGET_FILE:libgeneric> --catalogue-only)
  set_tests_properties(r3dh_iqr_head_catalogue_test PROPERTIES LABELS unit ENVIRONMENT "${RAD_TEST_ENV}")
  add_test(NAME r3dh_iqr_head_device_test_card COMMAND r3dh_iqr_head_device_test $<TARGET_FILE:libr3d> $<TARGET_FILE:libgeneric>)
  set_tests_properties(r3dh_iqr_head_device_test_card PROPERTIES LABELS gpu RESOURCE_LOCK card
    SKIP_RETURN_CODE 77 TIMEOUT ${RAD_TEST_TIMEOUT} ENVIRONMENT "${RAD_TEST_CARD_ENV}")
endif()

# libr2d's bf16 tile (gemm_nt, gemm_nt_bias) at both points of its impl axis, against libref's
# arithmetic computed in the test: the f32 chain bit for bit, the dot2 fold within a bf16 step, and
# the dot2 tile's fallback for operands f16 cannot hold.
if(TARGET libr2d)
  add_executable(r2d_tile_device_test r2d_tile_device_test.cpp)
  set_target_properties(r2d_tile_device_test PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/tests)
  target_link_libraries(r2d_tile_device_test PRIVATE radiance::abi ${RAD_HIP_RUNTIME} ${CMAKE_DL_LIBS})
  target_compile_options(r2d_tile_device_test PRIVATE -ffp-contract=off)
  add_dependencies(r2d_tile_device_test libr2d)
  add_test(NAME r2d_tile_device_test_card COMMAND r2d_tile_device_test ${RAD_PLUGIN_OUT}/kernels/libr2d.so)
  set_tests_properties(r2d_tile_device_test_card PROPERTIES LABELS gpu RESOURCE_LOCK card
    SKIP_RETURN_CODE 77 TIMEOUT ${RAD_TEST_TIMEOUT} ENVIRONMENT "${RAD_TEST_CARD_ENV}")

  add_executable(r2d_moe_device_test r2d_moe_device_test.cpp)
  set_target_properties(r2d_moe_device_test PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/tests)
  target_link_libraries(r2d_moe_device_test PRIVATE radiance::abi ${RAD_HIP_RUNTIME} ${CMAKE_DL_LIBS})
  if(TARGET rad_test_lq_ggml)
    target_link_libraries(r2d_moe_device_test PRIVATE rad_test_lq_ggml)
    target_compile_definitions(r2d_moe_device_test PRIVATE R2D_TEST_HAVE_GGML=1)
  endif()
  target_compile_options(r2d_moe_device_test PRIVATE -ffp-contract=off)
  add_dependencies(r2d_moe_device_test libr2d libref)
  add_test(NAME r2d_moe_device_test_card COMMAND r2d_moe_device_test ${RAD_PLUGIN_OUT}/kernels/libr2d.so ${RAD_PLUGIN_OUT}/kernels/libref.so)
  set_tests_properties(r2d_moe_device_test_card PROPERTIES LABELS gpu RESOURCE_LOCK card
    SKIP_RETURN_CODE 77 TIMEOUT ${RAD_TEST_TIMEOUT} ENVIRONMENT "${RAD_TEST_CARD_ENV}")
endif()

# swiglu_clamped / swiglu_step past 65535 rows (a 16K-token DeepSeek-V4.1 step's routed product is
# 98304): the grid-stride rows against a double reference and their own bits as a separate op.
if(TARGET r4d_swiglu_rows_device_test)
  set_target_properties(r4d_swiglu_rows_device_test PROPERTIES ENABLE_EXPORTS ON)
  if(TARGET libgeneric)
    add_dependencies(r4d_swiglu_rows_device_test libgeneric)
    add_test(NAME r4d_swiglu_rows_device_test_card COMMAND r4d_swiglu_rows_device_test)
    set_tests_properties(r4d_swiglu_rows_device_test_card PROPERTIES LABELS "gpu"
      SKIP_RETURN_CODE 77 ENVIRONMENT "${RAD_TEST_CARD_ENV};RAD_TEST_CPU_BUDGET=0" TIMEOUT 300)
  endif()
endif()

# Card-only plugin device tests: compile a small HIP driver against radiance::abi + HIP runtime +
# libdl and register a card test for libgeneric/libr4d and/or libhalo when built.
function(rad_plugin_device_test name)
  cmake_parse_arguments(P "NEEDS_LIBREF;USE_GENERIC" "" "R4D_ARGS;GEN_ARGS;HALO_ARGS" ${ARGN})
  if(NOT RAD_HIP_FOUND OR NOT (TARGET libgeneric OR TARGET libr4d OR TARGET libhalo))
    return()
  endif()
  if(P_NEEDS_LIBREF AND NOT TARGET libref)
    return()
  endif()
  add_executable(${name} ${CMAKE_CURRENT_SOURCE_DIR}/${name}.cpp)
  set_target_properties(${name} PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/tests)
  target_link_libraries(${name} PRIVATE radiance::abi ${RAD_HIP_RUNTIME} ${CMAKE_DL_LIBS})
  if(P_NEEDS_LIBREF)
    add_dependencies(${name} libref)
  endif()
  if(P_USE_GENERIC AND TARGET libgeneric)
    add_dependencies(${name} libgeneric)
    add_test(NAME ${name}_card COMMAND ${name} ${RAD_PLUGIN_OUT}/kernels/libgeneric.so ${P_GEN_ARGS})
    set_tests_properties(${name}_card PROPERTIES
      LABELS gpu
      SKIP_RETURN_CODE 77
      TIMEOUT ${RAD_TEST_TIMEOUT}
      ENVIRONMENT "${RAD_TEST_CARD_ENV}")
  elseif(NOT P_USE_GENERIC AND TARGET libr4d)
    add_dependencies(${name} libr4d)
    add_test(NAME ${name}_card COMMAND ${name} ${RAD_PLUGIN_OUT}/kernels/libr4d.so ${P_R4D_ARGS})
    set_tests_properties(${name}_card PROPERTIES
      LABELS gpu
      SKIP_RETURN_CODE 77
      TIMEOUT ${RAD_TEST_TIMEOUT}
      ENVIRONMENT "${RAD_TEST_CARD_ENV}")
  endif()
  if(TARGET libhalo)
    add_dependencies(${name} libhalo)
    add_test(NAME ${name}_halo_card COMMAND ${name} ${RAD_PLUGIN_OUT}/kernels/libhalo.so ${P_HALO_ARGS})
    set_tests_properties(${name}_halo_card PROPERTIES
      LABELS gpu
      SKIP_RETURN_CODE 77
      TIMEOUT ${RAD_TEST_TIMEOUT}
      ENVIRONMENT "${RAD_TEST_CARD_ENV}")
  endif()
endfunction()

# sconv_res (and sconv_res_add), l2_clip, and posemb_resample / grid_embed_hw on the card.
rad_plugin_device_test(sconv_device_test  USE_GENERIC GEN_ARGS gen HALO_ARGS halo)
rad_plugin_device_test(l2clip_device_test USE_GENERIC GEN_ARGS gen_rad_l2_clip HALO_ARGS halo_rad_l2_clip)
rad_plugin_device_test(posemb_device_test NEEDS_LIBREF
  R4D_ARGS  ${RAD_PLUGIN_OUT}/kernels/libref.so
  HALO_ARGS ${RAD_PLUGIN_OUT}/kernels/libref.so --hw-only)

# v20_attn_dense_device_test: live gfx906 (MI50/MI60) parity & guard check against libref.
if(RAD_HIP_FOUND AND TARGET libv20 AND TARGET libref)
  add_executable(v20_attn_dense_device_test ${CMAKE_CURRENT_SOURCE_DIR}/v20_attn_dense_device_test.cpp)
  set_target_properties(v20_attn_dense_device_test PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/tests)
  target_link_libraries(v20_attn_dense_device_test PRIVATE radiance::abi ${RAD_HIP_RUNTIME} ${CMAKE_DL_LIBS})
  add_dependencies(v20_attn_dense_device_test libv20 libref)
  add_test(NAME v20_attn_dense_device_test_card
           COMMAND v20_attn_dense_device_test ${RAD_PLUGIN_OUT}/kernels/libv20.so ${RAD_PLUGIN_OUT}/kernels/libref.so)
  set_tests_properties(v20_attn_dense_device_test_card PROPERTIES
    LABELS gpu
    RUN_SERIAL TRUE
    SKIP_RETURN_CODE 77
    TIMEOUT ${RAD_TEST_TIMEOUT}
    ENVIRONMENT "${RAD_TEST_CARD_ENV}")
endif()

# DS41 prefill small-kernel timings/exactness: loads both libr4d and libgeneric.
if(RAD_HIP_FOUND AND TARGET libr4d AND TARGET libgeneric)
  add_executable(r4d_ds41_pf_small_device_test
    ${CMAKE_CURRENT_SOURCE_DIR}/r4d_ds41_pf_small_device_test.cpp)
  set_target_properties(r4d_ds41_pf_small_device_test PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/tests)
  target_link_libraries(r4d_ds41_pf_small_device_test
    PRIVATE radiance::abi ${RAD_HIP_RUNTIME} ${CMAKE_DL_LIBS})
  add_dependencies(r4d_ds41_pf_small_device_test libr4d libgeneric)
  add_test(NAME r4d_ds41_pf_small_device_test_card
    COMMAND r4d_ds41_pf_small_device_test
      ${RAD_PLUGIN_OUT}/kernels/libr4d.so ${RAD_PLUGIN_OUT}/kernels/libgeneric.so)
  set_tests_properties(r4d_ds41_pf_small_device_test_card PROPERTIES
    LABELS gpu
    SKIP_RETURN_CODE 77
    TIMEOUT ${RAD_TEST_TIMEOUT}
    ENVIRONMENT "${RAD_TEST_CARD_ENV}")
endif()

# ================================================================== the device tests on a card
#
# The unit entries run on the host backend. These run the tests whose code differs on a card (the
# AQL backend, the driver's elastic commit, the mover's copies, libquant's trellis GPTQ) on the
# card, one at a time: a test that commits device memory fails beside another holding it, or beside
# a server.
if(TARGET quant_ggml_gpu_test)
  target_compile_definitions(quant_ggml_gpu_test PRIVATE
    RAD_TEST_DATA_DIR="${CMAKE_CURRENT_SOURCE_DIR}/data")
endif()
if(RAD_HIP_FOUND)
  foreach(n device_test mem_test runtime_test quant_tcq_gpu_test glm_device_test quant_ggml_gpu_test)
    if(TARGET ${n})
      add_test(NAME ${n}_card COMMAND ${n} -perf_)
      set_tests_properties(${n}_card PROPERTIES
        LABELS gpu
        SKIP_RETURN_CODE 77
        TIMEOUT ${RAD_TEST_TIMEOUT}
        ENVIRONMENT "${RAD_TEST_CARD_ENV}")
    endif()
  endforeach()
  # The card's TCQ is checked byte for byte against the host's, and the host's trellis search (up to
  # 2^16 states a step, 23 cases) is most of the time: 324 s on a Threadripper 3960X. It scales
  # with the host CPU rather than the card, so it gets its own limit.
  if(TEST quant_tcq_gpu_test_card AND NOT (RAD_ASAN OR RAD_TSAN OR CMAKE_BUILD_TYPE STREQUAL "Debug"))
    set_tests_properties(quant_tcq_gpu_test_card PROPERTIES TIMEOUT 900)
  endif()
  add_test(NAME place_test_card COMMAND rad_suite_core --suite place_test -perf_)
  set_tests_properties(place_test_card PROPERTIES
    LABELS gpu
    SKIP_RETURN_CODE 77
    TIMEOUT ${RAD_TEST_TIMEOUT}
    ENVIRONMENT "${RAD_TEST_CARD_ENV}")
endif()

# glm_device_test holds the GLM plugin's fused device rows to libr4d's chains byte for byte on a
# card (skips without one, or without the device rows); it needs both libraries' paths.
if(TARGET glm AND TARGET glm_device_test)
  target_link_libraries(glm_device_test PRIVATE ${CMAKE_DL_LIBS})
  target_compile_definitions(glm_device_test PRIVATE
    RAD_GLM_LIB="${RAD_PLUGIN_OUT}/kernels/glm.so"
    RAD_R4D_LIB="${RAD_PLUGIN_OUT}/kernels/libr4d.so"
    RAD_REF_LIB="${RAD_PLUGIN_OUT}/kernels/libref.so")
  add_dependencies(glm_device_test glm)
  if(TARGET libref)
    add_dependencies(glm_device_test libref)
  endif()
  if(TARGET libr4d)
    add_dependencies(glm_device_test libr4d)
  endif()
endif()

# plugin_test (in rad_suite_core) and shipped_plugins_test run libr4d cases when RDNA4 is built.
if(TARGET libr4d)
  target_compile_definitions(rad_suite_core PRIVATE RAD_TEST_HAS_LIBR4D=1)
  target_compile_definitions(shipped_plugins_test PRIVATE RAD_TEST_HAS_LIBR4D=1)
  add_dependencies(rad_suite_core libr4d)
endif()
if(TARGET libgfx1030)
  target_compile_definitions(rad_suite_core PRIVATE RAD_TEST_HAS_LIBGFX1030=1)
  add_dependencies(rad_suite_core libgfx1030)
endif()

if(TARGET rad_suite_core)
  add_dependencies(rad_suite_core radtest_opts radtest_opts_noopen radtest_opts_arch
                   radtest_base radtest_over radtest_conflict radtest_badabi radtest_badlayout
                   radtest_arch radtest_arch2 radtest_ord_a radtest_ord_b radtest_extra
                   radtest_badtune_default radtest_badtune_twice radtest_decline
                   radtest_archq_plain radtest_archq_fp8 radtest_archq_w4 radtest_archq_w8
                   radtest_rows radtest_badopt_1 radtest_badopt_2 radtest_badopt_3 radtest_badopt_4)
endif()
if(TARGET rad_suite_format)
  add_dependencies(rad_suite_format radtest_quant)
endif()

# spechub_wiring_test (in rad_suite_core) dlopens spechub.so; spechub_device_test runs on a card.
if(TARGET spechub)
  target_compile_definitions(rad_suite_core PRIVATE
    RAD_SPECHUB_LIB="${RAD_PLUGIN_OUT}/kernels/spechub.so")
  if(_spechub_with_device)
    target_compile_definitions(rad_suite_core PRIVATE RAD_SPECHUB_WITH_DEVICE=1)
  endif()
  add_dependencies(rad_suite_core spechub)
  if(TARGET spechub_device_test)
    target_link_libraries(spechub_device_test PRIVATE ${CMAKE_DL_LIBS})
    target_compile_definitions(spechub_device_test PRIVATE
      RAD_SPECHUB_LIB="${RAD_PLUGIN_OUT}/kernels/spechub.so")
    add_dependencies(spechub_device_test spechub)
    # spechub_device_test checks the code object of every architecture the plugin was built for.
    if(_spechub_with_device)
      get_target_property(_spechub_archs spechub HIP_ARCHITECTURES)
      if(_spechub_archs)
        string(JOIN "," _spechub_archs ${_spechub_archs})
        target_compile_definitions(spechub_device_test PRIVATE RAD_SPECHUB_ARCHS="${_spechub_archs}")
      endif()
    endif()
  endif()
  # sample_test (in rad_suite_gbnf) needs spechub's host verify row for its coupling case.
  add_dependencies(rad_suite_gbnf spechub)
endif()

# ================================================================== whole models on the CPU
set(RAD_E2E_DEPS radiance rad-convert rad-sidecar libref libquant nemotron35_embed qwen35_bf16 lfm2_bf16 lfm3_bf16 gemma4 gemma4_bf16
                 llama_fp8 qwenimage21 qwen3_embed qwen3asr_bf16 spark25_bf16 clef laya readout_bf16 modernbert inkling2)
if(TARGET libavx)
  list(APPEND RAD_E2E_DEPS libavx)
endif()
if(TARGET rad_suite_e2e)
  target_compile_definitions(rad_suite_e2e PRIVATE
    RAD_E2E_SERVER="$<TARGET_FILE:radiance>" RAD_E2E_CONVERT="$<TARGET_FILE:rad-convert>"
    RAD_E2E_SIDECAR="$<TARGET_FILE:rad-sidecar>"
    RAD_E2E_HOME="${RAD_PLUGIN_OUT}" RAD_E2E_RECIPES="${CMAKE_SOURCE_DIR}/data/recipes"
    RAD_CLEF_GOLDEN="${CMAKE_CURRENT_SOURCE_DIR}/data/golden/clef_tiny.json"
    RAD_LAYA_GOLDEN="${CMAKE_CURRENT_SOURCE_DIR}/data/golden/laya_tiny.json"
    RAD_READOUT_GOLDEN="${CMAKE_CURRENT_SOURCE_DIR}/data/golden/readout_tiny.json"
    RAD_MODERNBERT_GOLDENS="${CMAKE_CURRENT_SOURCE_DIR}/data/golden")
  foreach(_dep ${RAD_E2E_DEPS})
    if(TARGET ${_dep})
      add_dependencies(rad_suite_e2e ${_dep})
    endif()
  endforeach()
endif()
if(TARGET generator_lora_engine_test)
  target_compile_definitions(generator_lora_engine_test PRIVATE
    RAD_E2E_CONVERT="$<TARGET_FILE:rad-convert>" RAD_E2E_HOME="${RAD_PLUGIN_OUT}")
  add_dependencies(generator_lora_engine_test rad-convert libref libquant qwenimage21)
  set_tests_properties(generator_lora_engine_test PROPERTIES LABELS "e2e" TIMEOUT 90)
endif()
foreach(_e2e engine_e2e_test convert_test spark25_convert_test
             clef_decision_test laya_decision_test readout_decision_test modernbert_e2e_test)
  if(TEST ${_e2e})
    set_tests_properties(${_e2e} PROPERTIES LABELS "e2e" TIMEOUT 300)
  endif()
endforeach()

# arch_test and nemotronh_test read libref's vocabulary from $RADIANCE_HOME/kernels to check that
# each architecture declares on it, and glm5next_test checks both libref and libavx schemas.
foreach(t arch_test breeze_arch_test voxcpm2_arch_test flashvsr_arch_test glm5next_test deepseek41_test ernie55_test ernie55_ffn_test ernie55_attn_test ernie55_dspark_test nemochonk_test nemotronh_test mistrallarge5_moe_test mistrallarge5_sdsa_test mistrallarge5_test mistrallarge5_vision_test)
  if(TARGET libref AND TARGET ${t})
    add_dependencies(${t} libref)
  endif()
endforeach()
if(TARGET libavx AND TARGET glm5next_test)
  add_dependencies(glm5next_test libavx)
endif()
if(TARGET libavx AND TARGET nemochonk_test)
  add_dependencies(nemochonk_test libavx)
endif()
if(TARGET glm AND TARGET glm5next_test)
  add_dependencies(glm5next_test glm)
endif()

# kbench_mutant_test runs rad-kbench against the deliberately defective kernel libraries
# (core/plugin/testplugin/kbmutant.cc) on the host backend, so it needs the tool, libref and the
# mutants built.
if(TARGET kbench_mutant_test AND TARGET rad-kbench AND TARGET libref)
  target_compile_definitions(kbench_mutant_test PRIVATE
    RAD_KBENCH_BIN="$<TARGET_FILE:rad-kbench>" RAD_PLUGIN_DIR="${RAD_PLUGIN_OUT}")
  # It also loads a mutant in process, whose device rows call back into the device API.
  set_target_properties(kbench_mutant_test PROPERTIES ENABLE_EXPORTS ON)
  add_dependencies(kbench_mutant_test rad-kbench libref radtest_kbarch)
  foreach(m ${RAD_KBM_MUTANTS})
    add_dependencies(kbench_mutant_test kbm_${m})
  endforeach()
  # One case replays libavx's sampler stages against libref; it is reported missing without it.
  if(TARGET libavx)
    add_dependencies(kbench_mutant_test libavx)
  endif()
endif()

# declare_matrix_test loads real GPU kernel .so(s) (libr4d/libr3d/libhalo) + libgeneric + libref +
# libquant + real architecture plugins into rad::Registry and verifies zero device-band misses
# across authentic recipe encodings (IQR-V4, IQ8R, FP8, MXFP4, BF16) without needing a GPU.
if(TARGET declare_matrix_test)
  target_compile_definitions(declare_matrix_test PRIVATE
    RAD_MATRIX_HOME="${RAD_PLUGIN_OUT}" RAD_MATRIX_RECIPES="${CMAKE_SOURCE_DIR}/data/recipes")
  set_target_properties(declare_matrix_test PROPERTIES ENABLE_EXPORTS ON)
  foreach(_dm_dep libref libquant libgeneric libr4d libr3d libhalo qwen4exp_fp8 qwen35_fp8
                  qwen35_bf16 gemma4 gemma4_bf16 ernie55 mistrallarge5)
    if(TARGET ${_dm_dep})
      add_dependencies(declare_matrix_test ${_dm_dep})
    endif()
  endforeach()
  set_tests_properties(declare_matrix_test PROPERTIES
    LABELS "unit;fast"
    SKIP_RETURN_CODE 77
    TIMEOUT 120)
endif()

# ================================================================== the device selftest
#
# r4d_selftest is the only check of libr4d's fusion claims: rows declaring a fused kernel
# byte-identical to the ops it replaces, verified by memcmp against the unfused kernels on the same
# inputs. It needs a card and forks a child per row (about fifteen minutes on an R9700), so it is
# labelled `slow`; the default `ctest` still runs it.
if(RAD_HIP_FOUND AND TARGET r4d_selftest)
  add_test(NAME r4d_selftest
           COMMAND r4d_selftest ${RAD_PLUGIN_OUT}/kernels/libr4d.so)
  set_tests_properties(r4d_selftest PROPERTIES
    LABELS "slow;gpu"
    SKIP_RETURN_CODE 77
    TIMEOUT 2400
    ENVIRONMENT "RADIANCE_HOME=${CMAKE_BINARY_DIR}/radiance_home")
endif()

if(RAD_HIP_FOUND AND TARGET halo_selftest AND TARGET libhalo)
  add_test(NAME halo_selftest
           COMMAND ${CMAKE_BINARY_DIR}/bin/halo_selftest ${RAD_PLUGIN_OUT}/kernels/libhalo.so)
  set_tests_properties(halo_selftest PROPERTIES
    LABELS "slow;gpu"
    SKIP_RETURN_CODE 77
    TIMEOUT 2400
    ENVIRONMENT "RADIANCE_HOME=${CMAKE_BINARY_DIR}/radiance_home")
endif()

if(RAD_HIP_FOUND AND TARGET r3d_selftest AND TARGET libr3d)
  add_test(NAME r3d_selftest
           COMMAND r3d_selftest ${RAD_PLUGIN_OUT}/kernels/libr3d.so)
  set_tests_properties(r3d_selftest PROPERTIES
    LABELS "slow;gpu"
    SKIP_RETURN_CODE 77
    TIMEOUT 2400
    ENVIRONMENT "RADIANCE_HOME=${CMAKE_BINARY_DIR}/radiance_home")
endif()

# cdna_selftest checks libcdna's row table (constraints, priorities, shape hooks) and diffs every
# schema it declares against libref's, slot for slot, so an op whose schema moves upstream is caught
# here rather than at load. Host only; milliseconds.
if(RAD_HIP_FOUND AND TARGET cdna_selftest)
  add_test(NAME cdna_selftest
           COMMAND cdna_selftest ${RAD_PLUGIN_OUT}/kernels/libcdna.so)
  set_tests_properties(cdna_selftest PROPERTIES
    LABELS "fast;unit"
    TIMEOUT ${RAD_TEST_TIMEOUT}
    ENVIRONMENT "RADIANCE_HOME=${CMAKE_BINARY_DIR}/radiance_home")
endif()

# libcdna's runtime-LoRA rows on a gfx908 card (tests/cdna_lora_device_test.cpp): lora_cases.h's
# matrix against double sums and libref's bytes, and lora_expand_mm against double sums. rad-kbench
# never reaches these ops (no fixture records them). Skipped (77) without a gfx908 card.
if(RAD_HIP_FOUND AND TARGET libcdna)
  add_executable(cdna_lora_device_test ${CMAKE_CURRENT_SOURCE_DIR}/cdna_lora_device_test.cpp)
  set_target_properties(cdna_lora_device_test PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/tests)
  target_include_directories(cdna_lora_device_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
  target_link_libraries(cdna_lora_device_test PRIVATE radiance::abi ${RAD_HIP_RUNTIME} ${CMAKE_DL_LIBS})
  add_dependencies(cdna_lora_device_test libcdna libref)
  add_test(NAME cdna_lora_device_test_card
           COMMAND cdna_lora_device_test ${RAD_PLUGIN_OUT}/kernels/libcdna.so
                   ${RAD_PLUGIN_OUT}/kernels/libref.so)
  set_tests_properties(cdna_lora_device_test_card PROPERTIES
    LABELS gpu
    SKIP_RETURN_CODE 77
    TIMEOUT ${RAD_TEST_TIMEOUT}
    ENVIRONMENT "${RAD_TEST_CARD_ENV}")

  # libcdna's w4a8 gemm_nt_q row (the RDNA int4 trunk's format, Gemma 4 31B w4a8) against double
  # sums, libref held to the same sums: the GEMV, the 16-row MFMA stream and both tiles.
  add_executable(cdna_w4a8_device_test ${CMAKE_CURRENT_SOURCE_DIR}/cdna_w4a8_device_test.cpp)
  set_target_properties(cdna_w4a8_device_test PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/tests)
  target_link_libraries(cdna_w4a8_device_test PRIVATE radiance::abi ${RAD_HIP_RUNTIME} ${CMAKE_DL_LIBS})
  add_dependencies(cdna_w4a8_device_test libcdna libref)
  add_test(NAME cdna_w4a8_device_test_card
           COMMAND cdna_w4a8_device_test ${RAD_PLUGIN_OUT}/kernels/libcdna.so
                   ${RAD_PLUGIN_OUT}/kernels/libref.so)
  set_tests_properties(cdna_w4a8_device_test_card PROPERTIES
    LABELS gpu
    SKIP_RETURN_CODE 77
    TIMEOUT ${RAD_TEST_TIMEOUT}
    ENVIRONMENT "${RAD_TEST_CARD_ENV}")

  # libcdna's moe_gemm_iqr rows (IQ4R-V4's routed experts) against double sums: the gemv runs, the
  # MFMA tile, both activation orders, a_group 256, two to six bits and four classes.
  add_executable(cdna_moe_iqr_device_test ${CMAKE_CURRENT_SOURCE_DIR}/cdna_moe_iqr_device_test.cpp)
  set_target_properties(cdna_moe_iqr_device_test PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/tests)
  target_link_libraries(cdna_moe_iqr_device_test PRIVATE radiance::abi ${RAD_HIP_RUNTIME} ${CMAKE_DL_LIBS})
  add_dependencies(cdna_moe_iqr_device_test libcdna)
  add_test(NAME cdna_moe_iqr_device_test_card
           COMMAND cdna_moe_iqr_device_test ${RAD_PLUGIN_OUT}/kernels/libcdna.so)
  set_tests_properties(cdna_moe_iqr_device_test_card PROPERTIES
    LABELS gpu
    SKIP_RETURN_CODE 77
    TIMEOUT ${RAD_TEST_TIMEOUT}
    ENVIRONMENT "${RAD_TEST_CARD_ENV}")
  add_executable(cdna_ink_fused_device_test ${CMAKE_CURRENT_SOURCE_DIR}/cdna_ink_fused_device_test.cpp)
  set_target_properties(cdna_ink_fused_device_test PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/tests)
  target_link_libraries(cdna_ink_fused_device_test PRIVATE radiance::abi ${RAD_HIP_RUNTIME} ${CMAKE_DL_LIBS})
  add_dependencies(cdna_ink_fused_device_test libcdna)
  add_test(NAME cdna_ink_fused_device_test_card
           COMMAND cdna_ink_fused_device_test ${RAD_PLUGIN_OUT}/kernels/libcdna.so)
  set_tests_properties(cdna_ink_fused_device_test_card PROPERTIES
    LABELS gpu
    SKIP_RETURN_CODE 77
    TIMEOUT ${RAD_TEST_TIMEOUT}
    ENVIRONMENT "${RAD_TEST_CARD_ENV}")
endif()

# ================================================================== the chained waits' scalar-cache flush
#
# A chained kernel whose wait is r4d_chain_wait_vec skips `s_dcache_inv` (libr4d/r4d_chain.h). This
# compiles every unit with a chained kernel to gfx1201 assembly with the build's own flags and fails
# on a kernel that skips it and has a scalar load, from anything but its argument segment, behind
# its acquire. No card needed; it recompiles the kernels (minutes), hence `slow`.
find_package(Python3 QUIET COMPONENTS Interpreter)
if(RAD_HIP_FOUND AND Python3_FOUND AND CMAKE_EXPORT_COMPILE_COMMANDS)
  # It compiles J units at once: the host's cores, at most 24. The same figure is its PROCESSORS,
  # so a parallel ctest counts those compiles (and runs it alone when -j is smaller).
  cmake_host_system_information(RESULT rad_audit_j QUERY NUMBER_OF_LOGICAL_CORES)
  if(NOT rad_audit_j OR rad_audit_j GREATER 24)
    set(rad_audit_j 24)
  endif()
  add_test(NAME chain_scalar_audit
           COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/chain_scalar_audit.py
                   ${CMAKE_BINARY_DIR} ${CMAKE_BINARY_DIR}/chain_scalar_audit --check)
  set_tests_properties(chain_scalar_audit PROPERTIES LABELS "slow" TIMEOUT 1800
                       PROCESSORS ${rad_audit_j} ENVIRONMENT "J=${rad_audit_j}")
endif()

# ================================================================== libhalo's interface parity
#
# libhalo serves gfx1151 behind libr4d's exact interface (libhalo/halo_parity.cpp): the same op
# schemas and rows, so every model plugin runs on either. Host-only (the tables, no device calls);
# present when one build produces both plugins. Labelled `parity`: it fails while libr4d has ops
# libhalo has not ported yet (every one printed as "only in libr4d"), which the image's test stage
# leaves out; a schema both declare must still agree, or the loader refuses the second library.
if(TARGET halo_parity)
  add_test(NAME halo_parity
           COMMAND halo_parity ${RAD_PLUGIN_OUT}/kernels/libr4d.so ${RAD_PLUGIN_OUT}/kernels/libhalo.so)
  set_tests_properties(halo_parity PROPERTIES LABELS "parity" TIMEOUT 60)
endif()

# ================================================================== the device layer without SVM
#
# Without the KFD SVM API (e.g. a KVM guest whose amdgpu registered no device memory with HMM), ROCr
# cannot lock host memory in place, and the backend allocates pinned ranges from the host pool
# instead (core/device/aql.cpp, "pinned host memory, in pieces"). HSA_USE_SVM=0 forces that path, so
# device_test runs a second time on the card under it.
if(RAD_HIP_FOUND AND TARGET device_test)
  add_test(NAME device_test_nosvm COMMAND device_test -perf_)
  set_tests_properties(device_test_nosvm PROPERTIES
    LABELS gpu
    SKIP_RETURN_CODE 77
    TIMEOUT ${RAD_TEST_TIMEOUT}
    ENVIRONMENT "${RAD_TEST_CARD_ENV};HSA_USE_SVM=0")
endif()

# ================================================================== kernel arguments in host memory
#
# A card whose PCI BAR is smaller than its VRAM gets its kernel argument rings and recorded-pass
# argument blocks in pinned host memory (core/device/aql.cpp, init_devices). --host-kargs places
# them there on any card, so device_test and runtime_test run that path a second time.
if(RAD_HIP_FOUND)
  foreach(n device_test runtime_test)
    if(TARGET ${n})
      add_test(NAME ${n}_hostkargs COMMAND ${n} --host-kargs -perf_)
      set_tests_properties(${n}_hostkargs PROPERTIES
        LABELS gpu
        SKIP_RETURN_CODE 77
        TIMEOUT ${RAD_TEST_TIMEOUT}
        ENVIRONMENT "${RAD_TEST_CARD_ENV}")
    endif()
  endforeach()
endif()

# ================================================================== the host kernels
#
# rad-avx-check compares libavx with libref op by op at every ISA level the machine supports, and
# runs embed_lookup_q over a file-backed table with two ranks racing the read-ahead. The table is
# written beside the binary (filesystem reports a direct-I/O alignment) and in TMPDIR (a tmpfs
# reports none, so reads align by block size, as on btrfs).
if(TARGET libavx AND TARGET rad-avx-check)
  add_test(NAME avx_check
           COMMAND rad-avx-check --ref ${RAD_PLUGIN_OUT}/kernels/libref.so
                                 --avx ${RAD_PLUGIN_OUT}/kernels/libavx.so)
  set(env ${RAD_TEST_OMP_ENV} "ROCR_VISIBLE_DEVICES=99" ${RAD_TEST_SAN_ENV})
  set_tests_properties(avx_check PROPERTIES TIMEOUT ${RAD_TEST_TIMEOUT} ENVIRONMENT "${env}")
endif()

# The same checker on another host library (avx_subset_plugin.cpp: part of libref under another
# name): the ops it lacks are listed rather than failed, cases go to the row whose constraints admit
# them, and a declining row still fails.
if(TARGET rad-avx-check AND TARGET libref)
  add_library(avx_subset_plugin MODULE avx_subset_plugin.cpp)
  target_link_libraries(avx_subset_plugin PRIVATE radiance::abi ${CMAKE_DL_LIBS})
  add_test(NAME avx_check_general
           COMMAND sh ${CMAKE_CURRENT_SOURCE_DIR}/avx_check_general.sh
                   $<TARGET_FILE:rad-avx-check> ${RAD_PLUGIN_OUT}/kernels/libref.so
                   $<TARGET_FILE:avx_subset_plugin>)
  set(env ${RAD_TEST_OMP_ENV} "ROCR_VISIBLE_DEVICES=99" ${RAD_TEST_SAN_ENV})
  set_tests_properties(avx_check_general PROPERTIES TIMEOUT ${RAD_TEST_TIMEOUT} ENVIRONMENT "${env}")
endif()

# The ISA instruments' parsers, on fixtures in the script: no build tree, no card, no ROCm. The
# wave counts at the 24-VGPR boundaries and the waterfall back-edge detection are the parts that
# can be wrong without anything else noticing.
add_test(NAME isa_tools COMMAND sh ${CMAKE_SOURCE_DIR}/libr4d/isa/selftest.sh)
set_tests_properties(isa_tools PROPERTIES TIMEOUT ${RAD_TEST_TIMEOUT})

# ================================================================== the document as a test
#
# docs/OPS.md is the authoritative op table, so this test checks it against what the plugins dump
# (dropped optional operands, a missing `:inout`, parameters moved into `params`, undeclared
# parameters). Cheap, so in the fast tier. libr4d.so and glm.so are added when built; the script
# reports "  SKIP " rather than passing when a plugin will not dump.
set(RAD_OPSDOC_PLUGINS ${RAD_PLUGIN_OUT}/kernels/libref.so)
if(TARGET spechub)
  list(APPEND RAD_OPSDOC_PLUGINS ${RAD_PLUGIN_OUT}/kernels/spechub.so)
endif()
if(RAD_HIP_FOUND AND TARGET libr4d)
  list(APPEND RAD_OPSDOC_PLUGINS ${RAD_PLUGIN_OUT}/kernels/libr4d.so)
endif()
if(TARGET glm)
  list(APPEND RAD_OPSDOC_PLUGINS ${RAD_PLUGIN_OUT}/kernels/glm.so)
endif()
add_test(NAME ops_doc
         COMMAND ${CMAKE_SOURCE_DIR}/tools/ops_doc_check.sh
                 ${CMAKE_SOURCE_DIR}/docs/OPS.md $<TARGET_FILE:rad-schemas>
                 ${RAD_OPSDOC_PLUGINS})
set_tests_properties(ops_doc PROPERTIES
  SKIP_RETURN_CODE 77
  TIMEOUT ${RAD_TEST_TIMEOUT}
  ENVIRONMENT "ROCR_VISIBLE_DEVICES=99")

# Every kernel library built here must declare each op it shares with another the same way: the
# loader refuses a whole library at its first disagreeing schema (core/plugin/loader.cpp), and
# libr3d and libhalo are only loaded beside the others where a build has gfx11 targets (the image
# builds all five). tests/kernel_schema_sync.sh diffs every one this build produced at once.
set(RAD_SCHEMA_SYNC_PLUGINS)
foreach(p libref libavx libgeneric libr4d libr3d libhalo libr2d libgfx1030 libcdna libv20 glm spechub)
  if(TARGET ${p})
    list(APPEND RAD_SCHEMA_SYNC_PLUGINS ${RAD_PLUGIN_OUT}/kernels/${p}.so)
  endif()
endforeach()
add_test(NAME kernel_schema_sync
         COMMAND ${CMAKE_CURRENT_SOURCE_DIR}/kernel_schema_sync.sh $<TARGET_FILE:rad-schemas>
                 ${RAD_SCHEMA_SYNC_PLUGINS})
set_tests_properties(kernel_schema_sync PROPERTIES
  SKIP_RETURN_CODE 77
  TIMEOUT ${RAD_TEST_TIMEOUT}
  ENVIRONMENT "ROCR_VISIBLE_DEVICES=99")

# Fast host-only table/constraint/tunable/schema audit over EVERY built kernel plugin
# (gives libgeneric, libr2d, libv20, libcdna, libr3d, libhalo, libr4d, spechub, glm, libavx, libref
# instant fast-tier coverage in milliseconds).
add_executable(kernel_table_selftest kernel_table_selftest.cpp)
target_link_libraries(kernel_table_selftest PRIVATE radiance::abi ${CMAKE_DL_LIBS})
set_target_properties(kernel_table_selftest PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/tests)
foreach(p libref libavx libgeneric libr4d libr3d libhalo libr2d libgfx1030 libcdna libv20 glm spechub)
  if(TARGET ${p})
    add_dependencies(kernel_table_selftest ${p})
  endif()
endforeach()
add_test(NAME kernel_table_selftest
         COMMAND kernel_table_selftest ${RAD_SCHEMA_SYNC_PLUGINS})
set_tests_properties(kernel_table_selftest PROPERTIES
  LABELS "fast;unit"
  SKIP_RETURN_CODE 77
  TIMEOUT ${RAD_TEST_TIMEOUT}
  ENVIRONMENT "${RAD_TEST_ENV}")

# tools/rad-export. Its standard-library checks always run; the merge arithmetic runs where torch
# and safetensors import, and the PEFT comparison where peft and transformers do too.
find_program(RAD_PYTHON3 NAMES python3)

# core/server/dashboard_page.h is the build of dashboard/, committed because the engine's build has
# no Node. This fails while the page's sources and the header disagree.
if(RAD_PYTHON3 AND EXISTS ${CMAKE_SOURCE_DIR}/dashboard/package.json)
  add_test(NAME dashboard_page
           COMMAND ${RAD_PYTHON3} ${CMAKE_SOURCE_DIR}/tools/dashboard_embed.py check)
  set_tests_properties(dashboard_page PROPERTIES
    LABELS "fast;unit"
    TIMEOUT ${RAD_TEST_TIMEOUT})
endif()
if(RAD_PYTHON3 AND TARGET rad-convert AND TARGET rad-info AND TARGET radiance AND TARGET libref AND TARGET nemochonk)
  add_test(NAME nemochonk_synthetic_e2e
           COMMAND ${RAD_PYTHON3} ${CMAKE_SOURCE_DIR}/scripts/test_nemochonk_synthetic.py
                   --build-dir ${CMAKE_BINARY_DIR})
  set_tests_properties(nemochonk_synthetic_e2e PROPERTIES
    LABELS "e2e"
    TIMEOUT 300
    ENVIRONMENT "ROCR_VISIBLE_DEVICES=99;RADIANCE_HOST_VRAM_MIB=1024;OMP_NUM_THREADS=2")
endif()
# The header's digest proves sources and its own claim agree, nothing more: it cannot catch a
# tamper of the committed served bytes that rewrites that digest to match. This hashes the
# artifacts themselves from outside, so tampering with one alone fails.
add_test(NAME artifact_sums
         COMMAND sh ${CMAKE_CURRENT_SOURCE_DIR}/artifact_sums.sh ${CMAKE_SOURCE_DIR})
set_tests_properties(artifact_sums PROPERTIES LABELS "fast;unit" TIMEOUT ${RAD_TEST_TIMEOUT})
# The page rules that were each broken in production and are not visible to any C++ test: a tile
# figure that goes stale, a drift clause that fires on a prefill sample, a tile that clips its own
# figures. Cheap, and it needs neither Node nor a browser.
add_test(NAME page_rules
         COMMAND sh ${CMAKE_CURRENT_SOURCE_DIR}/page_rules.sh ${CMAKE_SOURCE_DIR})
set_tests_properties(page_rules PROPERTIES LABELS "fast;unit" TIMEOUT ${RAD_TEST_TIMEOUT})
add_test(NAME plugin_symbols
         COMMAND sh ${CMAKE_CURRENT_SOURCE_DIR}/plugin_symbols.sh ${RAD_PLUGIN_OUT})
set_tests_properties(plugin_symbols PROPERTIES LABELS "fast;unit" SKIP_RETURN_CODE 77 TIMEOUT ${RAD_TEST_TIMEOUT})

if(RAD_PYTHON3)
  add_test(NAME gpu_kernel_audit
           COMMAND ${RAD_PYTHON3} ${CMAKE_CURRENT_SOURCE_DIR}/gpu_kernel_audit.py ${CMAKE_SOURCE_DIR})
  set_tests_properties(gpu_kernel_audit PROPERTIES LABELS "fast;unit" TIMEOUT ${RAD_TEST_TIMEOUT})
  add_test(NAME vhead_test COMMAND ${RAD_PYTHON3} ${CMAKE_CURRENT_SOURCE_DIR}/vhead_test.py)
  set_tests_properties(vhead_test PROPERTIES LABELS "unit;fast" SKIP_RETURN_CODE 77 TIMEOUT ${RAD_TEST_TIMEOUT})
  add_test(NAME rad_export_test COMMAND ${RAD_PYTHON3} ${CMAKE_CURRENT_SOURCE_DIR}/rad_export_test.py)
  set_tests_properties(rad_export_test PROPERTIES LABELS "unit;fast" TIMEOUT ${RAD_TEST_TIMEOUT})
endif()

# ================================================================== the shipped plugins, out of tree
#
# Installs the build into a prefix, then configures, builds and installs every plugin directory
# standalone against it with find_package(radiance). The result must match the tree's plugins,
# vocabulary and registration, and serve rad-kbench's fixture through the installed tools
# (tests/oot_plugins.sh). The device libraries (libr4d, libr3d, libhalo) are
# included when the tree built them, with the same HIP compiler, targets, build type and
# RAD_HIP_VOPD_REPEATABLE. Labelled `oot`: it rebuilds every plugin and
# takes minutes.
#
# An installed radiance finds ROCm through ROCM_PATH and HIP_PATH (radiance-config.cmake), so the
# test gets the root of the HIP runtime this tree links, and that root's tools first on PATH: the
# out-of-tree build then uses the tree's ROCm whatever the shell that runs ctest exports. Left to
# the caller's environment, a shell without them failed to find hip_runtime.h, and one naming
# another ROCm build linked the out-of-tree libr4d against that one's runtime.
set(RAD_OOT_COMPILER "")
set(RAD_OOT_TARGETS "")
set(RAD_OOT_ENV "")
if(RAD_HIP_FOUND AND RAD_HIP_RUNTIME)
  get_filename_component(RAD_OOT_ROCM "${RAD_HIP_RUNTIME}" DIRECTORY)
  get_filename_component(RAD_OOT_ROCM "${RAD_OOT_ROCM}" DIRECTORY)
  set(RAD_OOT_ENV "ROCM_PATH=${RAD_OOT_ROCM}" "HIP_PATH=${RAD_OOT_ROCM}"
                  "PATH=${RAD_OOT_ROCM}/bin:${RAD_OOT_ROCM}/lib/llvm/bin:$ENV{PATH}")
endif()
if(RAD_HIP_FOUND AND (TARGET libr4d OR TARGET libr3d OR TARGET libr2d OR TARGET libgfx1030 OR TARGET libhalo OR TARGET libv20 OR TARGET libcdna))
  string(REPLACE ";" "\\;" RAD_OOT_ALL_ARCH "${RAD_GPU_TARGETS}")
  set(RAD_OOT_COMPILER "${CMAKE_HIP_COMPILER}")
  set(RAD_OOT_TARGETS "${RAD_OOT_ALL_ARCH}")
endif()
add_test(NAME oot_plugins
         COMMAND sh ${CMAKE_CURRENT_SOURCE_DIR}/oot_plugins.sh
                 ${CMAKE_BINARY_DIR} ${CMAKE_SOURCE_DIR} ${CMAKE_BINARY_DIR}/oot "${RAD_OOT_COMPILER}" "${RAD_OOT_TARGETS}"
                 "${RAD_HIP_VOPD_REPEATABLE}" "${CMAKE_CXX_COMPILER}" "${CMAKE_BUILD_TYPE}")
# RESOURCE_LOCK kbench_memory: its replay holds operands in host memory as the kbench entries do.
set_tests_properties(oot_plugins PROPERTIES
  LABELS "oot"
  TIMEOUT 3600
  RESOURCE_LOCK kbench_memory
  ENVIRONMENT "CMAKE_GENERATOR=${CMAKE_GENERATOR};${RAD_TEST_OMP_ENV};${RAD_OOT_ENV}")

# ================================================================== the kernel library, as a test
#
# rad-kbench replays data/kernels.rkb: every kernel of every loaded library against libref's
# recorded answers on seeded inputs, in guarded allocations. No model, oracle or network needed.
#
# kbench and kbench_moe check every library except the reference (--no-ref): its answers are what
# the fixture holds. --strict fails a stale fixture, and --coverage fails when a row a fixture
# reached (data/kbench_rows/) is no longer reached. Labelled `kbench`, which keeps them out of the
# fast tier (a replay takes seconds to minutes), and `gpu` only when libr4d is built, so
# `ctest -LE gpu` still runs them. `--max-cases 1` collapses a second seed of the same case; the
# depth sweep's cases differ in their operand shapes and all run. OpenMP waits passively: the host
# libraries' teams would otherwise spin between launches and starve what ctest -j runs beside them.
set(RAD_KBENCH_LABELS "kbench")
if(RAD_HIP_FOUND AND (TARGET libr4d OR TARGET libr3d OR TARGET libhalo OR TARGET libr2d OR TARGET libgfx1030 OR TARGET libv20 OR TARGET libcdna))
  set(RAD_KBENCH_LABELS "kbench;gpu")
endif()
set(RAD_KBENCH_ROWS ${CMAKE_SOURCE_DIR}/data/kbench_rows)
if(TARGET rad-kbench AND EXISTS ${CMAKE_SOURCE_DIR}/data/kernels.rkb)
  add_test(NAME kbench
           COMMAND rad-kbench --home ${RAD_PLUGIN_OUT} --max-cases 1 --no-ref --strict
                   --coverage ${RAD_KBENCH_ROWS})
  # RESOURCE_LOCK: each replay budgets a fraction of the memory available when it starts, so two
  # at once would together exceed it. They would also share the last-level cache and skew --bench.
  set_tests_properties(kbench PROPERTIES
    LABELS "${RAD_KBENCH_LABELS}"
    TIMEOUT 1800
    RESOURCE_LOCK kbench_memory
    PROCESSORS 4
    ENVIRONMENT "RADIANCE_HOME=${RAD_PLUGIN_OUT};${RAD_TEST_OMP_ENV};${RAD_TEST_SAN_ENV}")
endif()

# The same replay over the routed fixture, which covers the MoE ops, the gqa 8 attention dispatch
# and the MTP head (see the root CMakeLists). Separate tests, because a fixture records the one
# container it came from.
if(TARGET rad-kbench AND EXISTS ${CMAKE_SOURCE_DIR}/data/kernels_moe.rkb)
  add_test(NAME kbench_moe
           COMMAND rad-kbench --home ${RAD_PLUGIN_OUT} --max-cases 1 --no-ref --strict
                   --coverage ${RAD_KBENCH_ROWS}
                   --fixture ${RAD_PLUGIN_OUT}/kernels_moe.rkb)
  set_tests_properties(kbench_moe PROPERTIES
    LABELS "${RAD_KBENCH_LABELS}"
    TIMEOUT 1800
    RESOURCE_LOCK kbench_memory
    PROCESSORS 4
    ENVIRONMENT "RADIANCE_HOME=${RAD_PLUGIN_OUT};${RAD_TEST_OMP_ENV};${RAD_TEST_SAN_ENV}")
endif()

# The same replay over every served model's fixture (data/fixtures, see the root CMakeLists), one test a fixture:
# kbench_model_<leaf>. Labelled `kbench_models` as well, so `ctest -L kbench_models` replays every model.
foreach(fx IN LISTS RAD_MODEL_FIXTURES)
  get_filename_component(leaf ${fx} NAME_WLE)
  if(TARGET rad-kbench)
    add_test(NAME kbench_model_${leaf}
             COMMAND rad-kbench --home ${RAD_PLUGIN_OUT} --max-cases 1 --no-ref --strict
                     --coverage ${RAD_KBENCH_ROWS}
                     --fixture ${RAD_PLUGIN_OUT}/fixtures/${leaf}.rkb)
    set_tests_properties(kbench_model_${leaf} PROPERTIES
      LABELS "${RAD_KBENCH_LABELS};kbench_models"
      TIMEOUT 3600
      RESOURCE_LOCK kbench_memory
      PROCESSORS 4
      ENVIRONMENT "RADIANCE_HOME=${RAD_PLUGIN_OUT};${RAD_TEST_OMP_ENV};${RAD_TEST_SAN_ENV}")
  endif()
endforeach()

# libref against its own recordings, both fixtures, at tolerance zero: it is deterministic and
# machine-independent by construction, so any difference is a change in libref (or in the draw)
# that would otherwise become the next recording's target. This is the oracle's regression test.
# Its answers are cached under $RADIANCE_HOME/cache/kbench, keyed by libref's build-id and
# everything it links, the input bytes and the case, so an unchanged libref replays in seconds and
# a rebuilt one in full; the comparison runs either way. Labelled `slow` for the full run.
if(TARGET rad-kbench AND TARGET libref AND EXISTS ${CMAKE_SOURCE_DIR}/data/kernels.rkb AND
   EXISTS ${CMAKE_SOURCE_DIR}/data/kernels_moe.rkb)
  add_test(NAME kbench_ref
           COMMAND rad-kbench --home ${RAD_PLUGIN_OUT} --kernels libref --max-cases 1 --strict
                   --coverage ${RAD_KBENCH_ROWS}
                   --fixture ${RAD_PLUGIN_OUT}/kernels.rkb
                   --fixture ${RAD_PLUGIN_OUT}/kernels_moe.rkb)
  set_tests_properties(kbench_ref PROPERTIES
    LABELS "kbench;slow"
    TIMEOUT 3600
    RESOURCE_LOCK kbench_memory
    PROCESSORS 4
    ENVIRONMENT "RADIANCE_HOME=${RAD_PLUGIN_OUT};${RAD_TEST_OMP_ENV};${RAD_TEST_SAN_ENV}")
endif()

# Model-local device kernels are checked on the actual engine queue against libref.
if(TARGET nemotron35_device_test)
  set_target_properties(nemotron35_device_test PROPERTIES ENABLE_EXPORTS ON)
  add_dependencies(nemotron35_device_test libref)
  if(TARGET libr4d AND TARGET libgeneric)
    add_dependencies(nemotron35_device_test libr4d libgeneric)
    add_test(NAME nemotron35_device_test_card COMMAND nemotron35_device_test)
    set_tests_properties(nemotron35_device_test_card PROPERTIES LABELS "gpu"
      SKIP_RETURN_CODE 77 ENVIRONMENT "${RAD_TEST_CARD_ENV};RAD_TEST_CPU_BUDGET=0" TIMEOUT 180)
  endif()
endif()

# The ggml rows' decode band over IQ2_XXS and Q8_0 (r4d_ggml_wmma.hip): random llama.cpp blocks held to
# a double dequant reference, a row's bits at every M, and the moe rows equal to the gemm's.
if(TARGET r4d_ggml_wmma_device_test)
  set_target_properties(r4d_ggml_wmma_device_test PROPERTIES ENABLE_EXPORTS ON)
  if(TARGET libr4d)
    add_dependencies(r4d_ggml_wmma_device_test libr4d)
    add_test(NAME r4d_ggml_wmma_device_test_card COMMAND r4d_ggml_wmma_device_test)
    set_tests_properties(r4d_ggml_wmma_device_test_card PROPERTIES LABELS "gpu"
      SKIP_RETURN_CODE 77 ENVIRONMENT "${RAD_TEST_CARD_ENV};RAD_TEST_CPU_BUDGET=0" TIMEOUT 600)
  endif()
endif()

# Large BF16 GEMMs require real device memory; ordinary host entries skip them.
if(TARGET r4d_bf16_capacity_test)
  set_target_properties(r4d_bf16_capacity_test PROPERTIES ENABLE_EXPORTS ON)
  if(TARGET libr4d)
    add_dependencies(r4d_bf16_capacity_test libr4d)
    add_test(NAME r4d_bf16_capacity_test_card COMMAND r4d_bf16_capacity_test)
    set_tests_properties(r4d_bf16_capacity_test_card PROPERTIES LABELS "gpu"
      SKIP_RETURN_CODE 77 ENVIRONMENT "${RAD_TEST_CARD_ENV};RAD_TEST_CPU_BUDGET=0" TIMEOUT 300)
  endif()
endif()

# The vendor record, verified: every file under vendor/ -- the lifts, the patch series, the record
# itself -- hashed against vendor/SHA256SUMS. A changed file the record does not carry, or one that
# arrived unrecorded, is an unrecorded change to a lifted dependency, which is the thing UPSTREAM
# exists to prevent and nothing else notices. It reads the source tree only: no build inputs, no
# machine state, so it runs wherever the suite runs.
add_test(NAME vendor_sums
         COMMAND sh ${CMAKE_CURRENT_SOURCE_DIR}/vendor_sums.sh ${CMAKE_SOURCE_DIR})
set_tests_properties(vendor_sums PROPERTIES LABELS "unit" TIMEOUT ${RAD_TEST_TIMEOUT})

# Every binary the build wrote carries its GPU code as an uncompressed offload bundle: the engine
# refuses a compressed one at the kernel's first launch (core/device/aql_code.cpp), and some ROCm
# toolchains compress by default. Reads only each file's .hip_fatbin section. Not a *_test.cpp:
# the glob above would also build it as a harness test, and it takes directories, not cases.
if(RAD_HIP_FOUND)
  add_executable(offload_uncompressed_check offload_uncompressed_check.cpp)
  add_test(NAME offload_uncompressed_test
           COMMAND offload_uncompressed_check ${CMAKE_BINARY_DIR}/bin ${RAD_PLUGIN_OUT})
  set_tests_properties(offload_uncompressed_test PROPERTIES LABELS "unit" SKIP_RETURN_CODE 77
                       TIMEOUT ${RAD_TEST_TIMEOUT})
endif()

# v20_iqr_prefill_device_test: live gfx906 (MI50/MI60) parity & guard test for MAD-trellis and s4/t4 prefill GEMMs.
if(RAD_HIP_FOUND AND TARGET libv20)
  add_executable(v20_iqr_prefill_device_test ${CMAKE_CURRENT_SOURCE_DIR}/v20_iqr_prefill_device_test.cpp)
  set_target_properties(v20_iqr_prefill_device_test PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/tests)
  target_include_directories(v20_iqr_prefill_device_test PRIVATE ${CMAKE_SOURCE_DIR}/abi ${CMAKE_SOURCE_DIR}/libv20)
  target_compile_options(v20_iqr_prefill_device_test PRIVATE -ffp-contract=off)
  target_link_libraries(v20_iqr_prefill_device_test PRIVATE radiance::abi ${RAD_HIP_RUNTIME} ${CMAKE_DL_LIBS})
  add_dependencies(v20_iqr_prefill_device_test libv20)
  add_test(NAME v20_iqr_prefill_device_test
           COMMAND v20_iqr_prefill_device_test $<TARGET_FILE:libv20>)
  set_tests_properties(v20_iqr_prefill_device_test PROPERTIES
    LABELS "gpu"
    RESOURCE_LOCK card
    SKIP_RETURN_CODE 77
    TIMEOUT ${RAD_TEST_TIMEOUT}
    ENVIRONMENT "${RAD_TEST_CARD_ENV}")
endif()

# v20_gemm_bias_bf16_device_test: live gfx906 (MI50/MI60) parity & guard test for bf16 gemm_nt_bias.
if(RAD_HIP_FOUND AND TARGET libv20)
  add_executable(v20_gemm_bias_bf16_device_test ${CMAKE_CURRENT_SOURCE_DIR}/v20_gemm_bias_bf16_device_test.cpp)
  set_target_properties(v20_gemm_bias_bf16_device_test PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/tests)
  target_include_directories(v20_gemm_bias_bf16_device_test PRIVATE ${CMAKE_SOURCE_DIR}/abi ${CMAKE_SOURCE_DIR}/libv20)
  target_compile_options(v20_gemm_bias_bf16_device_test PRIVATE -ffp-contract=off)
  target_link_libraries(v20_gemm_bias_bf16_device_test PRIVATE radiance::abi ${RAD_HIP_RUNTIME} ${CMAKE_DL_LIBS})
  add_dependencies(v20_gemm_bias_bf16_device_test libv20)
  add_test(NAME v20_gemm_bias_bf16_device_test
           COMMAND v20_gemm_bias_bf16_device_test $<TARGET_FILE:libv20>)
  set_tests_properties(v20_gemm_bias_bf16_device_test PROPERTIES
    LABELS "gpu"
    RESOURCE_LOCK card
    SKIP_RETURN_CODE 77
    TIMEOUT ${RAD_TEST_TIMEOUT}
    ENVIRONMENT "${RAD_TEST_CARD_ENV}")
endif()

if(RAD_HIP_FOUND AND TARGET libv20 AND TARGET libref)
  add_executable(v20_group256_device_test v20_group256_device_test.cpp)
  target_link_libraries(v20_group256_device_test PRIVATE ${RAD_TEST_CORE} ${CMAKE_DL_LIBS})
  target_include_directories(v20_group256_device_test PRIVATE ${CMAKE_SOURCE_DIR}/abi ${CMAKE_SOURCE_DIR}/core ${CMAKE_SOURCE_DIR}/tests)
  target_compile_options(v20_group256_device_test PRIVATE -ffp-contract=off)
  set_target_properties(v20_group256_device_test PROPERTIES
    ENABLE_EXPORTS ON
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/tests)
  add_dependencies(v20_group256_device_test libv20 libref)
  add_test(NAME v20_group256_device_test
           COMMAND v20_group256_device_test $<TARGET_FILE:libv20> $<TARGET_FILE:libref>)
  set_tests_properties(v20_group256_device_test PROPERTIES
    LABELS "gpu"
    RESOURCE_LOCK card
    SKIP_RETURN_CODE 77
    TIMEOUT ${RAD_TEST_TIMEOUT}
    ENVIRONMENT "${RAD_TEST_CARD_ENV}")
endif()


if(RAD_HIP_FOUND AND TARGET libv20 AND TARGET libref)
  add_executable(v20_moe_device_test v20_moe_device_test.cpp)
  target_link_libraries(v20_moe_device_test PRIVATE ${RAD_TEST_CORE} ${CMAKE_DL_LIBS})
  target_include_directories(v20_moe_device_test PRIVATE ${CMAKE_SOURCE_DIR}/abi ${CMAKE_SOURCE_DIR}/core ${CMAKE_SOURCE_DIR}/tests)
  target_compile_options(v20_moe_device_test PRIVATE -ffp-contract=off)
  set_target_properties(v20_moe_device_test PROPERTIES
    ENABLE_EXPORTS ON
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/tests)
  add_dependencies(v20_moe_device_test libv20 libref)
  add_test(NAME v20_moe_device_test
           COMMAND v20_moe_device_test $<TARGET_FILE:libv20> $<TARGET_FILE:libref>)
  set_tests_properties(v20_moe_device_test PROPERTIES
    LABELS "gpu"
    RESOURCE_LOCK card
    SKIP_RETURN_CODE 77
    TIMEOUT ${RAD_TEST_TIMEOUT}
    ENVIRONMENT "${RAD_TEST_CARD_ENV}")
endif()


# v20_fp8_device_test: live gfx906 (MI50/MI60) parity & guard test for FP8 quantisers and fp8a8/fp8a8f32 GEMM.
if(RAD_HIP_FOUND AND TARGET libv20)
  add_executable(v20_fp8_device_test ${CMAKE_CURRENT_SOURCE_DIR}/v20_fp8_device_test.cpp)
  set_target_properties(v20_fp8_device_test PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/tests)
  target_include_directories(v20_fp8_device_test PRIVATE ${CMAKE_SOURCE_DIR}/abi ${CMAKE_SOURCE_DIR}/libv20)
  target_compile_options(v20_fp8_device_test PRIVATE -ffp-contract=off)
  target_link_libraries(v20_fp8_device_test PRIVATE radiance::abi ${RAD_HIP_RUNTIME} ${CMAKE_DL_LIBS})
  add_dependencies(v20_fp8_device_test libv20)
  add_test(NAME v20_fp8_device_test
           COMMAND v20_fp8_device_test $<TARGET_FILE:libv20>)
  set_tests_properties(v20_fp8_device_test PROPERTIES
    LABELS "gpu"
    RESOURCE_LOCK card
    SKIP_RETURN_CODE 77
    TIMEOUT ${RAD_TEST_TIMEOUT}
    ENVIRONMENT "${RAD_TEST_CARD_ENV}")
endif()

# v20_mxfp4_device_test: live gfx906 (MI50/MI60) parity & guard test for OCP-MXFP4 (mxfp4a8) GEMM.
if(RAD_HIP_FOUND AND TARGET libv20)
  add_executable(v20_mxfp4_device_test ${CMAKE_CURRENT_SOURCE_DIR}/v20_mxfp4_device_test.cpp)
  set_target_properties(v20_mxfp4_device_test PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/tests)
  target_include_directories(v20_mxfp4_device_test PRIVATE ${CMAKE_SOURCE_DIR}/abi ${CMAKE_SOURCE_DIR}/libv20)
  target_compile_options(v20_mxfp4_device_test PRIVATE -ffp-contract=off)
  target_link_libraries(v20_mxfp4_device_test PRIVATE radiance::abi ${RAD_HIP_RUNTIME} ${CMAKE_DL_LIBS})
  add_dependencies(v20_mxfp4_device_test libv20)
  add_test(NAME v20_mxfp4_device_test
           COMMAND v20_mxfp4_device_test $<TARGET_FILE:libv20>)
  set_tests_properties(v20_mxfp4_device_test PROPERTIES
    LABELS "gpu"
    RESOURCE_LOCK card
    SKIP_RETURN_CODE 77
    TIMEOUT ${RAD_TEST_TIMEOUT}
    ENVIRONMENT "${RAD_TEST_CARD_ENV}")
endif()

# ================================================================== tiers
#
# `fast` goes on every test registered above that carries none of slow, gpu, oot, perf, e2e and
# kbench, so the inner loop's membership is decided here alone. Every `gpu` test takes the card lock: two tests
# that each commit device memory, or each time kernels, must not share a card. COST starts the
# longest tests first in a parallel run, so they are not left on the critical path.
get_property(RAD_ALL_TESTS DIRECTORY PROPERTY TESTS)
foreach(t ${RAD_ALL_TESTS})
  get_test_property(${t} LABELS labels)
  if(NOT labels)
    set(labels "")
  endif()
  if(NOT labels MATCHES "(^|;)(slow|gpu|oot|perf|e2e|kbench|parity)(;|$)")
    set_property(TEST ${t} APPEND PROPERTY LABELS fast)
  endif()
  if(labels MATCHES "(^|;)gpu(;|$)")
    set_property(TEST ${t} APPEND PROPERTY RESOURCE_LOCK card)
  endif()
endforeach()
foreach(cost IN ITEMS kbench_ref:500 r4d_selftest:350 halo_selftest:350 r3d_selftest:200
                      kbench:20 kbench_moe:15 engine_e2e_test:12
                      device_test:25 quant_ggml_test:20 arch_test:15 tokenizer_test:15
                      glm5next_test:15 ref_test:12 mem_test:12 sched_test:10 checkpoint_test:10
                      mtp_block_test_shard0:10 mtp_block_test_shard1:10
                      mtp_block_test_shard2:10 mtp_block_test_shard3:10)
  string(REPLACE ":" ";" cost ${cost})
  list(GET cost 0 t)
  list(GET cost 1 c)
  if(TEST ${t})
    set_tests_properties(${t} PROPERTIES COST ${c})
  endif()
endforeach()

if(TEST vision_cache_test)
  set_tests_properties(vision_cache_test PROPERTIES ENVIRONMENT "RADIANCE_DS41_VISION_MIB=16")
endif()
