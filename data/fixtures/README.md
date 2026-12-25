# Model fixtures for rad-kbench

One recording per served container and KV-cache width. Each is `rad-kbench --record` run on a skeleton of the container,
at the token counts its declare asks for. All were recorded on 2026-11-24 with this tree's rad-kbench (4258a6a20), the host
backend and libref as the oracle, except breeze-tts2-bf16_kvi8, gemma4-31b-w4a8_kvi8, minicpm5-2b-iq8r_kvi8,
minimax-music3-bf16_kvi8, q38-27b-bf16_kvi8, qwen3.8-27b-iq8r-dflash_kvi8 and qwen3.8-next-flash-iqr-v4_kvi8, recorded again
on 2026-12-13 (fixture version 7) once an int8 cache could be described.
gemma4-31b-w4a8 and q38-27b-bf16 came from `data/recipes/gemma4-31b-dense-bf16-w4a8.recipe` (Google's bf16 gemma-4-31B-it,
no `--draft-model`) and `data/recipes/q38-27b-bf16.recipe`. `kernels.rkb` and `kernels_moe.rkb` in `data/` are
not repeated here.

Where a model's two cache widths record exactly the same cases (byte-identical files), one file is kept without the
`_kv` suffix: embeddinggemma2-bf16, hunyuan3d-2-bf16, minimax-h3-i8, qwen-image-2.1-bf16 and qwen-image-2.1-iq8r.

Recording one (CPU only; a skeleton holds the tables, so a 300 GB container records in minutes):

    rad-kbench -m <model.rad> --home <home> --skeleton /tmp/<model>.skel.rad
    rad-kbench -m /tmp/<model>.skel.rad --home <home> --ref libref --max-cases 1 \
               --kv-cache-dtype bf16|i8 [--max-tok N] --record data/fixtures/<model>_kv<dtype>.rkb

- `--ref libref`: since the exl3 plugin, exl3ref also declares itself a reference. Without the flag a recording can pick it
  and record nothing.
- `--max-tok`: some declares need more than the default 512, and the declare says how many:
  - breeze-tts2: 1024
  - minimax-music3: 1380
  - hunyuan3d-2: 32768
  - minimax-h3-i8: 59301 (CPU reference at up to 59k tokens: about an hour)
- `HIP_VISIBLE_DEVICES`: qwen3.8-next-flash-iqr-v4, q38-flashnext-bf16 and unlimited-ocr-bf16 need a
  visible card for the declare (`router_gemm_topk_scatter_bf16` initialises a device instance). The reference itself still
  runs on the host. gemma4-31b-w4a8 needs one too: on the host backend every GPU library counts, so its decode band
  resolves to libr3d's `gemm_nt_q_w4a8_m16` (the weight as stored) and its prefill bands to libr4d's `gemm_w4a8_*`
  (libr4d's fragment order), and declare refuses a weight wanted in two stored forms.

Not recorded:
- minicpm5-2b-bf16: `llama_dense_fp8: rad_arch_declare returned unsupported`.
- h3-skel: a block-fp8 container this tree no longer serves.

Replay: `ctest -L kbench_models` runs one `kbench_model_<file>` test per fixture (tests/CMakeLists.txt), or by hand:

    rad-kbench --home <home> --max-cases 1 --no-ref --strict --fixture <home>/fixtures/<file>.rkb

Some of these tests fail at 4258a6a20:
- the *_kvi8 fixtures of a model with paged attention recorded on 2026-11-24 hold a bf16 `[., 2D]` cache under
  `kv_dtype=i8`, so every attention case in them is really bf16-cache attention, and the int8 rows refuse it. **This was
  the recorder's fault, not the kernels'**: no hook described an int8 cache, whose rows end in two f16 scales that cannot
  be drawn as codes. libref's and the shared `attn_paged` hooks now describe it at 2*hd+4 bytes with
  `RAD_FILL_KV_SCALES`, and a replay lists these cases as stale ("re-record this fixture"), since libref now refuses a
  cache whose dtype contradicts `kv_dtype`. The seven *_kvi8 fixtures named at the top are recorded again and their
  int8 attention passes on gfx1201 and gfx1102. d1-3b-text_kvi8 and qwen3.5-0.8b-bf16_kvi8 are not: no recipe here says
  how their containers were made. q38-flashnext-bf16_kvi8 is upstream's to record again. A recording on the host
  backend (no card visible) prints a FAIL for every device row it selects, which cannot run there; the recorded answers
  are libref's and are unaffected;
- qk_norm_rope_bf16 refuses imrope on qwen-image-2.1;
- hc_read_e4m3 is over tolerance, and qsa_work_bf16 describes `nc` as i32[8] where the recording has i32[4], on
  qwen3.8-next-flash;
- attn_dense_small_h256 / h64 are wrong on three minimax cases.

Coverage ratchets (`data/kbench_rows/kbench_rows_<fixture>_<library>.txt`) are not written for these fixtures yet. Write them
with `--coverage data/kbench_rows --coverage-write` on a machine with the gfx1201 libraries once the failures above are settled.
