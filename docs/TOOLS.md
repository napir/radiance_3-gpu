# CLI Tools & Recipe Syntax

Radiance installs **8 C++ binaries** (plus optional `rad-pdf` when built with `RAD_PDFIUM_DIR`) and the `rad-export` Python helper script, and builds 2 additional test/dev tools. Run `<tool> --help` for full option lists.

## Installed Tools

| Tool | Purpose |
|---|---|
| `rad-info` | Inspect `.rad` container metadata, tensors, vocab, recipes, unreferenced holes, or loaded plugins and their options (`--plugins`) |
| `rad-convert` | Convert and quantise Hugging Face / GGUF checkpoints (plus vision towers & drafters) into `.rad` containers |
| `rad-sidecar` | Quantise selected plain weights of an existing `.rad` into a sidecar `.rad` (`weight-sidecar`) |
| `rad-kbench` | Verify kernel correctness against `libref` and benchmark throughput/bandwidth (`--bench`, `--report`) |
| `rad-tune` | Auto-tune kernel `RadTunable` axes for a model's declared shapes on the local GPU |
| `rad-schemas` | Print and diff op schemas declared by kernel `.so` plugins |
| `rad-tokcheck` | Validate Radiance's tokenizer against `tokref` and Hugging Face token IDs |
| `rad-yaml` | Convert pre-2.0 `radiance` CLI flags into a `radiance.yaml` file |
| `rad-pdf` | *(Optional, when `RAD_PDFIUM_DIR` is set)* Render PDF document parts to images for VLM ingestion |
| `rad-export` | Python helper script to export a finetuned checkpoint to `.rad` using a stock recipe |

*(Build/test-only C++ tools, not installed: `rad-gbnf-check` for GBNF grammar mask differential checks, `rad-chatparse` for reply/tool parser checks. Offline Python utilities in `tools/`: `dashboard_embed.py`, `gen_grapheme_ucd.py`, `gg_mr_forms.py`, `gptoss_prep.py`, `pad_tp.py`, `pad_verify.py`, `vhead.py`.)*

---

## `rad-info`

```sh
rad-info model.rad                    # summary (arch, tensors, sizes, quant)
rad-info -v model.rad                 # list every tensor and encoding
rad-info --meta model.rad             # metadata table
rad-info --recipe model.rad           # embedded conversion recipe
rad-info --plugins                    # list all plugins found in $RADIANCE_HOME, with their options
rad-info --unreferenced model.rad     # byte ranges reclaimable after --in-place --replace
rad-info --weights-dump w.bin model.rad   # every weight's identity and plane bytes, to compare files
```

---

## `rad-convert`

Packs a `.gguf`, `.safetensors`, `index.json`, or Hugging Face checkpoint directory into a self-contained `.rad` file:

```sh
rad-convert <input> -o <model.rad> [options]
```

A GGUF split (`<name>-00001-of-0000N.gguf` .. `<name>-0000N-of-0000N.gguf`, as `gguf-split` writes it) is given by its first part: the other parts are read from beside it and the split converts as one checkpoint. A missing part, a part whose `split.*` keys disagree with the first's, a tensor in two parts, or naming a part other than the first stops the conversion.

The checkpoint's own sampling travels with it: a Hugging Face directory's `generation_config.json`, or a GGUF's `general.sampling.*` (temp, top_k, top_p and min_p; any other key is named as not applied), becomes the container's `generation.*` metadata, the default for a request that sends no sampler fields. The server's `--generation-config`, a `<model>.generation.json` beside the container, and `--temp` / `--top-k` / `--top-p` / `--min-p` override it.

**Common flags:**
- `--recipe FILE` — Quantisation recipe file (see syntax below).
- `--quant 'PATTERN=QUANTISER:k=v,...'` — Inline rule prepended ahead of `--recipe` (repeatable).
- `--expert-stats FILE` — Ranks the model's experts for `rank:` recipe rules (below) from a `radiance-expert-stats` JSON (the file `--expert-stats` serves at runtime): its `decode` counts summed per expert over layers, rank 1 the busiest. Required when any rule names a rank.
- `--list-quantizers` — Print all loaded quantisers and their options.
- `--draft-model DIR` — Bundle a separate drafter repo (e.g. DFlash2) under `draft.`.
- `--add FILE` — Merge additional `.safetensors` or torch.save (`.pt`, `.pth`) files (e.g. separate VAE / text encoder).
- `--tokenizer F` / `--tokenizer2 F` / `--chat-template F` — Bake tokenizer(s) or override chat template.
- `--imatrix F` — Apply llama.cpp importance matrix for weighting and expert popularity profile.
- `--set K=V` — Set metadata key seen by declare and written into container (repeatable).
- `--max-ctx N` / `--max-tok N` / `--max-seqs N` / `--kv-cache-dtype bf16|i8|i6r|i4r` — Declare bounds used to verify kernel coverage. For a small card served at a few sequences, `--max-seqs` keeps the check off kernels only wider batches resolve to (e.g. libr3d's 2-bit MTP draft head, whose skinny and tiled kernels store the weight differently), and `--kv-cache-dtype i6r` checks the rotated-cache attention rows (libr3d's head_dim 256 GQA-4 rows exist only at i4r/i6r).
- `--gpus 0,1` — GPUs used by HIP-accelerated quantisers (e.g. trellis GPTQ).
- `--reuse C --in-place [--replace]` — Append or replace weights in an existing container without rewriting untouched planes.

### Recipe Syntax

One rule per line (`#` starts a comment); the **first** glob pattern matching a logical weight name wins. Unmatched weights keep their checkpoint encoding. `$VAR` expands environment variables.

A pattern may instead be `rank:LO-HI` — a **place in the expert order** given by `--expert-stats`, 1-based, negatives from the end (`rank:-128--1` is the coldest tail), `rank:*` the whole order. It matches a routed expert's weights (a name with `_exps.<id>.`) when that expert's rank falls in the range, and nothing else; `rank:LO-HI:GLOB` wants the place **and** a name the glob matches (one expert's gate_up and down share a rank but not their options). Any number of ranges over any parts of the order stores one model at several rates — `--expert-stats` prints what each rule decides and a per-rate summary — and what no rank rule covers is decided by the rules below, like any other weight.

```text
# PATTERN                   QUANTISER   KEY=VALUE ...
*.embed_tokens.weight       cast        dtype=bf16
*.lm_head.weight            rtn         codes=i8 block=1x128 scale=bf16
*.self_attn.*_proj.weight   gptq        codes=i8 block=1x256 scale=bf16 transform=fwht256
*.experts.*.weight          gptq        tcq=4 tcq_code=mad block=1x128 scale=bf16
```

**Built-in quantisers (`libquant`):**
- `rtn` — Round-to-nearest (`rule=absmax|mx|fixed|search`).
- `gptq` — Hessian error feedback (`act_order=1`, `tcq_order=1`, `cd=N`, `rescale=1`, `dyn=1`).
- `gptqsim` — Runs `gptq` and stores decoded plain `bf16` (W16A16 simulation).
- `awq`, `autoround`, `paroquant` — Activation-aware / learned rounding / Givens rotation quantisers.
- `ggml` — 19 llama.cpp K-/I-quant and legacy formats (`q4_0`..`q8_0`, `q2_K`..`q6_K`, `iq1_s`..`iq4_xs`).
- `m2xfp4`, `bf16x12`, `cast` — Specialised formats and plain float casts.
- `exl3i` (out-of-tree `exl3quant` plugin) — EXL3-V3 trellis import at any 1/8-bit rate (`mad` codebook).

See `data/recipes/` for production recipes and [`docs/IQR.md`](IQR.md) / [`docs/MOE-W4.md`](MOE-W4.md) for format details.

---

## `rad-sidecar`

Quantises a subset of plain weights from an existing `.rad` into a small sidecar container loaded via `weight-sidecar:` in `radiance.yaml`:

```sh
rad-sidecar model.rad -o sidecar.rad --recipe sidecar.recipe
rad-sidecar model.rad -o adapter.rad --add extra.safetensors   # tensors the container lacks, as stored
```

`--add FILE` (repeatable) writes every plain bf16/f16/f32 tensor of a `.safetensors` under its own name, a weight a plugin declares beyond the container's, such as an out-of-tree architecture's adapter. The engine serves such added entries; a sidecar that replaces nothing is not bound to the container it was written from.

---

## `rad-kbench` & `rad-tune`

**`rad-kbench`** checks kernel correctness against `libref` and benchmarks speed/bandwidth:

```sh
# Replay recorded fixtures (no weights needed)
rad-kbench --fixture data/kernels.rkb --fixture data/kernels_moe.rkb --bench

# Test kernels resolved for a specific container
rad-kbench -m model.rad --op gemm --bench --report report.md

# Record a fixture from a model, or write a sparse metadata-only skeleton container
rad-kbench -m model.rad --record model.rkb
rad-kbench -m model.rad --skeleton model.skel.rad
```

**`rad-tune`** sweeps `RadTunable` axes for a model's declared shapes and writes `<RADIANCE_HOME>/tune/<machine>.tune`:

```sh
rad-tune -m model.rad --tp 2 --kv-cache-dtype i8 --num-speculative-tokens auto
rad-tune -m model.rad --op gemm --dry-run
```

---

## `rad-schemas`, `rad-tokcheck`, `rad-yaml` & `rad-export`

```sh
# Diff op schemas across kernel plugins (used by ctest -R ops_doc)
rad-schemas build/radiance_home/kernels/libref.so build/radiance_home/kernels/libr4d.so

# Verify tokenizer against reference & HF IDs
rad-tokcheck tokenizer.json corpus.txt --hf-dir hf_ids/

# A Mistral Tekken release (tekken.json only): convert, then check ids and decode round trip
# against the independent tiktoken-style reference (tools/tekken_ref.py)
python3 tools/tekken_to_hf.py tekken.json tok/
python3 tools/tekken_ref.py tekken.json --selftest --corpus corpus/
rad-tokcheck tok/tokenizer.json corpus/*.txt --hf-dir corpus/special --roundtrip --no-ref
rad-tokcheck tok/tokenizer.json corpus/*.txt --hf-dir corpus/user --user --roundtrip --no-ref

# The same for a GGUF's vocab, as rad-convert reads it (ids from llama.cpp's llama-tokenize, no BOS)
rad-tokcheck --no-ref model.gguf corpus.txt --hf-dir llama_ids/

# Migrate legacy CLI flags to YAML
rad-yaml --model model.rad --tp 2 --kv-cache-dtype i8 > radiance.yaml

# Export a finetune with a stock recipe
rad-export /path/to/hf-finetune -o out.rad --recipe data/recipes/q38-27b-iq8r.recipe
```

---

## Built-In Engine Modes

Configured under a model entry in `radiance.yaml`:
- **`diagnose: DIR`** — Runs the built-in latency, throughput, concurrency and parity measurement suite ([`docs/DIAGNOSE.md`](DIAGNOSE.md)).
- **`autodiagnose: true`** — Runs automated correctness checks (greedy determinism, op-repeat, op-oracle vs `libref`, prefix cache) and exits ([`docs/DIAGNOSE.md`](DIAGNOSE.md)).
- **`calib-corpus` / `calib-dir`** — Records activation Hessians/Grams for GPTQ/IQR calibration.
- **`kld-record` / `kld-ref`** — Measures KL divergence between a reference container and a quantised container (below).

### Measuring a conversion with `kld-record` / `kld-ref`

A recipe, a GGUF import or a new encoding changes the weights, and a few prompts that still read well do not say by how much. `--kld-record` and `--kld-ref` give a number: the KL divergence, over every position of a fixed corpus, between the reference model's next-token distribution and the converted model's. Each run is one prefill of the corpus and serves nothing; both run through the same engine, so the difference comes from the weights and the kernels their encoding selects.

```sh
# 1. The reference: the most faithful container you can make of the same weights, e.g. the
#    a bf16 checkpoint converted with no recipe (unmatched weights keep their encoding), or
#    for example a bf16 GGUF with a `* cast dtype=bf16` recipe. It is recorded once.
radiance --model ref-bf16.rad --kld-corpus corpus.jsonl --kld-record refdir/

# 2. Each candidate conversion is scored against it, with its own recipe's container.
radiance --model cand-i4.rad --kld-ref refdir/ --kld-out cand-i4.json
```

`corpus.jsonl` holds one JSON object a line: `{"prompt": "...", "score_from": 0, "source": "code"}`. Only `prompt` is required. The prompt is tokenised as the server tokenises a rendered template (control tokens parsed, nothing prepended). Positions before `score_from` are fed but not scored, for a prompt whose first part is a fixed template. `source` names the group a document belongs to in the report.

`refdir/` holds `kld.json` (written last, so an interrupted recording leaves a directory `--kld-ref` will not read), the corpus tokens, and the reference's log-probabilities at every scored position. The candidate scores the reference's tokens, not a re-tokenisation of the corpus, so the numbers measure the weights; check the tokenizer separately (for example `rad-tokcheck` against the model's Hugging Face `tokenizer.json`, above). `--kld-record` refuses a directory that already holds a recording.

The reference stores the whole vocabulary at f16, `n_vocab` x 2 bytes a position, so size the corpus to the disk (100 000 positions of a 248 320-token vocabulary are about 50 GB). `--kld-top N` records the sparse form instead: the N most likely tokens exactly and the mass of the rest. A candidate is then scored on the distributions coarsened to those N tokens and one tail bucket, which is a lower bound of the full KL and loses only what the reference spreads over its tail.

The report, on the log and as JSON in `--kld-out` (every position's numbers in `FILE.rows`):

```
kld: cand-i4.rad against ref-bf16.rad, 120000 positions over 240 documents
kld: KLD mean 0.012000  median 0.003000  p99 0.0900  p99.9 0.5000  p99.99 2.0000  max 6.0000
kld: top-1 agreement 94.000%   PPL 5.1000 vs reference 5.0000 (x1.0200)
kld:   code                      60000 pos  mean 0.01100  median 0.002500  p99 0.0800  p99.9 0.4000  top-1 95.00%
```

(The numbers above only show the layout.) Read the tail as well as the mean: a small mean can hide confidently wrong positions, which is why p99.9, p99.99 and the maximum are printed. Give different kinds of text different `source` values and compare the lines; a conversion that damages code or non-English text shows there first. `--kld-lora NAME` scores a runtime adapter named by `--lora` through the same steps.

`--kld-record` and `--kld-ref` exclude each other; `--kld-corpus` belongs to `--kld-record` alone. With `--calib-dir`, a `--kld-record` run also records the calibration statistics over the same corpus (see [`docs/IQR.md`](IQR.md)).

`--kld-progress FILE` (a `--kld-ref` run) starts `FILE` anew and writes one JSON line to it as each document's last position is scored (`doc`, `source`, `row0`, `rows`, `kl_sum`, `top1`, `kl_off`, `t`) and the document's per-position KL (f32) to `FILE.kl`, in the order documents finish, so a watcher can stop a run early. The report and `FILE.rows` are unchanged.
