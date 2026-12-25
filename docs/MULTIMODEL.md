# Multi-Model Serving (Fleet)

Radiance serves multiple models from one process behind one port (`radiance --config radiance.yaml`). Models are loaded on demand, parked or unloaded when cards are needed by another model, and isolated so a fault in one model does not kill the server.

---

## Architecture

- **One front, one engine per resident model:** The HTTP front accepts requests, routes them by `model` (or its `aliases`, or a pool's virtual id), and hands them to the model's `Engine`.
- **Card ledger (fixed vs. flex memory):**
  - *Fixed* memory is a model's weights, activations and minimum KV floor.
  - *Flex* memory is extra KV cache beyond the floor; the fleet shrinks flex pools before evicting another resident model, allowing multiple smaller models to share a card simultaneously.
  - A model no other model can share its cards with (every model that may be placed on them is an `exclusive` partner, or none may) loads with the memory it would take alone, as far as the cards have room (not on an integrated GPU); others load with their fixed memory and flex floors and grow from there.
- **Parking & eviction:** When a requested model needs VRAM held by an idle model, the fleet either **parks** the idle model (moving weights to host RAM or `memory.disk-tier` for fast restore) or **unloads** it.
- **Fault isolation:** If a worker faults during load or serving, it is marked failed and unloaded while other models continue serving. A request for a model whose load failed is refused with the failure's kind as the error's `code`: `insufficient_memory`, `load_timeout` or `load_failed` as a 503 with `Retry-After`, since asking again may succeed; `weights_unavailable` or `unsupported` as a 500, since it will not until the operator acts. A request whose wait (the load timeout) outlasts an `insufficient_memory` failure's retry window waits it out and asks for the load again rather than being refused. `GET /admin/fleet` shows the same code as the model's `error_code`.
- **Hot reload:** Send `SIGHUP` or `POST /admin/reload` to re-read `radiance.yaml` (adding/removing models and updating fleet parameters without restarting the front).

---

## Configuration (`radiance.yaml`)

```yaml
server:
  host: 0.0.0.0
  port: 8000
  api-key-env: RADIANCE_API_KEY

cards: all                # or [0, 1]

memory:
  gpu-headroom-mib: 96
  host-mib: 49152
  disk-tier: /var/lib/radiance/tier
  queue-reserve: 8        # keep >= 8 on fleets that park models

scheduler:
  load-timeout: 300s
  drain-timeout: 30s
  swap-hold: 60s          # keep a busy model resident at least 60s before swapping
  max-in-flight: 32       # global concurrent request cap (1..4096; omit for unlimited)
  warm-up: true

defaults:
  kv-cache-dtype: i8
  ttl: 15m                # unload/park after 15m idle

models:
  qwen-27b:
    model: /models/qwen3.8-27b-iq8r-dflash.rad
    aliases: ["default", "chat"]
    tp: 2
    priority: 10
    pin: false            # true = never evict
    park: ram             # ram | disk | unload
    flex: true            # allow KV pool to flex when sharing cards
    max-num-seqs: 16
    max-model-len: 131072
    metadata:             # your own notes, on the model's card as-is
      display_name: Qwen 3.8 27B
      tags: [chat, coding]
    plugin-options:       # settings plugins declare (docs/GUIDE.md); over a top-level plugin-options
      exl3i: { int8-verify: "on" }

  minicpm:
    model: /models/minicpm5-2b-iq8r.rad
    tp: 1
    cards: [0]            # restrict to specific card(s)
    pin: true

  summarize:                   # not a model: a virtual id that routes to pool
    pool: [qwen-27b, minicpm]  # prefers warm member, else in order
    aliases: [assist]

  klein:                       # one model in two placements, chosen per request
    pool: [klein-fast, klein-1card]
    pool-spill: 2              # a member holding 2 requests sends new ones on (default 0: never)

groups:
  pair:
    together: [qwen-27b, minicpm]     # load and park together
  heavy:
    exclusive: [qwen-27b, video-gen]  # never resident at the same time
```

An optional `capabilities:` mapping on a model supplies static fields to `/v1/models` and `/v1/models/{id}` before the model has opened. Use the same capability names as a loaded card, for example `capabilities: {video_generation: true, video_fps_num: 24, video_fps_den: 1}`. Omit limits you cannot verify. Once the model opens, the server's capabilities take precedence and stay available after parking or unloading. Reading a card never loads the model.

With `server.capabilities-cache: FILE`, each model's capabilities from its last open are written to that file and describe its cold card after a restart, below a declared `capabilities:` mapping. An entry is used only while the engine's version and the model's configuration, cards and file size and modification time are unchanged, so a model needs one load after it is added or changed, or after an upgrade. Put the file on storage that outlives the process.

A generator that is not open answers `GET /v1/loras` from its configuration without loading: the `.safetensors` files under its `lora-dir` and the adapters `lora:` names. It counts as a generator once its capabilities are known, declared or from an earlier open; adapters loaded or unloaded at runtime show once it opens. A generator with adapters states `loras: true` on its card, with `max_loras`, the adapter combinations it holds at once, and `max_lora_rank`, the rank each is sized for (a combination above it is truncated). Each adapter in `GET /v1/loras` states its `rank`, the largest among its modules, read from the file's tensor shapes, and its `sha256`, the lowercase hex SHA-256 of the file as stored (the hash image sites such as Civitai match a picture's adapters by). A file is hashed by a background thread the first time a listing finds it new or changed, so `sha256` is missing from the listings before that finishes; the hash is kept while the file's size and modification time stay the same.

A chat model that is not open answers its token counts (`/v1/chat/completions/input_tokens`, `/v1/responses/input_tokens`, `/v1/messages/count_tokens`) from its tokenizer and chat template without loading, under its configured template options, and the count is the loaded model's. It needs `chat: true` among its known capabilities, declared or from an earlier open. A request the tokenizer alone cannot count (images, audio, files, logprobs, control vectors), or a model without a chat template, loads the model as before, and so does a virtual id. The few models asked last keep their tokenizers in memory, read again once the configuration or file changes.

A `<stem>.metadata.json` beside an adapter's `<stem>.safetensors`, the file ComfyUI-Lora-Manager keeps, appears untouched as that adapter's `metadata` in `GET /v1/loras`, open or not, for example `{"id": "style/ink", "object": "lora", "metadata": {...}}`. Radiance does not read its keys. The file is read on each listing; one that is missing, over 1 MiB or not a JSON object leaves `metadata` out, and the last two are logged.

### Key Fleet Features

- **Per-Model Preload (`preload: auto | true | false`):** Controls whether a model loads before the listener opens and is required for `/health` (also accepted under `defaults:`). `auto` (the default) preloads pinned models and the sole model of a one-model file; `true` always preloads; `false` defers loading until the first request names the model (keeping `/health` at 200 while cold or idle-evicted, useful with `ttl:` + `park: unload` on single-model desktops).
- **Virtual Pool IDs (`pool:`):** A `models:` entry that lists `pool: [id, id]` and names no `model:` file is a virtual id: a request naming it rides whichever member is resident — joining a load in flight, or loading the list's first member when none is — so a consumer that does not care which member answers never starts a swap. Members keep their own names; the scheduler never loads or parks the virtual id.
- **Balanced Pools (`balance: true`):** Beside `pool:`, `balance: true` lets the resident members share a virtual id's requests: each goes to the member with the fewest requests in flight (dashboard reads and probes are not load), the earlier listed on a tie, so an idle pool still answers from its first member. It suits copies of one model on different cards; a member that is not resident is not loaded to share the load. Without it (the default), the earliest resident member in the list answers every request. `/admin/reload` applies a change.
  ```yaml
  models:
    embed-gpu0: {model: /models/embed-1b, cards: [0]}
    embed-gpu1: {model: /models/embed-1b, cards: [1]}
    embed:      {pool: [embed-gpu0, embed-gpu1], balance: true}
  ```
- **Swap Hold (`scheduler.swap-hold`):** Prevents thrashing under mixed traffic by holding a model resident for at least `swap-hold` after serving a request before evicting it for another model.
- **Live Concurrency Caps (`max-in-flight`):** Set globally under `scheduler.max-in-flight` (`1..4096`; omit for unlimited), or updated live at runtime via `POST /admin/max-in-flight` (global; `0` clears the cap) and `POST /admin/models/:name/max-in-flight` (per-model).
- **Flex KV & Expert Pools (`flex:`):** Models can share spare VRAM on a card instead of forcing eviction whenever their fixed floors fit (`gpu-headroom-mib` respected). `flex: true` (default) enables flexing; `flex: false` disables it (the model keeps only its floor). For fine-grained bounds, pass a mapping under a model (or `defaults:`):
  ```yaml
  flex:
    kv:
      min-tokens: 16384    # floor: fleet never shrinks KV below this
      max-tokens: 131072   # ceiling: cap when expanding into free VRAM
      weight: 1.0          # relative share (> 0) among co-resident flexing models
    experts:
      min-mib: 4096        # per-card VRAM floor for expert_tiered experts
      max-mib: 16384       # per-card VRAM ceiling for expert_tiered experts
  ```
  When spare VRAM is available on a card, resident models grow their flex KV and `expert_tiered` expert slabs up to their ceilings (`max-tokens` / `max-mib`). When another model needs room to load or a higher-priority model claims memory, the fleet shrinks flex pools back toward their floors (`min-tokens` / `min-mib`) before parking or unloading any resident model.
  Expert slabs grow by up to 1 GiB per card at a time. If less fits, they can use smaller 128 MiB increments, rounded to the device allocation granularity. All ranks grow together, so the card with the least room after headroom and safety reserves limits the increase. No configuration change is needed.
- **Parked Weights in Host Memory (`park: {weights: container | ram}`):** A park leaves a model's weights that its container can rebuild with no copy (`container`, the default): the park is near-instant, and the restore reads them from the container again and lays them out, at the drive's speed. With `weights: ram` the park copies them to host memory instead, while the host budget has room after the park's other copies (less 2 GiB of slack), and the restore copies them back over the link with no read of the drive. The copy is kept while the model serves, so later parks are a swap of mappings, and like any copy with another copy it is given up when host room is wanted, the weights falling back to the container. Suits hosts with RAM to spare that swap two models on the same cards.
- **Model Metadata (`metadata:`):** A mapping of your own keys on a model or virtual id, with any YAML values (scalars, lists, mappings). Its `/v1/models` cards, and its aliases' cards, carry it as a top-level `metadata` object, cold, parked or resident alike, so a client can keep display names and hints in the fleet file. Radiance never reads it, a change applies on reload without touching the engine, and it cannot be a default.
- **Request Defaults (`request-defaults:`):** Image and video request fields a request naming a model or virtual id gets when it leaves them out or sends null: `num_inference_steps`, `guidance_scale`, `size` (`WxH`), `loras` (a list of `{name, weight}`), `rebalance`, `latent_upscale` and `upscale_refine_steps`. A field the request names wins, in any of its spellings (`width` and `height`, `true_cfg_scale`, a video's `target`, `<lora:...>` tags); `loras: []` asks for no adapters. An edit keeps its picture's size, refine steps apply only to an upscaled video, and a field the endpoint does not take is not added; the model still checks each value. A virtual id's defaults lie over its member's, so a virtual id over one model is a variant of it that loads nothing more. Cards show the defaults as `request_defaults`, and the capabilities they change (`image_default_steps`, `image_default_size`, `image_default_guidance`, `image_negative_prompt`, `video_default_steps`, `video_default_size`, `video_upscale_refine_steps`) follow them. Two more keys change only the card: `recommended_steps` and `recommended_guidance`, each `[lowest, highest]`, replace the ranges the model's plugin recommends (`image_recommended_steps`, `image_recommended_guidance` and the `video_` pair), for a fine-tune trained to other settings than its base. Keys are checked when the file loads, and `/admin/reload` applies a change without touching the engine; they cannot be a default.
  ```yaml
  models:
    qwen-image:
      model: /models/qwen-image.rad
      request-defaults: {num_inference_steps: 30, guidance_scale: 4, size: 1328x1328}
    qwen-image-fast:                   # the same resident model, with a step-distilled adapter
      pool: [qwen-image]
      request-defaults:
        loras: [{name: distill-8step, weight: 1}]
        num_inference_steps: 8
        guidance_scale: 1
        recommended_steps: [6, 8]
        recommended_guidance: [1, 1]
  ```

### Pool Routing

A request naming a virtual id reaches a member by these rules, in order:

1. **Fit:** only members whose card would accept the request are considered: the output size against `image_max_output_pixels`, `n` against `image_max_batch`, pictures against `image_edit` and `image_max_ref_images`, adapters against `loras`, and a video's `seconds` against `video_max_frames`. A limit the card does not state, or a member never loaded, accepts. When no member fits, a request the pool's card refuses is refused with the pool's limit; otherwise all are considered and the chosen one refuses it as it would by its own name.
2. **Priority:** a request with a negative `priority` rides the first resident member, else one loading, else the first member, and never spills.
3. **Placement:** a resident member answers, the first listed winning among several. When none is resident or loading, the first member that fits beside busy work loads rather than simply the first: its load's own plan, with every busy model, pin, swap-hold, higher priority and busy `exclusive` partner kept in place (idle models may still give way). When none fits that way, the first member loads.
4. **Spill (`pool-spill: N`, default 0: off):** when the resident member holds N or more requests, in flight or queued, new ones go to another member that is resident below N, loading, or fits beside busy work as in rule 3. Requests already on a member stay there, and new ones return to the first member once it is below N.

Once a waiting request's member is chosen it moves only to a member that opens or starts loading first. Naming a member directly still forces it. The virtual id's card in `GET /v1/models` lists the members as `pool` and names the member a request would reach now as `routes_to`; its capabilities are that member's, with the limits rule 1 reads, and `max_loras` and `max_lora_rank`, widened to the widest any member's known card states; a response names the member that served it in `model`. A pool of one model's `tp: 2` and `tp: 1` entries (`klein` above) serves it across both cards when they are free and on one card when the other is busy.

---

## Fleet Admin API

All fleet admin endpoints require loopback access or a valid API key. The per-model commands name real models — a virtual id is refused with its member list:

| Method & Path | Action |
|---|---|
| `GET /admin/fleet` | Inspect fleet state, resident/parked models, card ledger and queue depths |
| `POST /admin/reload` | Hot-reload `radiance.yaml` (same as `SIGHUP`) |
| `POST /admin/reload/check` | Validate a candidate `radiance.yaml`, sent as the request body, with reload's checks against the running fleet; writes nothing and changes nothing. `200 {"models": [ids], "virtual": [names]}`, or `400` with the reason reload would refuse it. Like `--check`, it does not open model files |
| `POST /admin/max-in-flight` | Set live global concurrency cap (`{"max_in_flight": N}`, `0` clears) |
| `POST /admin/prefix-cache/save` | Dump resident prefix cache and checkpoints to disk on demand |
| `POST /admin/models/:name/load` | Explicitly load a model and wait for it (`?wait=0`: `202` at once). If the client disconnects while it waits and nothing else waits for the model, the load or restore stops as an unload would stop it, unless a request has arrived by then: a model not yet in stays cold (or parked), and a load not yet started is dropped. A load cancelled by an unload answers `409` |
| `POST /admin/models/:name/park` | Park a resident model |
| `POST /admin/models/:name/unload` | Unload a model and free its resources. While it loads or restores, cancel that: it stops at its next safe point, when it next waits for VRAM or host memory, and the model is unloaded. A start already past its waits (reading weights) runs to its end first, which can take minutes, and what it built is then unloaded. Answers `200` once stopped, or `202` while still stopping after `drain-timeout` plus two minutes. A load not yet started is dropped. Requests waiting for the model ask for it again, as after any unload |
| `POST /admin/models/:name/pin` | Pin a model so the scheduler never evicts it |
| `POST /admin/models/:name/unpin` | Remove pin |
| `POST /admin/models/:name/max-in-flight` | Set live concurrency cap (`{"max_in_flight": N}`) |

While a model loads, its `/admin/fleet` row and its card in `GET /v1/models` carry `load_progress`, for example `{"phase": "reading", "read_bytes": 21474836480, "total_bytes": 53687091200}`. `phase` is `preparing` (devices, kernels and the plan, before any weight is read), `reading` (its weights, from the container or a checkpoint) or `starting` (its cache and contexts, until it serves). `read_bytes` and `total_bytes` appear once the read is planned and stand still outside `reading`; from a checkpoint they count what is handed to the workers that read it, up to 4 GiB ahead of them. A model that is not loading has no `load_progress`.

---

## Idle VRAM

For an on-demand server, set `preload: false` on unpinned models and `scheduler.warm-up: false`.
A full unload releases Radiance's queues on an empty card. Use `park: unload` with `ttl` if
you want this after an idle timeout; a parked model keeps resources for its return.

ROCm can still keep a utility queue and some VRAM until process exit.

The dashboard's **Model VRAM** counts model allocations only. **Radiance total** (the
dashed line) is this server's GPU allocation, including open queues, runtime and buffers.
Queue sizes are estimates; the runtime figure is what remains of the process total after
models and queues. **Other apps & driver** is the rest of the card's usage. The counters
can briefly disagree during loads and unloads. Without process accounting, the dashboard
labels the remainder **Unattributed**.

In `/admin/fleet`, each card reports `used_bytes` (card-wide) and `process_bytes` (this
server) when the driver provides them. Linux KFD uses host process IDs, so a server in a
private PID namespace omits `process_bytes`. `free_bytes` remains the allocation budget
on active cards, which can differ from physical free memory.

## Current Limitations

- A model's `tp` and `cards` assignment is fixed per YAML entry (a `tp: 2` entry will not dynamically shrink to `tp: 1` when one card is busy).
- Changing `server.host`, `server.port`, `cards`, `memory.host-floor-mib` or `memory.queue-reserve` requires a process restart; `POST /admin/reload` updates `models:`, `defaults:`, `groups:` and tunable `scheduler:` keys.
- In-flight requests are drained up to `scheduler.drain-timeout` before a model is evicted or unloaded.
