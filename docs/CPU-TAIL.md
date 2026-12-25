# CPU tail: host-pool experts computed on the CPU at decode

`RADIANCE_CPU_TAIL=1` turns it on. Without that variable nothing changes: no state is opened, no
kernel is issued and the MoE block takes its usual path. It is also off under `--deterministic`.

## What it does

With `placement: expert_tiered`, the routed experts that do not fit in VRAM sit in pinned host
memory (`host-pool-mib`), and at decode the grouped GEMMs read them zero-copy over the card's link.
The CPU tail moves that work to the CPU for small passes (16 tokens or fewer, which covers decode,
verify and draft passes). The CPU reads the same bytes from its own DRAM while the card computes
the experts that live in VRAM.

It serves one layer form: MoeQ (`arch/common/rad_block_moe_q.h`) with int8 rotated experts read at
`i8a8h` for both projections, two parity classes, no protected experts, no trellis gate_up and a
gather that does not read the scatter's inverse. Every other layer and model is untouched. Recipes
that produce the form use `rtn codes=i8 group=128 scale=bf16 transform=fwht128` for the routed
experts, as `data/recipes/q36-35b-a3b-iq8r.recipe` does.

Per routed layer and rank (`core/runtime/cputail.h`):

1. `Ctx::ct_post` brings the layer's weight tables up to the mover's residency (a table is
   otherwise refreshed only at its GEMM's issue, which comes after the post). On a recorded pass
   that is a host step (`kTapeCtTable`) that runs again at every play.
2. The post kernel (one block, after the scatter and the routed input's quantiser) checks every
   routed expert's four table entries. When all four point into the host pool, the expert is a CPU
   job: the kernel rewrites `sorted` and `eoff` in place so its run is empty and its rows sit past
   the live count, and writes a mailbox in pinned memory (the jobs' weight pointers, their rows'
   slots and the pass's int8 activation rows). The mailbox number comes from a device counter, so
   the kernel's arguments are the same at every play and it records into a pass tape like any
   other dispatch.
3. The card's grouped GEMMs see only the VRAM experts' runs.
4. A pool of worker threads per rank (7 by default, pinned as described under "Placement" below,
   or to one core type on a hybrid Intel host) waits on the mailbox and computes gate_up,
   silu x up, FWHT128, the int8 quantiser and down with AVX-512 VNNI, 256-bit AVX-VNNI or plain
   AVX2, writes
   bf16 rows to a pinned plane and then the done word.
5. The merge kernel (after the down GEMM) waits for the done word and copies the rows into `edn`.
   The gather downstream reads the permuted `sorted` and `edn` consistently.

A late CPU never gives wrong rows and never fails a request. The merge waits up to a watchdog
(`RADIANCE_CPU_TAIL_WATCHDOG_MS`, 2000 by default; a layer normally takes about 0.35 ms) and past
it the card recomputes the layer's CPU jobs from the mailbox with the same arithmetic. After
`RADIANCE_CPU_TAIL_MAX_TIMEOUTS` such events (3) the tail switches itself off for the rest of the
process, on every rank, and the engine keeps serving on the card alone. Each event is a WARN line
and the switch-off an ERR line.

A pass recorded before a layer's tables exist (the first sighting of a decode pass, where the
tables are made by the GEMMs' first issue later in the same pass) leaves that layer on the card,
so the recording would not match the next issue, which posts. Such a recording is dropped and the
pass is recorded at its next sighting; without that the first audit fails ("issued differently
from its recording") and stops the engine.

## Knobs

| variable | default | effect |
|---|---|---|
| `RADIANCE_CPU_TAIL` | off | 1 turns the tail on |
| `RADIANCE_CPU_TAIL_THREADS` | 7 | workers per rank |
| `RADIANCE_CPU_TAIL_CPU0` | the card's node, see Placement | first CPU to pin to; rank r takes `CPU0 + r * threads` on |
| `RADIANCE_CPU_TAIL_MAX` | all | CPU jobs a layer at most; the rest stay on the card |
| `RADIANCE_CPU_TAIL_CHECK` | off | the card computes the tail experts too and the merge compares by value |
| `RADIANCE_CPU_TAIL_WATCHDOG_MS` | 2000 | merge wait before the card recomputes |
| `RADIANCE_CPU_TAIL_MAX_TIMEOUTS` | 3 | events before the tail switches off |
| `RADIANCE_CPU_TAIL_IDLE_MS` | 50 | idle time before the workers sleep |
| `RADIANCE_CPU_TAIL_TEST_STALL` / `_AFTER` | off | stalls rank 0's workers 2.5 s once at that layer, to prove the watchdog path |

Requirements: an x86 host with AVX-512 F, BW and VNNI, or else AVX2, FMA and AVX-VNNI (the
256-bit VEX form: Intel Alder Lake and later client parts), or else plain AVX2 and FMA (Xeons
before Cascade Lake, AMD Zen 1 to 3). The best of the three is picked at startup, and without
AVX2 and FMA the tail logs one line and stays off. The plain AVX2 level widens both int8 operands
to 16 bits and multiplies pairwise, so it is exact over the full [-128, 127] range; it does more
work per byte than the VNNI levels, but the weights still come from DRAM. `RADIANCE_CPU_TAIL_ISA`
picks a level: `avx512`, `avx2` (the AVX-VNNI level) or `avx2-plain`; the host must have it, else
the tail stays off and the log says so. Any other value is logged and means the best level. So an AVX-512 host can test the 256-bit paths. On a hybrid Intel host the workers are pinned in order to
the E-cores (`/sys/devices/cpu_atom/cpus`), or to the P-cores with `RADIANCE_CPU_TAIL_CORES=p`;
`RADIANCE_CPU_TAIL_CPU0` still overrides both. Where MWAITX is missing, the workers nap with
UMONITOR/UMWAIT (WAITPKG) instead. The other requirements: a card that addresses the host pool at
its host address, and a layer of at most 2560 x 512 per rank (the merge's on-card fallback tile,
50.9 kB of LDS); larger layers stay on the card. A 35B-A3B (2048 x 512) is within it at `--tp 1`,
Flash-Next (2560 x 640) at `--tp 2` (384 a rank) but not at `--tp 1`. A layer the tail does not
serve says why, once a rank and reason, e.g. `rank 0: cpu tail: layer 0 stays on the card: wmax
640 > kCtFbFf 512, ...`; so does a bound layer whose experts' weights the CPU cannot read
(`layer N binds, but K of M experts stay on the card: ...`). A layer where that is every expert is
not posted at all (`layer N stays on the card: none of its M experts can be served: ...`), so it
keeps the routed GEMM it has with the tail off. A weight held in two weight tables (the fused
gate_up op `moe_gemm_q_gated` is declared beside the plain one, so every expert's gate_up weights
are) is read through the table made first, the one the plain form uses on a pass the tail posts; a
weight in more than two tables stays on the card.

## Placement

Unless `RADIANCE_CPU_TAIL_CPU0` is set, each rank's workers are placed from the host's topology.
The engine reads the NUMA node of the rank's card from sysfs (`/sys/bus/pci/devices/<address>/numa_node`)
and takes the CPUs that node holds and that the process may run on (the affinity mask, so a
container's `--cpuset-cpus` is respected). It uses one thread per physical core before any SMT
sibling, leaves the first core of that set to the engine's own threads when the node has more cores
than the pool needs, and gives each rank on the same node its own slice. If the card's node is
unknown, or none of its CPUs is allowed, the workers go on the allowed CPUs instead and the log says
so ("card node unknown" or "remote"). A worker that cannot be pinned logs a warning and runs
wherever the process may. With `RADIANCE_CPU_TAIL_CPU0` the rank takes the stated CPUs as before.
At startup each rank logs one line: `cpu tail: workers on CPUs ... (node 0 of the card)`.

## Measured

2x R9700 (gfx1201, PCIe 5.0 x8 each), Ryzen 9 9950X, DDR5-4800. Qwen3.8-Flash-Next (qwen4exp, 48
layers x 512 routed experts, top-10) with every routed expert int8 rotated, `--tp 2`,
`expert_tiered` with a 76 GiB host pool (about 38 GiB of experts a rank on the host), one sequence,
MTP drafting on. Single-stream decode on real prompts, a fresh boot per arm, three boots of three
runs each:

| arm | tok/s, 9 runs | mean | 29K context | 92K context |
|---|---|---|---|---|
| off | 70.1 - 108.9 | 99.9 | 87.5 | 86.4 |
| on, 7 threads a rank | 116.4 - 133.4 | 125.1 | 101.8 | 101.9 |

Every on run is above every off run. Prefill and TTFT are unchanged. With the tail on, each rank's
workers took about 3.5 experts a layer at about 350 us a layer and about 25 GB/s a rank, close to
the 59 GB/s a 16-thread DRAM read reaches on that host. 8 threads a rank (taking the cores the
engine's own threads use) was slower, and capping the jobs per layer (`RADIANCE_CPU_TAIL_MAX` 2 to
4) did not beat all of them on the CPU.

Correctness: in CHECK mode, about 208k rows against the card's own rows gave rel L2 2.4e-4 to
2.6e-4 and max abs 2e-3 to 4e-3, with no merge timeouts. Greedy output is not bit-identical to the
card's: it matches or diverges at near-ties, and it can vary between boots, because which experts
are host-resident (and so which path computes them) follows the heat engine.

When it helps: the win comes from the card's zero-copy reads of scattered 2.5 MB expert slices
running below what the CPU gets from its own DRAM. On a host whose links are fast relative to its
DRAM, or whose CPU is busy with other work, it can lose; measure with fresh boots per arm before
leaving it on.
