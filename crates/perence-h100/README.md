# Qwen4 on one H100 SXM or H20-3e

[H20 branch guide and revision map](../../docs/H20.md)

For H20 rollout, telemetry, limits and shutdown, see the
[serving guide](../../deploy/h20/README.md). For isolated HTTP load tests,
latency analysis, Prometheus reconciliation and soak tests, see the
[validation guide](../../scripts/h20/README.md).
The [H20-3e FP8 comparison](../../scripts/h20/results/official-fp8-high-concurrency/README.md)
covers throughput, first-token and completion latency, numerical checks
and the commands for reproducing the four paired runs.

## Official Qwen4-35B-A3B-FP8 on H20-3e

The Hopper backend also supports a single H20-3e with 78 SMs. For the official
128 × 128 block-scaled FP8 checkpoint, the routed experts keep their FP8
weights and FP32 scales. The attention projections, GDN projections, shared
expert, vision encoder and LM head keep their original BF16 weights.

Build on Linux with a CUDA toolkit targeting SM 90a. Set `MODEL` to the indexed
checkpoint directory containing the shards, configuration and tokenizer.
A separate compatible tokenizer directory can follow the model path.

```sh
export CUDA_HOME=/usr/local/cuda
export RUSTFLAGS="-C target-cpu=native"
cargo build --release --locked -p perence-h100 --features hopper --bin perence-h100
PERENCE_MOE_SCHEDULE=down target/release/perence-h100 "$MODEL" \
  --direct-safetensors --host 127.0.0.1 --port 8000 \
  --prefixes 0 --draft 0 --kv-dtype bf16
```

The direct loader reads into pinned buffers and writes each tensor to its final
GPU offset. The host maps the FP8 PLE lookup table in 128 segments. Keep the
checkpoint immutable for the entire lifetime of the server. Validate the
checkpoint during distribution. The direct loader checks layout, scale values
and file metadata, and skips the full payload checksum.

* Leave `PERENCE_WARM_PLE` unset for on-demand paging. On Linux the direct loader samples interior pages of the PLE segments. If a sample is missing it requests random-access paging and prefetches the pages needed by each batch of hashed rows.
* On H20-3e, the lazy loader can also populate page tables for cached pages in files owned by the service user. One worker overlaps this with weight upload when more than 14 CPUs are available and at least one sampled page is resident. The worker stops at the end of upload. See `ple_resident_pages` in the log. File-backed RSS can increase by up to about 19 GiB. This does not pin the pages. Set `PERENCE_RESIDENT_PLE=0` to skip the worker.
* The prefetcher tracks hints in a shared bitmap (about 610 KiB with 4 KiB pages). After 60 seconds, the next model step with no outstanding hint task clears the bitmap. A skipped or unsuccessful hint always falls back to the normal mapped read.
* When the direct loader detects cold pages and enables page hints, a busy automatic H20 scheduler can also advise pages for up to 2,048 upcoming text rows. Each fresh prompt has at most 1,024 tokens. This requires at least 24 active requests and 1,024 prompt rows in the current step. During a draft pass for 24–64 sequences, the helper can advise pages for their known anchor tokens when idle, leaving any staged prompt indices intact. It never guesses draft tokens. Both kinds of early advice require at least three PLE participants. The task owns indices and read-only mapping references only. No extra work queues up behind a busy helper. Use `PERENCE_PLE_AHEAD=0` to keep just the current batch's hints.
* On x86-64 hosts with AVX-512 VBMI and BW, vectorized FP8 PLE lookup uses the same 256 BF16 bit patterns as the scalar path. Start with `PERENCE_PLE_VECTOR=0` to force the scalar path. Other CPUs and BF16 tables keep their original paths.
* For official FP8 PLE on H20-3e, each device reuses up to seven helper threads for gathers of at least 256 rows. With cold page hints enabled, gathers of 24–256 rows use four-row jobs so multiple helpers can cover page faults even during decoding. Smaller batches stay inline. The inference thread participates and polls cancellation. `PERENCE_PLE_WORKERS=1` runs inline, `2` through `8` include the caller, and `0` restores per-call threads. The default is `8`. This does not preload or lock any pages.
* Use `PERENCE_COLD_PLE=random` to disable targeted hints while retaining random access advice. Use `PERENCE_COLD_PLE=0` to skip both. These options apply to lazy direct loading. Check the server log for `ple_cold=true` to confirm that the cold path ran.
* For a user-owned checkpoint, `PERENCE_WARM_PLE=1` preloads about 19 GiB of PLE pages before serving. This can extend startup when the files are cold.
* Omit `--direct-safetensors` to pack and reuse an official-precision H8 image. Use this mode for persistent session restore. The cache needs about 55 GiB of additional space.
* Packed official H8 images contain only the target. Use direct loading for the official target with a separate DFlash2 checkpoint.

### Speculative decoding with the official FP8 target

Set `DRAFT` to the matching Qwen4-35B-A3B-DFlash2 directory with `config.json`
and a single BF16 `model.safetensors`. The direct loader validates the draft
configuration, layer taps and tensor layout before uploading the draft alongside
the target. The two models share the target's BF16 output head.

```sh
PERENCE_MOE_SCHEDULE=down target/release/perence-h100 "$MODEL" \
  --direct-safetensors --host 127.0.0.1 --port 8000 \
  --draft-model "$DRAFT" --draft 3 --shortlist 0 --prefixes 0 --kv-dtype bf16
```

Use an explicit draft length from 1 through 7 with the full vocabulary
(`--shortlist 0`). Omit `--draft-model` and use `--draft 0` for target-only
decoding. Direct loading does not use an H8 cache or support session restore.

The optimized path is selected automatically for the official block-scaled
target on a 78-SM H20-3e. At concurrency one, a draft length of 3 gives four
target rows including the anchor. Short BF16 attention, joined projections
and the four-row MoE path retain eight routed experts and a BF16 shared
expert. CUDA graphs use stable, engine-owned staging for greedy requests.
GDN/QSA input projections and both full-vocabulary heads use a 16-column
BF16 MMA for 5–8 rows. For 9–16 and 17–32 rows, one warp group computes
64 output columns over a tile of 16 or 32 input rows. All three kernels
keep the original eight FP32 partials, reduction order and BF16 rounding.
Eight requests with three proposals each give 32 target rows and 24 draft
head rows. With speculation disabled the same batch has eight rows.
At 33–256 rows, greedy target selection and full-vocabulary draft
selection round each FP32 score to BF16 while reading it. This saves a
second write and read of the score matrix. Requests for logits still
materialize the rounded scores. Both BF16 and FP8 E4M3 KV are supported.

With `PERENCE_MOE_SCHEDULE=down` (the default for official weights)
and cuBLAS 130101 on H20-3e, batches above 32 rows run the shared BF16
expert on a second CUDA stream. Its cuBLAS handle owns a separate 32 MiB
workspace. At 40–256 rows the router and Top-8 run before starting the
shared projection. This reduces contention on compact grids and leaves
grouping and both routed projections to overlap the shared work. At other
sizes above 32 rows both streams can start together.
The main stream rounds router scores to BF16 before Top-8,
breaking ties by lower expert ID. It reuses the same BF16 activations for
the shared gate and 128-column FP8 input packing. The eight routed experts
keep their original sorting, FP32 scales and reduction order. For
the packed MLP path above 1,024 rows, the HC output needs only the
packed BF16 copy. Other HC consumers still receive their FP32 copy.

Above 192 rows, the routed Down kernel stores its BF16-rounded values
as BF16 pairs. The two shared projections accumulate in FP32 and store
BF16 at their original rounding boundaries. The shared Down output sits
after the eight routed outputs. The streams join before the FP32 sum,
which expands the pairs in Top-8 order and combines the shared term
last. This also works when reduction is deferred to the next layer's HC
normalization.

Starting at 512 rows, the routed SwiGLU also stores BF16 pairs before
the Down input is quantized. Adjacent columns are exchanged within each
warp before masking the tail. Each FP8 activation group still measures
the maximum over 128 channels and uses an FP32 scale. Use
`PERENCE_H20_SHARED_BATCH=0` to restore the serial large-batch path.

The split output projection and BF16 packed prompt projections require
cuBLAS version `130101` to preserve the validated reduction order. They
cover single prompts of 256–1,024 rows in multiples of 16, uniform packs
up to 2,048 prompt rows and eligible three- or four-prompt bursts up to
4,096 rows. With a short attention window, adjacent queries can reuse the
same dequantized KV tile within a prompt. The verifier prefix retains its
own reduction order. Ragged packs and unsupported shapes use the existing
fallbacks.

With the same cuBLAS version, a pure decode step of 33–256 rows can
reuse the mix's packed input for QKV and keep the output projection in
BF16 through the residual addition. This covers one row per request in
ordinary decode and two to four rows in DFlash2 verification. The QKV
scratch occupies the auxiliary buffer before the state update. GDN state
and residual arithmetic stay in FP32. No new device buffer is allocated.

For the official target on H20-3e, packed prompts totaling 1,024–1,088
or 2,048–2,304 rows (including verification) use fixed cuBLASLt tiles
for the combined GDN QKV/Z, QSA input and 4,096-wide output projections.
At 3,072–3,328 or 4,096–4,352 rows, fixed tiles cover only the GDN and
QSA input projections.
Each plan uses BF16 inputs, FP32 accumulation with no split K, and one BF16
store. The engine caches one plan per projection shape and reuses the
existing scratch space. Unsupported cuBLASLt versions or configurations
fall back to the original GEMM. No online autotuning is required.

On H20-3e both FP8 formats can use the automatic prefill scheduler,
including a window of up to 2,048 prompt rows after reserving verifier
space. Short prompts retain the smaller scheduling window. A visual
prompt with exclusive encoder input can advance by up to 1,024 rows
in a mixed step. Compare with `--legacy-scheduler` for a rollback.
An explicit `--active-chunk` also disables automatic H20 scheduling.

For official weights with DFlash2 on H20-3e with cuBLAS 130101, at least
24 active requests can trigger earlier prefill. The pending queue must consist
entirely of fresh text generations of one length, 528–1,024 rows in
multiples of 16, with no interior cache cut. The scheduler reserves
verifier rows first and keeps the 2,048-row prompt window. A full pack
runs immediately. An incomplete pack may wait for at most 40 ms or
24 steps of decode progress, whichever comes first. Checks happen at
step boundaries, so a running step can cross the limit. With no decoder
active the scheduler dispatches available work immediately. With
`--draft 0`, decode and prefill run separately and there is no extra
delay to coalesce.

Use `PERENCE_H20_BURST=0` to restore the previous window and deferral
policy. The experimental `PERENCE_H20_BURST=1` expands the window in both
modes to four prompts at startup and three while decoding. When any
decoder has at most 12 tokens left, the expanded window admits at most
two prompts and can wait for up to 160 ms of decode progress with a
draft. The 24-step cap still applies. The PLE workers and shared
expert stream are independent of this setting.

Larger packs can delay the next streamed token. Compare TTFT, per-request
maximum inter-chunk gap and end-to-end latency under sustained traffic.
The expanded setting can change the HC reduction tree, greedy choices
and subsequent text. Use identical row and verifier layouts for bitwise
kernel comparisons. Validate on production prompts before opting in.

On the same automatic H20 path, reaching 24 active requests allows the
server to reuse GPU mappings until both the running and waiting queues
empty. This covers the first 64 recurrent and draft slots and the first
320 KV and index pages. Mappings are created on demand. Clearing data,
releasing logical pages and checking slot ownership still happen on each
release. During a busy wave more physical memory can remain mapped.
At idle, the server trims unused mappings above the existing cache floor
before waiting for new work. Active prefix snapshots remain valid. Use
`PERENCE_H20_REUSE=0` to restore immediate unmapping.

Set `PERENCE_H20_VERIFY=0` for diagnosis of architecture-specific paths
and resident PLE mapping while keeping the draft model enabled. Set
`PERENCE_RESIDENT_PLE=0` to disable just the PLE mapping worker.
`PERENCE_H20_VERIFY=0` also disables the new prompt policy, mapping
reuse and shared expert stream. The original H20 scheduler and the PLE
gather workers have their own controls.

Run the CUDA suite on an idle Hopper GPU from the repository root. Use a
fresh output directory and an existing row-scaled image for the vision and
upload tests. The production direct path needs no such image.

```sh
g++ -std=c++17 -Wall -Wextra -Werror -O2 crates/perence-h100/tests/verify_policy.cpp -o /tmp/perence-verify-policy
/tmp/perence-verify-policy
python3 crates/perence-a100/scripts/check_cuda.py "$OUT" --hopper --image "$ROW_H8"
```

## Row-scaled H8 with DFlash2

This engine runs Qwen4-35B-A3B and DFlash2 (a small model that drafts several tokens for Qwen4 to check) on a single H100 SXM or H20-3e. It uses FP8 (eight-bit floating point) for large matrix products and for the attention cache (the keys and values stored for previously read tokens). The router (which selects experts), normalization and recurrent state (the running memory of earlier tokens) keep higher precision.

## Build and pack

Run these commands from the repository root on Linux. Set `CUDA_HOME` if CUDA (NVIDIA's development toolkit) is installed outside `/usr/local/cuda`. The build targets `sm_90a` (Hopper instructions) and checks the compiled code for register spills (temporary values moved out of fast processor storage).

```sh
export RUSTFLAGS="-C target-cpu=native"
cargo build --release --locked -p perence-h100 --features hopper --bins
```

Use the original high-precision checkpoint (the model files before quantization) in `qwen/` and the matching draft in `dflash/`. The tested revisions were [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B/tree/c93e56b88723044caa5fb44d752795e41f7a0cc8) and [Qwen4-35B-A3B-Dflash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2/tree/162f0a55c9d0649a91eaf7d4514df15f6c5c95c8). Allow about 79 GB of additional disk space for `qwen.h8`, which includes a roughly 41 GB word lookup table that stays on the host.

```sh
target/release/h100-pack qwen dflash qwen.h8
target/release/h100-pack --verify qwen.h8
target/release/h100-pack --audit qwen dflash qwen.h8
```

The packer converts the large matrices directly from the source files and stores one scale per output row. Verification checks the packed file's integrity. The audit compares it with both source directories and reports how much rounding changed the weights.

## Run and check

```sh
target/release/perence-h100 qwen.h8 qwen --port 18000
```

The server listens on the local machine at `http://127.0.0.1:18000/v1/chat/completions` and identifies the model as `Qwen4-35B-A3B-FP8`. It accepts up to 64 active requests by default, sharing a pool of 1,048,576 token positions. Use `--kv-dtype bf16` to store attention history with BF16 (16-bit floating point), `--draft 0` for a comparison without drafting, or `--timings` for detailed measurements.

While the server is writing replies, it reads a long incoming prompt in small chunks to keep those replies moving. `--active-chunk 64` limits each shared step to 64 prompt tokens (pieces of text). In the mixed million-token test that helped existing requests finish sooner but more than doubled the time to the first event for new arrivals. The default keeps room for those arrivals.

Send `Cache-Control: no-store` to bypass prompt reuse for a request. Saving reusable prefixes (the common opening tokens of related requests) across restarts is off by default. To enable it, set both `--resume-dir` and `--resume-key` to an owner-only directory and a separate owner-only file containing 32 random bytes. Stop with Ctrl+C or a normal termination signal to let the engine finish the encrypted save.

Stop the server before running the device tests so the tests have the card to themselves. The first command runs the CUDA checks and saves compiler logs, disassembly (the instructions that run on the card) and measurements in a new directory. The next two runs exercise both cache precisions using the same weight file.

```sh
python3 -B crates/perence-a100/scripts/check_cuda.py h100-checks --hopper --image qwen.h8
export H100_CHECKPOINT="$PWD"
cargo test --release --locked -p perence-h100 --features hopper --test batches -- --test-threads=1
PERENCE_TEST_CACHE=bf16 cargo test --release --locked -p perence-h100 --features hopper --test batches -- --test-threads=1
```

The shared server tests use the H100 when `H100_CHECKPOINT` is set. They cover direct and drafted answers, live streaming, image requests, prompt reuse, mixed traffic and disconnects during both prompt reading and generation. Run them one at a time on the same card.

```sh
cargo build --release --locked -p perence-h100 --features hopper --example h100-eval
PYTHONPATH=crates/perence-a100/tests python3 -B -m unittest -v test_live isolation_stress test_timing test_inference
```
