# Gemma4 / Nemotron 3.5 Bolt with DFlash on CPU

This note records the CPU inference setup for the `iq4_ks` target and the `DFlash`
drafter, plus the CPU-side features that helped it (all model-independent unless noted).
`IQ2_KS` was usable on GPU but its CPU target numerics made speculative acceptance too low
on Gemma4; `iq4_ks` is the recommended CPU target.

## Recommended CPU setup

Build a CPU-only server with native SIMD/codegen (AVX-512 on recent Xeon/EPYC):

```bash
cmake -B build -DGGML_NATIVE=ON -DGGML_CUDA=OFF -DCMAKE_BUILD_TYPE=Release
cmake --build build --target llama-server -j
```

Run on one socket / pinned cores:

```bash
taskset -c 0-9 build/bin/llama-server \
  -m bolt-e4b-iq4ks.gguf \
  -md DFlash-q4_K-fcQ6.gguf \
  --spec-type "dflash:n_max=7,p_min=0" \
  -rtr --swa-compress -ctk q8_0 -ctv q8_0 \
  -ngl 0 -c 4096 -t 10 -tb 10 --no-mmap
```

What each part does:

- `-rtr` repacks `IQ4_KS`/`Q4_K` weights into their interleaved CPU variants.
- `--swa-compress` stores Gemma4's 35 sliding-window layers at the compacted window size
  instead of `n_ctx` (4x fewer rows on those layers) and enables context checkpoints.
- `-ctk q8_0 -ctv q8_0` halves KV bytes for attention; `q6_0` KV was slower and lowered
  acceptance, and `q8_KV` is not usable with this Gemma4 cache layout.
- `dflash:n_max=7,p_min=0` is the best depth for this drafter; `p_min > 0` adds a full-vocab
  logit download and host softmax, which costs more than the extra acceptance saves on CPU.

Drafter quantization used for the results:

```bash
llama-quantize --custom-q '^fc\.weight=Q6_K,.*=Q4_K' \
    Nemotron-3.5-Bolt-E4B-DFlash-BF16.gguf DFlash-q4_K-fcQ6.gguf Q4_K
```

`fc.weight` is the precision-sensitive tensor in this drafter: Q6_K keeps the same
acceptance as the BF16 drafter (~76%) at Q4_K size; Q5_K dropped acceptance.

## CPU features added for this setup

### DFlash split-K attention for 8 query tokens

`iqk_flash_attn_noalibi` GQA split-K originally covered 1 and 2..7 query tokens. DFlash
verifies 8 tokens (root + 7 drafts), so the multi-token GQA split-K path and its work-buffer
sizing were extended to 8 query tokens. This gave ~+3-4% end-to-end CPU decode on the verify
batch.

### Canonical GQA attention ordering

`IQK_FA_CANONICAL` (default `1`) makes the GQA split-K path use the same visible SWA window
and the same chunking/ascending chunk merge for decode (1 token) and verify (2..8 tokens),
so a verify row processes the same attention partials as a plain decode row at that position.
Set `IQK_FA_CANONICAL=0` to restore the previous chunking (plain single-token decode was
about 1.5% faster without it; DFlash verify was unchanged).

### Row-split short get_rows / concat

`GGML_ROWSPLIT` (default `1`) splits columns across threads when `get_rows` has fewer rows
than threads (row-local quant types and f32) and spreads the non-contiguous concat fallback
over `(i3, i2, i1)`. This is neutral on Gemma4 E4B DFlash (the affected ops are small) but
helps models with single-row embedding/state gathers.

### Adaptive DFlash speculation depth

`--spec-autotune` now uses a model-based adaptive controller for DFlash:

- per-position acceptance from a rolling window of verify outcomes
- EMA step cost per drafted depth and an expected tokens/sec estimate per depth
- anchored at the configured `n_max` unless a shallower depth has at least 3 cost and reward
  samples and whose observed step reward and model estimate both clearly beat the anchor;
  neighbor probes keep the estimates fresh (at the anchor the shallower neighbour is probed
  every half period)

Environment knobs:

| Variable | Default | Meaning |
|---|---:|---|
| `LLAMA_SPEC_ADAPT` | `1` | `0` disables the model controller and uses the previous MAB tuner |
| `LLAMA_SPEC_ADAPT_KAPPA` | `0.18` | Relative step cost per extra draft token for unmeasured depths |
| `LLAMA_SPEC_ADAPT_W` | `48` | Acceptance history window (verify steps) |
| `LLAMA_SPEC_ADAPT_MIN` | `0` | Minimum depth considered |
| `LLAMA_SPEC_ADAPT_HYST` | `0.02` | Relative gain needed to leave the anchor |
| `LLAMA_SPEC_ADAPT_EXPLORE` | `16` | Probe period; at the anchor the shallower neighbor is probed every half-period |
| `LLAMA_SPEC_ADAPT_ANCHOR` | `1` | `1`: stay at configured `n_max` unless a shallower depth clearly wins; `0`: free argmax |

### Resume, cost-aware checkpoints and shared prefix states

Server-side resume features (`examples/server`), controlled by environment variables:

- `LLAMA_RESUME` (default `1`): set `0` to disable all of the below and get the previous
  server behavior.
- Divergence signatures: when a request diverges inside the previous prompt on a slot, the
  4 tokens after the divergence are remembered. Later prompts containing that signature get a
  predicted resume point and a `kind=signature` checkpoint there (when context checkpoints are
  enabled, which for Gemma4 happens with `--swa-compress`).
- Cost-aware checkpoint pool: checkpoints carry a kind (`other`, `end`, `signature`, `prefix`)
  and are evicted by `hit_rate(kind) * saved_tokens` instead of only variance/FIFO.
- `LLAMA_RESUME_DIR=<dir>`: shared disk prefix states keyed by prefix tokens, system prompt
  hash and an environment fingerprint (model/binary/cache types/flags/`GGML_*`/`LLAMA_*`
  env vars). Files are sealed (`.tgt` sequence state, `.spec` DFlash target-feature window,
  `.meta` token list) and written atomically. `LLAMA_RESUME_DIR_MAX` defaults to `12`.
  A request whose cache does not cover the saved prefix loads the state and skips the prefix
  prefill. For DFlash this restores both target KV and the host target-feature window; the
  draft K/V cache is rebuilt from the window by the normal DFlash prefill path.
- `LLAMA_RESUME_PREFIX_ONLY=1`: keep disk prefix reuse when `-ctx-ckpt 0` disables in-memory
  context checkpoints.

Measured on a 10-core Xeon 6530 (AVX-512) with `bolt-e4b-iq4ks.gguf` + `DFlash-q4_K-fcQ6.gguf`:

| Test | Result |
|---|---|
| 256-token decode, fixed `n_max=7` | ~40-41 t/s, 76.05% acceptance, deterministic output |
| 256-token decode, `--spec-autotune` | ~40.5 t/s, stays at depth 7 on high acceptance |
| 842-token prompt + 128 output, fixed | ~23.5 t/s, 38.5% acceptance, 310 prompt t/s |
| Disk prefix resume (151-token prefix) | prompt tokens processed 14 vs 165 fresh; output byte-identical to fresh; DFlash draft 50/85 vs 50/84 |
| Adaptive on 842-token prompt (128 out) | 23.77 t/s, stays at depth 7 (depth 6 observed reward lower) |
| Multi-slot / new conversation prefix reuse | disk prefix loads into the requesting sequence; `LLAMA_RESUME_DIR_MAX` prunes old `.tgt`/`.spec`/`.meta` sets |

## Caveat: DFlash acceptance and prefill chunking

The Gemma4 target's hidden states at DFlash capture layers depend slightly on how the
prompt prefill is batched: a prompt processed in one prefill batch gives different target
hidden features than the same prompt processed in multiple batches, which can lower DFlash
draft acceptance (the greedy target output was typically unchanged). This is reproducible
without resume (`LLAMA_RESUME=0` with a smaller `-b`/`-ub`), and a prefix-resumed request
behaves like a chunked-prefill request because the restored prefix is not re-evaluated.
For best DFlash acceptance, keep prompts within a single prefill batch; do not attribute
this acceptance drop to the saved prefix state itself.
