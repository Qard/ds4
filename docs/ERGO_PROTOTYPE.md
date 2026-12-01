# Ergo feasibility prototype

This document records the original feasibility experiment. See the
[README](../README.md#amazon-ergo-on-apple-silicon) for current runtime usage.

The Ergo decoder primitives compile into the standard Metal runtime, and the
fixture target links against the same runtime object as the CLI and server.
The block fixtures reuse the existing FP32 projections, GLM sigmoid router,
RMS normalization, weighted reduction and MXFP4 projection kernels. Loading
and generation for Ergo checkpoints still require engine integration.

## What runs

`make test-ergo-metal` runs three packing regressions and:

- Three reduced-size blocks against the official Transformers ErgoDecoderLayer:
  the leading dense block, a local-attention MoE block, and a global NoPE MoE
  block. The fixtures use learned non-unit normalization scales, nonzero
  routing bias and gated residual weights. Nine tokens cross the four-token
  test window twice. The actual checkpoint uses a 512-token local window.
- The same two MoE blocks with explicit `pread` into a single reusable expert
  slot. Streamed and resident final outputs must be bit-identical. GPU
  completion precedes slot overwrite. This validates staging lifetime and
  arithmetic; it does not implement an adaptive residency policy.
- Attention with the released 128-dimensional head width, including interleaved
  RoPE near position 1,048,576, a wrapped local cache, and global NoPE. The
  long-position ring warms before comparisons; only populated keys are used in
  the compared outputs.

All block fixtures use FP32 branches and synthetic weights. They do not prove
BF16 full-checkpoint logits, quality, prompt formatting or whole-model behavior.
The new attention kernel is deliberately simple and unsuitable for production
long contexts. Its purpose is to establish semantics before optimizing.

## Real checkpoint expert

The extractor downloads only one expert's two matrices, scales and output norm
using verified bounded HTTP ranges from a pinned checkpoint. It changes nibble
layout without changing quantization values: HF stores adjacent low/high
nibbles; GGUF pairs value j with value j+16. It writes an experimental expert
pack, not a loadable GGUF model. The numerical oracle uses Transformers' own
MXFP4 dequantizer and PyTorch FP32 expert computation independently of the pack
conversion. Run it in a pinned reference environment:

```sh
uv venv /tmp/ergo-reference-venv
uv pip install --python /tmp/ergo-reference-venv/bin/python torch \
  'transformers @ git+https://github.com/huggingface/transformers.git@626e62ef889c9b77c4d1425e076b17ee098ae925'
/tmp/ergo-reference-venv/bin/python tests/ergo_reference.py
/tmp/ergo-reference-venv/bin/python gguf-tools/ergo_probe.py --output /tmp/ergo-expert
make tests/test_ergo_metal
./tests/test_ergo_metal --expert /tmp/ergo-expert
```

The real-expert runner currently expects the released 8192 -> 4096 -> 8192
shape. Matrix bytes plus scales are 34 MiB; the expert norm adds 32 KiB. The
runner checks the ReLU-squared intermediate, raw down projection, normalized
output, and bit-identical resident/streamed outputs. It reuses the Qwen-named
multi-GEMV entry point because that existing entry point supports ordinary
MXFP4 projection matrices; the generic quant-matmul entry point does not.

## Observations on this laptop

Measured 2026-12-02 on Apple M5 Max, 128 GiB unified memory, macOS 26.6.2.
Base ds4 commit: `b3f50180ec2c7324892be1f50bc83555ccb8d5e7`.

- Three FP32 blocks, including streamed variants: largest observed absolute
  stage error 1.20e-6. Streamed/resident block outputs were bit-identical.
- Head-width-128 attention with GQA ratio 8, including near-million-token rotary
  positions: largest observed error 1.20e-6.
- Real layer-1/expert-0 MXFP4: maximum errors were 1.99e-4 for the ReLU-squared
  intermediate, 5.35e-5 for the raw down projection and 4.11e-5 for normalized
  output. Acceptance tolerance is 3e-4 + 3e-4 * abs(reference); streamed and
  resident normalized outputs must additionally be bit-identical.
- `make` passed. Existing `test-ssd-cache` and `test-metal-ssd-experts` passed
  (IQ2, Q4 and MXFP4 paths). No full-model suite, full-model speed comparison,
  CUDA or distributed execution was run; those dispatch paths are unchanged.

Evidence is checked into [results/ergo-feasibility](results/ergo-feasibility).
Small reproducible fixtures and pinned reference provenance are under
`tests/test-vectors/ergo`. The downloaded real pack remains outside the repo;
its checkpoint revision and SHA-256 are recorded in the evidence directory.

The initial ReLU-squared test failed with a placeholder implementation. The
block then failed at missing attention and residual primitives before their
implementation. The first streamed attempt failed because its staging arena
had not been registered as a Metal model view; registering the arena fixed that
specific failure. Packing tests initially rejected the placeholder converter;
a scale-order test's expected byte order also needed correction (GGUF bytes
alternate the even/odd source lanes, rather than grouping those bytes).

## Local SSD experiment

```sh
make tests/ergo_ssd_probe
./tests/ergo_ssd_probe /tmp/ergo-expert.bin
```

This writes a temporary 4.25 GiB file with 128 distinct extents containing copies
of the real expert's 34 MiB matrix payload, then issues 512 shuffled reads at
1/2/4/8 workers. Each trial reads 17 GiB. F_NOCACHE is set **before writing**;
F_RDAHEAD is disabled. macOS per-process disk-I/O accounting must confirm at
least the requested physical read volume, and sampled-page checksums must
match. The temporary file is unlinked immediately and freed on process exit.
Buffers use at most 8 * 34 MiB, in addition to the fixture-generation buffer.

The measured bandwidths were 11.99 / 13.81 / 13.86 / 13.77 GiB/s. Each trial's
physical disk-read counter increased by exactly 17 GiB. These are short storage
measurements against replicated data, not full-model decode benchmarks. Reads
are merged contiguous expert records; a real pack's layout, separate scale
reads, synchronization, thermal conditions and routing can reduce performance.
An earlier run set F_NOCACHE only after buffered writes and produced impossible
20–78 GiB/s results; it was discarded as a page-cache measurement. Physical
read accounting was added to prevent that result from being accepted again.

At MXFP4, 63 layers * 8 experts * 34 MiB means 16.734 GiB of expert payload per
token before hits. The measured storage rate gives an all-miss ceiling of
0.72–0.83 tokens/s, excluding compute. Reaching an I/O ceiling of 5 tokens/s
requires 83.4–85.7% cache hits; 10 tokens/s requires roughly 91.7–92.8%. Actual
speed will be lower because compute and synchronization consume time too.
There is no real full-model router trace in this experiment, so the achievable
hit rate remains unknown. The tiny fixture's routing is not a proxy for it.

## Memory and next work

The laptop's physical memory is confirmed as 128 GiB. Keep a 16 GiB OS/apps
reserve and cap the combined inference working set at the lower of 112 GiB and
the usable Metal working-set budget, with further transient slack. The prior
capacity estimate (47.5 GiB non-routed tensors + 8.1 GiB BF16 KV at 128K + an
unmeasured 8 GiB runtime allowance) leaves roughly 48 GiB for experts. This
prototype uses small allocations and has not validated that full-model budget.

The current filesystem has about 346 GiB available, less than the released
583 GiB MXFP4 tensor payload. Do not start a full default-checkpoint download.
A full port needs a storage plan as well as a RAM plan: additional space or a
streaming conversion/requantization process that never materializes the whole
source checkpoint. Any lower-bit format requires quality validation.

Next gates before calling this an Ergo implementation:

1. Implement and validate BF16 branch rounding and released tensor binding;
   compare official checkpoint layer outputs and eventually whole-model logits.
2. Add actual two-matrix expert descriptors to the existing production cache.
   The existing gate/up/down descriptor assumes a gated three-matrix expert;
   this prototype deliberately does not fake a third matrix or replace that
   cache with a new scheduler. Add asynchronous overlap only after lifetime
   correctness is established.
3. Obtain real coding/tool router traces and replay them through bounded
   residency at representative cache sizes. Measure bytes per token, hit rate,
   prefill and short-append latency. The test's one-slot staging is not a
   routing-locality result.
4. Replace the reference attention kernel with production prefill/decode
   attention, retaining exact 512-token local windows and global history.
   Evaluate Q8 global KV first; no KV quantization is implemented here.
5. Add the tokenizer, chat/reasoning/tool format, model conversion and loading.
   Establish end-to-end quality before lower-bit expert quantization or DSpark.

The experiment supports keeping Dwarfstar as the foundation: its existing
kernels execute a released Ergo expert correctly, and small blocks match the
official model semantics. It does not yet establish interactive full-model
speed or memory-pressure behavior.
