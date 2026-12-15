# GLM-5.3/5.2 debugging and dump guide

This document records GLM-5.3/5.2's dump and debug switches, and the basic workflow for locating precision / wiring problems with dump data. These switches are not deployment switches and are off by default; once enabled they may print logs, write to disk or slow down execution, so do not use them for performance testing or production serving.

## 1. dump variables

These variables are only read when `Glm52MegaKernel.dump_layer_outputs()` is called explicitly. The serving process never triggers a dump automatically; the only call site in this repo is the `--dump` argument of `tests/models/test_glm52_forward.py` (`tests/models/test_glm52_forward.py:383`).

| Variable | Default / values | Purpose | Read at |
|---|---|---|---|
| `MK_DUMP_MODE` | `semantic`; `semantic` / `ops` / `both` | `semantic` writes layer/semantic anchors, `ops` writes graph operators, `both` writes both | `sgl_npu_mega/models/glm52/glm5_2_dump.py:252` |
| `MK_DUMP_LAYERS` | empty; supports `0,2-4` | Layer filter; only applies to the `layerN` stage, `final_norm`/`lm_head` are unaffected | `glm5_2_dump.py:259` |
| `MK_DUMP_NAME_REGEX` | empty | Filters by dump name regex; most useful in `ops` mode, semantic anchors are matched too; an invalid regex raises `re.error` | `glm5_2_dump.py:265` |
| `MK_DUMP_INPUTS` | `1`; `0/false/no/n/off` turns it off | Whether to dump operator inputs | `glm5_2_dump.py:270` |
| `MK_DUMP_WEIGHTS` | `0`; `1/true/yes/y/on` turns it on | Whether to dump weights; with `MK_DUMP_INPUTS=1` parameter tensors are still skipped by default, and weights are only written when this variable is on | `glm5_2_dump.py:271` |

Notes:

- `MK_DUMP_ENABLE` is a BladeRT-side variable, not the dump trigger switch described here. Its only read site is `megakernel/bladert/graph/capture/dag.py:86-92`, where it validates whether the current `blade_rt` has tensor-dump capability; the actual dump capability is determined by the Dump build. Not setting `MK_DUMP_ENABLE` does not affect the variables in this section: as long as `blade_rt.TENSOR_DUMP_ENABLED` is true, calling `dump_layer_outputs()` explicitly still works.
- Dump output is `.npy` files, and the directory is passed in by the caller; when `dump_tensor()` fails on a single tensor it only prints `[dump] skipped ...` and skips it, without aborting the whole dump.
- If you need a complete semantic dump, first confirm that the graph was built with the Dump version; otherwise `dump_layer_outputs()` raises an error and tells you to rebuild.

## 2. Debug logging and audit variables

### 2.1 Debug logging

| Variable | Default / values | Purpose | Read at |
|---|---|---|---|
| `MK_GLM52_MTP_DEBUG` | empty; `1/true/yes/y/on` | Prints a shape fingerprint when MTP composes `ForwardBatchInfo`, to locate capture-time shape/wiring problems | `sgl_npu_mega/models/glm52/glm5_2_mtp_graph.py:407` |
| `MK_GLM52_WEIGHT_DEBUG` | `0`; `1/true/yes/y/on` | Prints weight-loading debug information (tp size, fused weight shapes, etc.) | `sgl_npu_mega/models/glm52/weight_loader.py:33`; call sites `:560,604,689,747,766` |
| `MK_DISPATCH_LOG_EVERY` | `0`; non-negative integer | Logs one route-count line every N dispatches; `0` disables it | `sgl_npu_mega/integration/binding.py:150-158`; used at `:170` |
| `MK_VOTE_TIMING` | empty; `1/true/yes/y/on` | Prints the `all_reduce` duration of every TP vote, to locate voting overhead | `sgl_npu_mega/integration/routing.py:20` (read once at import) |

Notes:

- `MK_GLM52_MTP_DEBUG` was renamed from the former `MK_MTP_DEBUG`; the old name is no longer read. It only prints on the MTP graph capture path; ordinary decode/replay produces no output.
- `MK_GLM52_WEIGHT_DEBUG` was renamed from the former `GLM52_WEIGHT_DEBUG`, and switched to unified truthy parsing (`1/true/yes/y/on`); the old name is no longer read.
- `MK_DISPATCH_LOG_EVERY` was renamed and demoted from `SGLANG_NPU_MK_DISPATCH_LOG_EVERY`; the old name is no longer read. An invalid value raises `ValueError` at `Binding` construction time; once enabled it produces periodic logs, so do not use it for performance timing.
- `MK_VOTE_TIMING` was renamed and demoted from `SGLANG_NPU_MK_VOTE_TIMING`; the old name is no longer read. It is read once at import time and must be set before process startup; it only prints vote durations, so do not use it for performance testing or production timing.
- All of these variables are read at process startup, model loading/capture or binding construction, so set them before process startup.

### 2.2 Numerical audit

| Variable | Default / values | Purpose | Read at |
|---|---|---|---|
| `MK_AUDIT_DIR` | unset = off; a non-empty directory | Writes routing metadata per TP rank to `<dir>/tp{rank}/<route>-NNNNN.pt`, including the selected rows, for offline auditing | `sgl_npu_mega/integration/binding.py:146`; writes in `integration/audit.py:13,34-37` |
| `MK_AUDIT_ROUNDS` | `4`; non-negative integer | How many audit rounds to write at most per route; only takes effect when `MK_AUDIT_DIR` is non-empty | `sgl_npu_mega/integration/audit.py:21` |

Notes:

- These two variables were renamed and demoted from `SGLANG_NPU_MK_AUDIT_DIR` / `SGLANG_NPU_MK_AUDIT_ROUNDS`; the old names are no longer read.
- These two variables are only for offline numerical auditing and are off by default; **do not use them for performance testing or production timing**, once enabled they write to disk synchronously and noticeably slow down execution.
- Audit directories are separated by TP rank; in multi-rank scenarios each rank writes its own `tp{rank}/`.
- Audit files are PyTorch `.pt` files containing routing step metadata and optional selected rows; they are not consumed on the normal serving path.
- Both variables are read at runtime: `AUDIT_DIR` is read when `Binding` is constructed, and `AUDIT_ROUNDS` is read when each audit round is written.

### 2.3 Routing and voting

| Variable | Default / values | Purpose | Read at |
|---|---|---|---|
| `SGLANG_NPU_MK_TP_VOTE` | `replicated`; `replicated` / `auto` / `always` | Per-step TP voting policy: `replicated` relies on the batch being replicated across TP ranks and skips collective communication; `auto` votes only when local conditions may diverge; `always` votes every step. PD decode forces `always` and ignores this variable (logging a warning); an invalid value raises `ValueError` at `Binding` construction time | `sgl_npu_mega/integration/binding.py:128-141` |

Notes:

- This is a **troubleshooting switch**, not a performance tuning knob. The default `replicated` is the production setting; only change it to `auto` / `always` when you suspect routing divergence across ranks, or when you want to compare voting overhead.
- It does change routing/voting semantics, unlike the other variables in this document which only write logs; use it together with `MK_VOTE_TIMING` when measuring vote duration.
- The variable is read at `Binding` construction (install stage) and must be set before process startup.

## 3. The boundary with production switches

- Except for `SGLANG_NPU_MK_TP_VOTE`, the variables in this document take no part in MK admission, routing or graph width computation; that variable only changes the voting policy, and its default value is the production setting.
- The in-graph page table width is now derived entirely from the server args (`context_length/page_size` rounded up to a power of 2, minimum 128), and no environment variable override is provided any more.
- Production deployments only need to care about "Runtime environment variables" in the root README; dump/debug/audit switches should not enter deployment scripts.

## 4. Debugging with dump data

### 4.1 Preparing a Dump-build blade_rt

Dumping depends on `blade_rt.TENSOR_DUMP_ENABLED`. An ordinary Release build does not include that capability, so you need to rebuild and install a Dump build of BladeRT:

```bash
cd /path/to/megakernel
source set_env.sh
bash scripts/build.sh -c -t Dump --install

# confirm the capability is on and that the current Python loads the new build
python3 -c "import blade_rt; print(blade_rt.__file__, blade_rt.TENSOR_DUMP_ENABLED)"
```

The expected output ends with `True`. If it is still the old version after installation, first confirm that `blade_rt.__file__` points at the new wheel's `blade/lib`, then restart the Python process.

### 4.2 Running one forward with dump

The in-repo entry point is `tests/models/test_glm52_forward.py --dump`. The dump directory is fixed to `mk_dump/` under the current working directory; clean it before every run so that old and new files do not get mixed:

```bash
cd /path/to/sgl-npu-mega
rm -rf mk_dump

MK_DUMP_MODE=semantic \
MK_DUMP_LAYERS=0,2-4 \
MK_DUMP_INPUTS=1 \
MK_DUMP_WEIGHTS=0 \
python tests/models/test_glm52_forward.py \
  --dump \
  --model-path /path/to/GLM-5.3/5.2-checkpoint \
  --device_id 0
```

For TP/EP scenarios add `--tp_size`, `--rank`, `--device_id` following the test script's existing arguments; with multiple ranks each rank writes its own `mk_dump/`, so it is best to run a single rank alone first to locate the problem.

Common variants:

```bash
# only look at operator-level dumps, filtered by name
MK_DUMP_MODE=ops MK_DUMP_NAME_REGEX='attention|moe|quant' \
python tests/models/test_glm52_forward.py --dump ...

# look at both semantic anchors and operator-level dumps
MK_DUMP_MODE=both MK_DUMP_LAYERS=0,3-5 \
python tests/models/test_glm52_forward.py --dump ...
```

The environment variables are read when `dump_layer_outputs()` is called; just set them before the command, no code change needed. `MK_DUMP_LAYERS` and `MK_DUMP_NAME_REGEX` only affect this dump and do not affect graphs already captured.

### 4.3 File naming

`MK_DUMP_MODE` determines the output set:

| Mode | File name | Content |
|---|---|---|
| `semantic` | `layer{N}_{name}.npy` | Per-layer semantic anchor tensors, such as attention/MoE inputs and outputs |
| `semantic` | `final_norm_output.npy`, `lm_head_output.npy` | Final norm output, LM head output |
| `semantic` | `layer{N}_attention_packed_kv_cache_written.npy` | packed KV rows written according to `slot_mapping`, uint8, 656 bytes per row |
| `semantic` | `layer{N}_attention_packed_kv_cache_consumed.npy` | packed KV rows actually consumed by sparse attention top-k |
| `ops` | `{layer_id}_{op_name}_{idx}[_outputN].npy` | Graph operator output; the idx-th occurrence of the same stage/op |
| `ops` | `{layer_id}_{op_name}_{idx}_inputN.npy` | Graph operator input, requires `MK_DUMP_INPUTS=1` |
| `ops` | `embed_{op_name}_{idx}[_inputN].npy` | The special case of embedding inputs/outputs |

Notes:

- `tensor_to_numpy()` converts bf16 / fp8 to float32 before saving; therefore the `.npy` dtype of ordinary tensors is float32 and can no longer be used to tell the original quantized dtype.
- packed KV cache rows keep the original ABI: uint8, 656 bytes per row, containing FP8 values, BF16 RoPE and FP32 scale; compare them byte-wise or field-by-field after parsing, and do not treat them as ordinary float tensors.
- Tensors in internal formats (FRACTAL_NZ etc.) that cannot be copied directly to the host are skipped by `dump_tensor()`, and `[dump] skipped ...` appears on stderr; when a key tensor is skipped, the dump is incomplete.

### 4.4 Quick checks and comparison

First check whether the files are complete and whether shape/dtype match expectations:

```python
import numpy as np
from pathlib import Path

dump_dir = Path("mk_dump")
for path in sorted(dump_dir.glob("*.npy"))[:20]:
    tensor = np.load(path)
    print(path.name, tensor.shape, tensor.dtype)
```

When comparing against a reference implementation / a known-correct result, make sure both sides use the same model, the same inputs, the same TP/EP, the same number of layers and the same dtype. Compare files with the same name:

```python
import numpy as np


def compare(name, rtol=1e-2, atol=1e-2):
    actual = np.load(f"mk_dump/{name}")
    expected = np.load(f"ref_dump/{name}")
    print(name, "shape", actual.shape, expected.shape, "dtype", actual.dtype, expected.dtype)
    np.testing.assert_allclose(actual, expected, rtol=rtol, atol=atol)


compare("final_norm_output.npy")
compare("layer0_attention_packed_kv_cache_written.npy", rtol=0, atol=0)  # uint8 rows, compare byte-wise
```

Notes:

- After bf16/fp8 is converted to float32 there is still quantization error, so loosen the tolerances first (for example `rtol=1e-2, atol=1e-2`), and tighten them once the magnitudes are confirmed to agree; do not compare float tensors directly with `np.array_equal`.
- packed KV rows are a uint8 ABI; prefer `np.array_equal` or comparing after parsing field by field.
- When file names do not line up, first check whether `MK_DUMP_MODE`, `MK_DUMP_LAYERS` or `MK_DUMP_NAME_REGEX` filtered the target out.
- When comparing across multiple ranks, make sure you are comparing the `mk_dump/` of the same TP/EP rank.

### 4.5 Recommended troubleshooting order

1. Look at `final_norm_output.npy` and `lm_head_output.npy` first: determine whether it is a global numerical deviation or a local layer/operator problem.
2. Bisect the layer range with `MK_DUMP_LAYERS` to locate the first `layer{N}_*.npy` that differs.
3. Switch to `MK_DUMP_MODE=ops` and narrow down to attention/MoE/quant operators in that layer with `MK_DUMP_NAME_REGEX`.
4. Turn on `MK_DUMP_INPUTS=1` for the suspicious operator; to tell whether "the input is already wrong" or "the operator computes wrongly", also turn on `MK_DUMP_WEIGHTS=1` to check whether the parameters were loaded correctly.
5. For MTP-related shape/wiring problems, first look at the shape fingerprint with `MK_GLM52_MTP_DEBUG=1`, then decide whether to do a tensor dump; MTP's operator-level dump depends on the same Dump build of `blade_rt`.
6. Once a precision problem is localized to a specific operator, first check the input dtype/layout and the quantization scale before suspecting the kernel implementation; for packed KV problems, compare the written/consumed rows first.

### 4.6 Common failures

| Symptom | Cause / handling |
|---|---|
| `Cannot dump ... without tensor-dump support` | The current `blade_rt` is not a Dump build; rebuild and install per 4.1 |
| `dump_layer_outputs() must be called after build_graph_for() and replay_unit()` | The graph was not built / replayed first; use the test script's `--dump` path and do not call an empty kernel directly |
| `[dump] skipped ...` appears on stderr | That tensor is in an internal format or cannot be copied to the host; the dump is incomplete, so pick another dump point or convert the format first |
| Old files mixed into `mk_dump/` | Run `rm -rf mk_dump` before every run, or keep separate directories per run |
| `MK_DUMP_MODE=ops` but there are no operator files | Check whether `MK_DUMP_LAYERS`/`MK_DUMP_NAME_REGEX` filtered too aggressively, and whether the graph was really captured |
