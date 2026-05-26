# Fuse Kernel ↔ FX Pass 覆盖审计

> 审计日期: 2026-05-22
> 分支: `feat/refactor_fuse` @ `094c71ffa`

---

## 1. 所有 Fuse Kernel 与 FX Pass 对应表

### 1.1 有 FX Pass 覆盖的 fuse kernel (7 个 pass, 10 个 kernel)

| Fuse Kernel 函数 | 源文件 | 引入 commit | FX Pass 名称 | 优先级 | fusion_registry 注册 |
|---|---|---|---|---|---|
| `fused_add_rmsnorm_fp8_quant` | `triton_kernels/common/fused_add_rmsnorm_fp8_quant.py` | `8f570339b` (base) | `add_rmsnorm_fp8_quant_fx` | 10 | `allow_in_graph` |
| `fused_add_rmsnorm_fp8_quant_with_bf16_output` | 同上 | 同上 | `add_rmsnorm_fp8_quant_fx` | 10 | `allow_in_graph` |
| `fused_logits_head_gate` | `triton_kernels/sparse_mla/fused_logits_head_gate.py` | `55d5014ca` | `indexer_logits_head_gate_fx` | 12 | `allow_in_graph` |
| `fused_rmsnorm_gated_fp8_quant` | `triton_kernels/common/fused_rmsnorm_gated_fp8_quant.py` | `8f570339b` (base) | `rmsnorm_gated_fp8_quant_fx` | 15 | `allow_in_graph` |
| `fused_strided_rmsnorm` | `triton_kernels/common/fused_strided_rmsnorm.py` | `55d5014ca` | `strided_rmsnorm_fp8_quant_fx` | 15 | `allow_in_graph` |
| `fused_strided_rmsnorm_per_token_fp8_quant_with_bf16_output` | 同上 | 同上 | `strided_rmsnorm_fp8_quant_fx` | 15 | `allow_in_graph` |
| `sigmoid_gate_scale_add_triton` | `triton_kernels/common/moe_gating.py` | `31c231a98` (pre) | `moe_shared_expert_sigmoid_gate_add_fx` | 18 | `allow_in_graph` |
| `silu_and_mul_per_token_group_fp8_quant_dense_packed_fwd` | `triton_kernels/common/activation.py` | `f8bcb54a0` | `silu_and_mul_fp8_quant_fx` | 20 | `allow_in_graph` |
| `sigmoid_mul_fp8_quant_fwd` | `triton_kernels/common/attn_output_gate.py` | `f8bcb54a0` | `sigmoid_mul_fp8_quant_fx` | 25 | `allow_in_graph` |

### 1.2 通过 custom_op 在 FX 图中可见的 kernel (非 rewrite 目标, 但 Dynamo 可 trace)

| Fuse Kernel 函数 | 源文件 | 引入 commit | Custom Op 名称 | 说明 |
|---|---|---|---|---|
| `fused_qk_rope_cat_cache_mla` | `triton_kernels/sparse_mla/fused_qk_rope_cat_cache_mla.py` | `1500858f4` | `rtp_llm_graphfx::fused_qk_rope_cat_cache_mla` | 直接在 `SparseMlaImpl.forward` 中调用, 非 DSV4-strip 对象 |
| `fused_qk_rope_quant` | `triton_kernels/sparse_mla/fused_q_rope_quant.py` | `1500858f4` | `rtp_llm_graphfx::fused_qk_rope_quant` | 在 `Indexer._fused_forward_decode` 子编译边界中通过 `indexer_op.fused_rope_quant_qk()` 调用 |
| `sgl_per_token_group_quant_fp8` | `models_py/kernels/cuda/fp8_kernel.py` | pre-existing | `rtp_llm_graphfx::sgl_per_token_group_quant_fp8` | FP8 量化; 在 `CudaFp8GEMMLinear.forward` 中 compile-time emit |
| `rtp_llm_ops.fused_add_rmsnorm` | pybind C++ op | pre-existing | `rtp_llm_graphfx::fused_add_rmsnorm_mutating` | `RMSResNorm.forward` 中的底层 mutating norm op |
| `rtp_llm_ops.rmsnorm` | pybind C++ op | pre-existing | `rtp_llm_graphfx::rmsnorm_mutating` | `RMSNorm.forward` 中的底层 mutating norm op |
| `FusedSiluAndMul.forward` | pybind C++ op | pre-existing | `rtp_llm_graphfx::silu_and_mul` | `DenseMLP.act_fn` 中的 silu_and_mul |

### 1.3 不需要 FX Pass 的 kernel (有说明)

| Fuse Kernel 函数 | 源文件 | 状态 | 原因 |
|---|---|---|---|
| `fused_qk_rmsnorm_triton` | `triton_kernels/common/fused_qk_rmsnorm.py` | **已禁用** | 精度原因 — 1 fp32 ULP/element 漂移累积跨层, 改用 flashinfer baseline。见 `cuda/norm.py:122-127` |
| `fused_strided_rmsnorm_per_token_fp8_quant` | `triton_kernels/common/fused_strided_rmsnorm.py` | **未使用** | 2-output 变体 (仅 fp8, 无 bf16 pass-through)。Pass 使用 `_with_bf16_output` (3-output) 替代, 因为 bf16 output 总是需要 (被 Indexer/后续 linear 消费) |
| `fused_q_rope_quant` | `triton_kernels/sparse_mla/fused_q_rope_quant.py` | **仅 prefill** | 单 Q 变体, 仅在 `indexer_op.py` 的 prefill 分支中使用。GLM5 decode 用 `fused_qk_rope_quant` (Q+K 一起) |
| `silu_mul_fp8_quant_deep_gemm_masked` | `triton_kernels/common/activation.py` | **MoE 专用** | Expert-masked 动态 MoE kernel, FX 静态 pattern matching 不适用 |
| `silu_and_mul_masked_post_quant_*` | `triton_kernels/common/activation.py` | **MoE 专用** | 同上 |
| `sigmoid_mul_inplace_triton` | `triton_kernels/common/attn_output_gate.py` | **已 strip** | DSV4 前的 bf16 inplace sigmoid_mul。FX pass 识别此 pattern 并 rewrite 为 `sigmoid_mul_fp8_quant_fwd` |

---

## 2. Cherry-pick Commit → Kernel 映射

| Commit | 描述 | 引入/修改的 fuse kernel |
|---|---|---|
| `8f570339b` (base) | fuse decode kernels for Qwen3.5 | `fused_add_rmsnorm_fp8_quant[_with_bf16_output]`, `fused_qk_rmsnorm_triton`, `fused_rmsnorm_gated_fp8_quant`, `sigmoid_mul_inplace_triton` |
| `35fa80495` | apply fused norm to GenericMoeDecoderLayer | 修改 `fused_add_rmsnorm_fp8_quant` wire-up |
| `55d5014ca` | GLM5 fusion kernels | **新增** `fused_logits_head_gate`, `fused_strided_rmsnorm[_per_token_fp8_quant[_with_bf16_output]]` |
| `f8bcb54a0` | align precision + enable_fuse_kernels | **新增** `silu_and_mul_per_token_group_fp8_quant_dense_packed_fwd`, `sigmoid_mul_fp8_quant_fwd`; 修改 `fused_rmsnorm_gated`, `fused_strided_rmsnorm`, `fused_add_rmsnorm` |
| `079fe4d76` | RMSResNorm returns tuple | 无 kernel 变更 |
| `1500858f4` | fuse rope_had_quant & rope_cache_mla | **新增** `fused_qk_rope_cat_cache_mla`, `fused_q_rope_quant`, `fused_qk_rope_quant` |
| `6742658c3` | sync upstream T<=1 fix + FP8 params | 修改 `fused_strided_rmsnorm` (去除 T<=1 fallback), 修改 `indexer.py` (FP8 params) |
| `094c71ffa` | GraphFX fusion framework | **新增** 所有 FX pass; DSV4 strip 所有 eager 分支 |

---

## 3. GLM5 Forward 链路 — 显式 Fuse Kernel 调用审计

### 审计范围

GLM5 (DeepSeek-V3.2) forward 链路:
`GenericMoeDecoderLayer → MlaAttention → Indexer → DenseMLP → GenericMoeLayer`

### 审计结果

| 文件 | 是否 import fuse kernel | 是否在 forward 中直接调用 | 状态 |
|---|---|---|---|
| `generic_moe.py` | ~~`SigmoidGateScaleAdd`~~ | ~~实例化但从未调用~~ | **已清理** — 移除死 import + 死实例化 |
| `mla_attention.py` | ~~`fused_strided_rmsnorm`~~ | ~~仅 import, 从未调用~~ | **已清理** — 移除死 import |
| `qwen3_next.py` | ~~`fused_add_rmsnorm_fp8_quant*`, `fused_rmsnorm_gated*`, `CudaFp8GEMMLinear`~~ | ~~仅 import, 从未调用~~ | **已清理** — 移除 18 行死 import |
| `indexer.py` | `fused_logits_head_gate` | 仅用于 `is not None` guard | OK — 检查 kernel 可用性, 不直接调用 |
| `dense_mlp.py` | 无 | 纯 baseline `act_fn(up)` + `down_proj` | OK |
| `causal_attention.py` | 无 | 纯 baseline `attn * sigmoid(gate)` | OK |
| `flashmla_sparse_impl.py` | `fused_qk_rope_cat_cache_mla` | 是 — `line 568` | OK — 已注册为 `custom_op`, Dynamo 作为 opaque leaf 可见 |
| `fp8_gemm_linear.py` | `sgl_per_token_group_quant_fp8` | 是 — compile-time emit | OK — 设计如此, 让 quant 留在 FX 图中供 pass 匹配 |
| `fuse_config.py` | 无 | 无 | **已清理** — 更新过时的 docstring |

### 结论

**GLM5 forward 正常链路中无显式 fuse kernel 调用** (除 custom_op 包装的 always-on kernel)。
所有 DSV4-strip 对象的 eager 分支均已移除, fuse kernel 仅通过 FX pass rewrite 或 custom_op 进入图中。

---

## 4. 完整覆盖确认

### 4.1 每个 fuse kernel 的图内路径

| Fuse Kernel | 如何进入 FX 图 | 验证 |
|---|---|---|
| `fused_add_rmsnorm_fp8_quant[_with_bf16_output]` | FX pass rewrite `add_rmsnorm_fp8_quant_fx` | `allow_in_graph` ✓ |
| `fused_logits_head_gate` | FX pass rewrite `indexer_logits_head_gate_fx` (子编译边界) | `allow_in_graph` ✓ |
| `fused_rmsnorm_gated_fp8_quant` | FX pass rewrite `rmsnorm_gated_fp8_quant_fx` | `allow_in_graph` ✓ |
| `fused_strided_rmsnorm[_with_bf16_output]` | FX pass rewrite `strided_rmsnorm_fp8_quant_fx` | `allow_in_graph` ✓ |
| `sigmoid_gate_scale_add_triton` | FX pass rewrite `moe_shared_expert_sigmoid_gate_add_fx` | `allow_in_graph` ✓, DCE 保护 ✓ |
| `silu_and_mul_per_token_group_fp8_quant_dense_packed_fwd` | FX pass rewrite `silu_and_mul_fp8_quant_fx` | `allow_in_graph` ✓ |
| `sigmoid_mul_fp8_quant_fwd` | FX pass rewrite `sigmoid_mul_fp8_quant_fx` | `allow_in_graph` ✓ |
| `fused_qk_rope_cat_cache_mla` | `custom_op` 直接调用 | `custom_op` ✓, DCE 保护 ✓ |
| `fused_qk_rope_quant` | `custom_op` 在子编译边界中调用 | `custom_op` ✓, DCE 保护 ✓ |
| `sgl_per_token_group_quant_fp8` | `custom_op` 在 `CudaFp8GEMMLinear` compile-time emit | `custom_op` ✓ |

### 4.2 Forward 链路 fuse kernel 入口验证

```
GenericMoeDecoderLayer.forward
│
├── input_layernorm (RMSResNorm)
│   └── fused_add_rmsnorm_mutating  ← custom_op in graph
│       └── [FX pass] → fused_add_rmsnorm_fp8_quant  ✓
│
├── MlaAttention.forward
│   ├── fused_qkv_a_proj → split
│   ├── _strided_contig(q) → q_a_layernorm(contig)
│   │   └── rmsnorm_mutating  ← custom_op in graph
│   │       └── [FX pass] → fused_strided_rmsnorm  ✓
│   ├── _strided_contig(kv) → kv_a_layernorm(contig)
│   │   └── [FX pass] → fused_strided_rmsnorm  ✓
│   ├── _run_sparse_indexer  [compile-disabled]
│   │   ├── _get_logits_head_gate  [子编译边界]
│   │   │   └── [FX pass] → fused_logits_head_gate  ✓
│   │   └── _fused_forward_decode  [子编译边界]
│   │       ├── fused_qk_rope_quant  ← custom_op  ✓
│   │       └── indexer_k_quant_and_cache  ← allow_in_graph  ✓
│   ├── fused_qk_rope_cat_cache_mla  ← custom_op  ✓
│   └── o_proj
│
├── post_attention_layernorm (RMSResNorm)
│   └── [FX pass] → fused_add_rmsnorm_fp8_quant  ✓
│
├── MoE Layer
│   ├── shared_expert (DenseMLP)
│   │   ├── gate_up_proj → act_fn (silu_and_mul)
│   │   │   └── [FX pass] → silu_and_mul_fp8_quant  ✓
│   │   └── down_proj
│   ├── moe_experts (不在 FX 范围)
│   └── experts + sigmoid(gate) * shared
│       └── [FX pass] → sigmoid_gate_scale_add  ✓
│
└── next layer
```

**全部 fuse kernel 均通过 FX pass 或 custom_op 进入计算图, forward 链路无遗漏。**
