# GraphFX Fusion Framework — 设计文档

> RTP-LLM 基于 `torch.compile` 的 FX 图级 kernel fusion 框架。
> 代码位于 `rtp_llm/models_py/modules/fuse_kernel_fx/`。

---

## 目录

1. [架构总览](#1-架构总览)
2. [核心设计理念 — DSV4-style strip](#2-核心设计理念--dsv4-style-strip)
3. [框架基础设施](#3-框架基础设施)
   - 3.1 [fusion_registry.py — 注册中心与编译后端](#31-fusion_registrypy--注册中心与编译后端)
   - 3.2 [graphfx_injector.py — 安装入口](#32-graphfx_injectorpy--安装入口)
   - 3.3 [quant_provenance.py — 跨子图张量追踪](#33-quant_provenancepy--跨子图张量追踪)
   - 3.4 [_pass_helpers.py — FX 节点匹配工具集](#34-_pass_helperspy--fx-节点匹配工具集)
4. [七个 FX Pass 详解](#4-七个-fx-pass-详解)
   - 4.1 [add_rmsnorm_fp8_quant_fx](#41-add_rmsnorm_fp8_quant_fx)
   - 4.2 [strided_rmsnorm_fp8_quant_fx](#42-strided_rmsnorm_fp8_quant_fx)
   - 4.3 [silu_and_mul_fp8_quant_fx](#43-silu_and_mul_fp8_quant_fx)
   - 4.4 [sigmoid_mul_fp8_quant_fx](#44-sigmoid_mul_fp8_quant_fx)
   - 4.5 [rmsnorm_gated_fp8_quant_fx](#45-rmsnorm_gated_fp8_quant_fx)
   - 4.6 [indexer_logits_head_gate_fx](#46-indexer_logits_head_gate_fx)
   - 4.7 [moe_shared_expert_sigmoid_gate_add_fx](#47-moe_shared_expert_sigmoid_gate_add_fx)
5. [Custom Op 包装机制](#5-custom-op-包装机制)
6. [跨子图融合 (Cross-graph Fusion)](#6-跨子图融合-cross-graph-fusion)
7. [Compile-disable 清单](#7-compile-disable-清单)
8. [开关体系](#8-开关体系)
9. [模型代码改造点](#9-模型代码改造点)
10. [数据流全景图](#10-数据流全景图)
11. [文件清单](#11-文件清单)

---

## 1. 架构总览

```
┌─────────────────────────────────────────────────────────────────┐
│  BaseModel.load()                                               │
│    ├─ ENABLE_GRAPHFX_FUSION=1 ?                                 │
│    └─ maybe_install_graphfx_fusions(py_model)                   │
│         ├─ ensure_graphfx_fusions_registered()                  │
│         │    ├─ install custom_op wrappers (6 个 pybind op)     │
│         │    ├─ install compile-disable wrappers (~30 个方法)    │
│         │    ├─ configure Dynamo (dynamic shapes, cache etc.)   │
│         │    └─ import fuse_kernel_fx 包 → 7 个 pass 自注册     │
│         ├─ compile py_model.forward (主编译边界)                 │
│         └─ _install_subboundary_for_indexer (每个 Indexer 实例) │
│              ├─ compile _get_logits_head_gate                   │
│              └─ compile _fused_forward_decode                   │
└─────────────────────────────────────────────────────────────────┘
                           ↓ 推理时
┌─────────────────────────────────────────────────────────────────┐
│  torch.compile(backend=graphfx_fusion_backend)                  │
│    ├─ Dynamo 捕获 FX 子图                                       │
│    ├─ 按 priority 顺序运行 7 个 pass                             │
│    │    ├─ 同子图模式: 匹配 pattern → 替换为 fused kernel 节点   │
│    │    ├─ Producer 模式: 激活输出跨图 → 存 provenance           │
│    │    └─ Consumer 模式: fp8 quant 输入来自 placeholder → 查    │
│    ├─ DCE (保留 mutating side-effect 节点)                       │
│    └─ gm.recompile() → 生成优化后的 Python code                  │
└─────────────────────────────────────────────────────────────────┘
```

**一句话总结**: 模型代码只保留**纯 PyTorch unfused baseline**, `torch.compile` 捕获 FX 图后,
7 个注册的 pass 进行 pattern match + rewrite, 将多 kernel 链替换为单个 fused kernel 调用。

---

## 2. 核心设计理念 — DSV4-style strip

传统 eager fusion 方式:

```python
# 旧: 模型代码中到处充斥 if/elif/else 分支
if self._fuse_sigmoid_mul_quant and attn_output.dim() == 2:
    fp8_out, scale = sigmoid_mul_fp8_quant_fwd(attn_output, gate, ...)
    output = self.o_proj(fp8_out, input_scales=scale)
elif self._fuse_kernels_enabled:
    attn_output = self.sigmoid_mul(attn_output, gate)
    output = self.o_proj(attn_output)
else:
    attn_output = attn_output * torch.sigmoid(gate)
    output = self.o_proj(attn_output)
```

DSV4-style strip ��:

```python
# 新: 模型代码只保留 unfused baseline
attn_output = attn_output * torch.sigmoid(gate)
output = self.o_proj(attn_output)
# GraphFX pass 在 trace 时自动识别上面的 pattern, 重写为 fused kernel
```

**好处**:
- 模型代码与 fusion 策略解耦 — 新增 fuse kernel 不修改模型文件
- 每个 pass 可独立 enable/disable, 按需灰度
- 跨子图融合 (cross-graph fusion) 在 eager 模式下不可能实现, GraphFX 可以
- 集中化的可观测性 (hit/miss 统计)

---

## 3. 框架基础设施

### 3.1 fusion_registry.py — 注册中心与编译后端

**核心数据结构**:

```python
@dataclass(frozen=True)
class GraphFxFusionPass:
    name: str                              # 如 "add_rmsnorm_fp8_quant_fx"
    pass_fn: Callable[[GraphModule], GraphModule]  # 实际的重写函数
    priority: int                          # 越小越先执行
    env_gate: str                          # 环境变量开关名
```

**Pass 注册** — `register_graphfx_fusion_pass()`:
- 幂等 (同 name 不会重复注册)
- 自动按 priority 排序

**编译后端** — `graphfx_fusion_backend(gm, example_inputs, *, label)`:
1. 按 priority 顺序逐个运行已注册的 pass
2. 统计每个 pass 的 hit/miss 计数
3. 调用 `gm.recompile()` 重新生成 Python code
4. 返回修改后的 `GraphModule`

**Custom DCE** — `eliminate_dead_code_preserving_graphfx_side_effects(gm)`:
- 标准 `graph.eliminate_dead_code()` 会把只有 side-effect (如 in-place mutation) 没有返回值用户
  的节点删掉。此函数在 DCE 前给 mutating 节点加 dummy 引用, DCE 后移除
- 受保护的 mutating 节点列表 `_MUTATING_LEAF_TARGETS`:
  ```
  fused_add_rmsnorm, fused_add_rmsnorm_mutating, rmsnorm_mutating,
  strided_rmsnorm_consumer, strided_producer_token,
  sigmoid_gate_scale_add_triton,
  fused_qk_rope_cat_cache_mla, fused_qk_rope_quant,
  indexer_k_quant_and_cache
  ```

**Dynamo 配置** — `_configure_dynamo_for_graphfx()`:
```python
torch._dynamo.config.dynamic_shapes = True
torch._dynamo.config.assume_static_by_default = False
torch._dynamo.config.cache_size_limit = 128
torch._dynamo.config.capture_scalar_outputs = True
```

### 3.2 graphfx_injector.py — 安装入口

`maybe_install_graphfx_fusions(py_model)` 做两件事:

**A. 主编译边界**: 把 `py_model.forward` 包装为 `torch.compile(backend=graphfx_fusion_backend)`:

```python
_compile_callable(py_model, "forward", label="py_model_forward")
```

包装器在每次调用前:
1. 调用 `_mark_dynamic_inputs()` — 对 `input_ids`, `position_ids`, `cu_seqlens` 等字段
   标记 dynamic dim, 避免 Dynamo 因 token 数变化触发 recompile
2. 调用 `ensure_graphfx_fusions_registered()` — 幂等安装所有 custom_op 和 pass

**B. Indexer 子编译边界**: 遍历 `py_model` 所有子模块, 对每个 `Indexer` 实例:
```python
_compile_callable(indexer, "_get_logits_head_gate",  label=f"indexer_logits_head_gate_L{i}")
_compile_callable(indexer, "_fused_forward_decode",  label=f"indexer_fused_decode_L{i}")
```

为什么需要子编译边界? 因为 `MlaAttention._run_sparse_indexer` 被 compile-disable 了
(含 pybind KV cache 写入等不可 trace 的操作), 但 `_get_logits_head_gate` 和
`_fused_forward_decode` 是纯 PyTorch/Triton 可以被 trace, 所以需要单独包装。

### 3.3 quant_provenance.py — 跨子图张量追踪

Dynamo 在遇到 graph break 时, 会把一段连续的 Python 代码切成多个 FX 子图。如果 activation
op (如 silu_and_mul) 在子图 A, 而 fp8 quant 在子图 B, 单图 pass 无法匹配。

**解决方案**: 两套 runtime registry, 用张量 identity 做 key:

#### Registry 1: Quant Provenance

```
BF16 activation tensor  ──→  (fp8_tensor, scale_tensor)
```

- **Producer** (在子图 A 的 pass 中插入):
  `remember_quant(bf16_result, fp8, scale)` — 三重 key 存储

- **Consumer** (在 `CudaFp8GEMMLinear.forward` 中查找):
  `lookup_quant(input)` → 命中则跳过重新量化, 直接用缓存的 (fp8, scale)

三重 key 策略:
1. `id(tensor)` — 最快, 但 Python 可能复用 id
2. `(data_ptr, shape, stride, dtype, device)` — 处理 view/reshape
3. `(data_ptr, numel, last_dim, dtype, device)` — 宽松匹配

#### Registry 2: Strided Provenance

```
.contiguous() 输出  ──→  原始 strided source tensor
```

用于 `strided_rmsnorm_fp8_quant_pass`:
- `remember_strided(contig, strided_source)` — 在 `_strided_contig()` helper 中调用
- `lookup_strided(contig)` — 在跨图 consumer 中查找

两个 registry 都:
- 最大 4096 条, FIFO eviction
- 用 `weakref` 持有 tensor, 防止内存泄漏
- 所有函数标记 `@torch.compiler.disable`, Dynamo 不会 inline

### 3.4 _pass_helpers.py — FX 节点匹配工具集

所有 pass 共享的 FX 节点操作原语:

| 函数 | 用途 |
|---|---|
| `target_name(target)` | 获取 op 名称 (处理 `OpOverload` 和普通函数) |
| `is_call_function(node, name)` | 节点是否为指定的 `call_function` |
| `is_call_method(node, name)` | 节点是否为指定的 `call_method` |
| `is_layout_only_node(node)` | 是否为 `.contiguous()` / `.reshape()` / `.view()` (透传节点) |
| `unwrap_layout_only(node)` | 穿透 layout-only 链取到实际值节点 |
| `static_shape(node)` / `static_last_dim(node)` | 从 `node.meta["tensor_meta"]` 取静态形状 |
| `is_quant_node(node)` | 是否为 `sgl_per_token_group_quant_fp8` 调用 |
| `quant_contract_ok(node)` | 验证 fp8 quant 参数满足 DeepGEMM 契约 |
| `first_quant_consumer_of(node)` | DFS 查找第一个 fp8 quant consumer |
| `all_users_are_layout_or_output_only(node)` | 是否所有 user 都是 layout/output — producer 模式判定 |
| `replace_quant_uses(quant_node, q, s)` | 替换 `getitem(quant, 0/1)` 的所有用户 |

---

## 4. 七个 FX Pass 详解

### 4.1 add_rmsnorm_fp8_quant_fx

| 属性 | 值 |
|---|---|
| 文件 | `add_rmsnorm_fp8_quant_pass.py` + `add_rmsnorm_runtime.py` |
| 优先级 | 10 (最先执行) |
| 环境变量 | `GRAPHFX_FUSED_ADD_RMSNORM_FP8_QUANT` |
| 目标模型层 | `GenericMoeDecoderLayer.forward` 中 `input_layernorm` / `post_attention_layernorm` |
| 跨图模式 | Producer + Consumer |

**匹配 pattern**:
```
                ┌── residual ──┐
                ▼              │
fused_add_rmsnorm_mutating(hidden, residual, weight, eps, stream)
                │
          [layout-only views]
                │
                ▼
sgl_per_token_group_quant_fp8(hidden, group=128, col_major=True, tma=True)
                │
          ┌─────┴─────┐
    getitem(0)=fp8  getitem(1)=scale
```

**重写为** (无额外 bf16 consumer):
```python
fp8, scale = fused_add_rmsnorm_fp8_quant(hidden, residual, weight, eps=...,
                                          group_size=128, scale_ue8m0=...)
```

**重写为** (有额外 bf16 consumer, 如 Indexer 读 hidden_states):
```python
bf16, fp8, scale = fused_add_rmsnorm_fp8_quant_with_bf16_output(
    hidden, residual, weight, eps=..., group_size=128, scale_ue8m0=...)
```

**跨图 Producer** — 当 `fused_add_rmsnorm_mutating` 的输出仅流向 `output` 节点:
```python
# 子图 A 重写为:
hidden = graphfx_fused_add_rmsnorm_producer_token(hidden, residual, weight, eps)
# 运行时: 做 rmsnorm, 然后存 (fp8, scale) 到 _TOKEN_REGISTRY
```

**跨图 Consumer** — 当 `sgl_per_token_group_quant_fp8` 的输入是 `placeholder`:
```python
# 子图 B 重写为:
fp8, scale = graphfx_fused_add_rmsnorm_fp8_quant_from_provenance(x, ...)
# 运行时: 查 _TOKEN_REGISTRY, 命中→返回缓存, 未命中→fallback quant
```

**约束**:
- hidden last-dim 必须在支持的维度集合中:
  `{1024, 1536, 2048, 2560, 3072, 3584, 4096, 5120, 6144, 7168, 8192}`

---

### 4.2 strided_rmsnorm_fp8_quant_fx

| 属性 | 值 |
|---|---|
| 文件 | `strided_rmsnorm_fp8_quant_pass.py` |
| 优先级 | 15 |
| 环境变量 | `GRAPHFX_FUSED_STRIDED_RMSNORM_FP8_QUANT` |
| 目标模型层 | `MlaAttention.forward` 中 `q_a_layernorm` / `kv_a_layernorm` |
| 跨图模式 | Producer + Consumer (strided registry) |

**背景**: MLA attention 中, `torch.split` 产生 strided view, 然后:
```python
q_c = self.q_a_layernorm(_strided_contig(q))        # q 是 split 出来的 strided view
compressed_kv = self.kv_a_layernorm(_strided_contig(compressed_kv))
```
`_strided_contig` 做 `.contiguous()` 并调用 `remember_strided(contig, strided)`.

由于 `RMSNorm.forward` 内部有 `torch.cuda.current_stream().cuda_stream` 导致 graph break,
`.contiguous()` 和 `rmsnorm_mutating` 通常在不同子图中。

**同子图匹配 pattern**:
```
split(fused_qkv)
    │
  getitem(split, i)  ← strided view
    │
  .contiguous()
    │
  rmsnorm_mutating(output, contig, weight, eps, stream)
```

**重写为** (bf16 only):
```python
result = fused_strided_rmsnorm(strided_view, weight, eps)
```

**重写为** (有 fp8 quant 跟随):
```python
bf16, fp8, scale = fused_strided_rmsnorm_per_token_fp8_quant_with_bf16_output(
    strided_view, weight, eps, group_size=128, scale_ue8m0=...)
```

**跨图 Producer** — `.contiguous()` 结果只流向 `output`:
```python
token = strided_producer_token(contig, strided_src)
# 运行时: remember_strided(contig, strided_src), return contig
```

**跨图 Consumer** — `rmsnorm_mutating` 输入是 `placeholder`:
```python
strided_rmsnorm_consumer(output, contig_ph, weight, eps, stream)
# 运行时: lookup_strided(contig) → 命中→ fused_strided_rmsnorm
#                                   未命中→ fallback pybind rmsnorm
```

**split 检测** (`_is_from_split`):
接受两种 Dynamo 降低形式:
- `getitem(split_node, int_index)`
- `getitem(tensor, (slice, slice, slice(...)))` — 高维切片

---

### 4.3 silu_and_mul_fp8_quant_fx

| 属性 | 值 |
|---|---|
| 文件 | `silu_and_mul_fp8_quant_pass.py` |
| 优先级 | 20 |
| 环境变量 | `GRAPHFX_FUSED_SILU_AND_MUL_FP8_QUANT` |
| 目标模型层 | `DenseMLP.forward` |
| 跨图模式 | Producer only |

**匹配 pattern**:
```
rtp_llm_graphfx::silu_and_mul(gate_up_proj_output)
    │
sgl_per_token_group_quant_fp8(activated, group=128, col_major=True, tma=True)
```

**重写为**:
```python
fp8, scale = silu_and_mul_per_token_group_fp8_quant_dense_packed_fwd(
    up, quant_group_size=128, scale_ue8m0=...)
```

**约束**: `up` last-dim 必须被 256 整除。

**跨图 Producer** — silu_and_mul 输出只流向 `output`:
```python
result = graphfx_silu_and_mul_producer_token(up, scale_ue8m0=...)
# 运行时: silu_and_mul → fp8 quant → remember_quant(result, fp8, scale)
#         return bf16 result
# 下游 CudaFp8GEMMLinear.forward 通过 lookup_quant 拿到 (fp8, scale)
```

---

### 4.4 sigmoid_mul_fp8_quant_fx

| 属性 | 值 |
|---|---|
| 文件 | `sigmoid_mul_fp8_quant_pass.py` |
| 优先级 | 25 |
| 环境变量 | `GRAPHFX_FUSED_SIGMOID_MUL_FP8_QUANT` |
| 目标模型层 | `CausalAttention.forward` (Qwen3.5/Qwen3-Next attn_output gate) |
| 跨图模式 | Producer only |

**匹配 pattern** (两种形式):

形式 1 — 纯 PyTorch:
```
sigmoid_node = torch.sigmoid(gate)
mul_node = attn_output * sigmoid_node   (或 sigmoid_node * attn_output)
    │
sgl_per_token_group_quant_fp8(mul_result)
```

形式 2 — 已有 inplace kernel:
```
sigmoid_mul_inplace_triton(attn, gate)  /  SigmoidMulInplace(attn, gate)
    │
sgl_per_token_group_quant_fp8(result)
```

**重写为**:
```python
fp8, scale = sigmoid_mul_fp8_quant_fwd(attn, gate,
                                        quant_group_size=128, scale_ue8m0=...)
```

**约束**: `attn_node` last-dim 被 128 整除。

**跨图 Producer**:
```python
result = graphfx_sigmoid_mul_producer_token(attn, gate, scale_ue8m0=...)
# 运行时: attn * sigmoid(gate) → fp8 quant → remember_quant
```

---

### 4.5 rmsnorm_gated_fp8_quant_fx

| 属性 | 值 |
|---|---|
| 文件 | `rmsnorm_gated_fp8_quant_pass.py` |
| 优先级 | 15 |
| 环境变量 | `GRAPHFX_FUSED_RMSNORM_GATED_FP8_QUANT` |
| 目标模型层 | `Qwen3NextGatedDeltaNet` 的 `self.norm` (gated RMSNorm + out_proj) |
| 跨图模式 | Producer only |

**匹配 pattern**:
```
layer_norm_fwd(x, weight, bias=None, eps=..., z=gate,
               is_rms_norm=True, norm_before_gate=True, num_heads=N)
    │
  getitem(result, 0)  ← (out, mean, rstd) tuple 取第一个
    │
sgl_per_token_group_quant_fp8(normed, group=128)
```

**重写为**:
```python
fp8, scale = fused_rmsnorm_gated_fp8_quant(
    x, gate, weight, eps, num_heads=N,
    quant_group_size=128, scale_ue8m0=...)
```

**约束**: 必须有 `num_heads` kwarg (由 Qwen3-Next 代码线程进来)。

**跨图 Producer**:
```python
result = graphfx_rmsnorm_gated_producer_token(x, gate, weight, eps=..., scale_ue8m0=...)
```

---

### 4.6 indexer_logits_head_gate_fx

| 属性 | 值 |
|---|---|
| 文件 | `indexer_logits_head_gate_pass.py` |
| 优先级 | 12 |
| 环境变量 | `GRAPHFX_FUSED_INDEXER_LOGITS_HEAD_GATE` |
| 目标模型层 | `Indexer._get_logits_head_gate` (DSA sparse attention) |
| 跨图模式 | 无 (单子图, 通过子编译边界保证) |

**背景**: `Indexer._get_logits_head_gate` 计算 sparse attention 的 top-k 权重:
```python
scale = self.softmax_scale * self.weights_scale
x_f32 = x.contiguous().float()
weight = self.weights_proj.weight.float()
weights = (x_f32 @ weight.T).unsqueeze(-1) * q_scale * scale
```

这是一个小型 GEMV (hidden_dim → n_heads), 可以用单个 Triton kernel 替代。

**匹配 pattern** (从终端 `mul` 节点反向追踪):
```
mul(                                          ← terminal_mul
    mul(                                      ← inner_mul
        unsqueeze(                            ← unsqueeze
            matmul(x_f32, weight_T),          ← matmul
            dim=-1
        ),
        q_scale                               ← q_scale
    ),
    scale_const                               ← float 常量或 placeholder
)
```

反向追踪辅助:
- `x_bf16 = _unwrap_x_to_bf16(x_f32)`: 穿透 `to(float32)` 和 `.contiguous()`
- `weight_bf16 = _unwrap_weight_bf16(weight_T)`: 穿透 `.T` 和可选的 `to(float32)`

**重写为**:
```python
result = fused_logits_head_gate(x_bf16, q_scale, weight_bf16, scale_const)
```

**子编译边界**: 因为 `_run_sparse_indexer` 被 compile-disable, `_get_logits_head_gate`
需要单独的 `torch.compile` 边界才能被 trace。由 `graphfx_injector._install_subboundary_for_indexer`
安装。

**精度说明**: fused kernel 中 decode 路径 (T=1) 改为 cuBLAS GEMV 而非 Triton tree-reduce,
以避免 fp32 accumulation diff 翻转 sparse top-k 选择。

---

### 4.7 moe_shared_expert_sigmoid_gate_add_fx

| 属性 | 值 |
|---|---|
| 文件 | `moe_shared_expert_sigmoid_gate_add_pass.py` |
| 优先级 | 18 |
| 环境变量 | `GRAPHFX_FUSED_MOE_SHARED_EXPERT_SIGMOID_GATE_ADD` |
| 目标模型层 | `GenericMoeLayer.forward` (MoE shared expert combine) |
| 跨图模式 | 无 (同子图 only) |

**匹配 pattern**:
```
experts_output + (sigmoid(gate_output) * shared_expert_output)
```
或操作数交换形式。anchor 节点是外层 `add`。

**重写为**:
```python
sigmoid_gate_scale_add_triton(gate, shared, experts)
# in-place mutating experts, 返回 experts
```

**注意**: 当 TP size > 1 且需要 `all_reduce` 时, 模型代码不走此分支
(见 `generic_moe.py` 的 TP 条件), 因此 pass 不会错误匹配。

---

## 5. Custom Op 包装机制

Dynamo 无法 trace pybind 实现的 C++ op (如 `rtp_llm_ops.fused_add_rmsnorm`), 需要包装为
`torch.library.custom_op`, 提供 `_fake` 实现让 Dynamo 做 shape inference。

**6 个 custom_op wrapper**:

| Custom Op 名称 | 包装的原始 Op | mutates_args |
|---|---|---|
| `rtp_llm_graphfx::fused_add_rmsnorm_mutating` | `rtp_llm_ops.fused_add_rmsnorm` | `("hidden_states", "residual")` |
| `rtp_llm_graphfx::rmsnorm_mutating` | `rtp_llm_ops.rmsnorm` | `("output",)` |
| `rtp_llm_graphfx::silu_and_mul` | `FusedSiluAndMul.forward` | `()` |
| `rtp_llm_graphfx::sgl_per_token_group_quant_fp8` | `sgl_per_token_group_quant_fp8` | `()` |
| `rtp_llm_graphfx::fused_qk_rope_cat_cache_mla` | `fused_qk_rope_cat_cache_mla` | `("q", "k_pe", "kv_cache")` |
| `rtp_llm_graphfx::fused_qk_rope_quant` | `fused_qk_rope_quant` | `()` |

包装流程:
1. `_build_*_custom_op()` — 创建 `torch.library.custom_op`, 注册 `_impl` 和 `_fake`
2. `install_compile_friendly_*_wrapper()` — 用 monkey-patch 替换原始函数, 在所有
   `sys.modules` 引用者中也做替换; 调用 `_dynamo_allow_in_graph` 让 Dynamo
   把 wrapper 当作 opaque leaf node

---

## 6. 跨子图融合 (Cross-graph Fusion)

Dynamo 在遇到不可 trace 的操作时会 graph break, 导致 activation op 和下游 fp8 quant
分属不同子图。跨子图融合是 GraphFX 相比 eager fusion 的独特能力。

### 6.1 通用 Quant Provenance 机制

```
┌──────────────────────┐         ┌──────────────────────┐
│    子图 A (Producer)  │         │    子图 B (Consumer)  │
│                      │         │                      │
│  activation_op(x)    │         │  placeholder: y      │
│       │              │  tensor │       │              │
│  producer_token(y)   │ ──id──→ │  lookup_quant(y)     │
│    - compute fp8     │         │    - hit → (fp8, s)  │
│    - remember(y,f,s) │         │    - miss → fallback │
│    - return y (bf16) │         │                      │
└──────────────────────┘         └──────────────────────┘
```

使用此机制的 pass: `silu_and_mul`, `sigmoid_mul`, `rmsnorm_gated`, `add_rmsnorm`

### 6.2 Strided Provenance 机制

```
┌──────────────────────┐         ┌──────────────────────┐
│  子图 A (.contiguous) │         │  子图 B (rmsnorm)     │
│                      │         │                      │
│  split → strided     │  tensor │  placeholder: contig │
│  contig = .contig()  │ ──id──→ │  lookup_strided(c)   │
│  remember(c, strided)│         │    → strided source  │
│  return contig       │         │  fused_strided_rms   │
│                      │         │    norm(strided,w,e)  │
└──────────────────────┘         └──────────────────────┘
```

仅 `strided_rmsnorm_fp8_quant_pass` 使用。

### 6.3 Add+RMSNorm Token Registry 机制

与通用 Quant Provenance 类似, 但存储更丰富的状态 (含 weight, eps 等), 因为
fused_add_rmsnorm 需要原始参数才能做 "recompute" 模式。

两种子模式 (由 `GRAPHFX_FUSED_ADD_RMSNORM_PRECOMPUTE_FP8` 控制):
- **默认 (recompute)**: producer 只做 rmsnorm, consumer 做 fp8 quant
- **precompute**: producer 一次做完 rmsnorm + fp8 quant, consumer 直接取缓存

---

## 7. Compile-disable 清单

`fusion_registry.install_graphfx_compile_disable_wrappers()` 对以下方法施加
`@torch.compiler.disable`, 使 Dynamo 在这些点产生 graph break:

| 类别 | 方法列表 |
|---|---|
| Debug dump | `dump_fuse_tensors` |
| FMHA prepare | `XQAImpl.prepare`, `TRTLLMGenImpl.prepare`, `FlashInferPrefillImpl.prepare`, `TRTImpl.prepare`, `HeadWisePrefillImpl.prepare`, `HeadWiseDecodeImpl.prepare` 等 |
| FMHA CP 实现 | `CpPrefillFlashAttnImpl.*` |
| KV cache 写入 | `KvCacheWriteOp.forward` |
| MLA 稀疏分支 | `MlaAttention._run_sparse_indexer` |
| SparseMLA | `SparseMlaImpl.prepare`, `_apply_input_bmm`, `_apply_output_bmm`, `prepare_cuda_graph` |
| Indexer 辅助 | `Indexer._prefill_cp_enabled`, `Indexer._is_sparse_prefill_cp` |
| FP8 线性层 | `CudaFp8DeepGEMMLinear.forward` |

这些方法包含 pybind C++ 调用、KV cache 操作、CUDA stream 同步等 Dynamo 无法 trace 的操作。

---

## 8. 开关体系

### 主开关

| 环境变量 | 默认值 | 作用 |
|---|---|---|
| `ENABLE_GRAPHFX_FUSION` | `0` (关) | 总开关, 决定是否安装 GraphFX |
| `HWKernelConfig.enable_fuse_kernels` | `True` | 预设主开关, 为 False 时跳过 GraphFX 安装 |

### 各 pass 独立开关

每个 pass 有两个粒度:
- `{ENV_GATE}=1` — 在总开关关闭时单独启用此 pass
- `{ENV_GATE}_DISABLE=1` — 在总开关开启时单独禁用此 pass

| Pass | ENV_GATE |
|---|---|
| add_rmsnorm_fp8_quant_fx | `GRAPHFX_FUSED_ADD_RMSNORM_FP8_QUANT` |
| strided_rmsnorm_fp8_quant_fx | `GRAPHFX_FUSED_STRIDED_RMSNORM_FP8_QUANT` |
| silu_and_mul_fp8_quant_fx | `GRAPHFX_FUSED_SILU_AND_MUL_FP8_QUANT` |
| sigmoid_mul_fp8_quant_fx | `GRAPHFX_FUSED_SIGMOID_MUL_FP8_QUANT` |
| rmsnorm_gated_fp8_quant_fx | `GRAPHFX_FUSED_RMSNORM_GATED_FP8_QUANT` |
| indexer_logits_head_gate_fx | `GRAPHFX_FUSED_INDEXER_LOGITS_HEAD_GATE` |
| moe_shared_expert_sigmoid_gate_add_fx | `GRAPHFX_FUSED_MOE_SHARED_EXPERT_SIGMOID_GATE_ADD` |

### 调试/观测环境变量

| 环境变量 | 作用 |
|---|---|
| `GRAPHFX_COMPILE_STATS=1` | 打印各 pass 的 hit/miss 统计 |
| `GRAPHFX_MISS_LOG=1` | 打印未命中原因 |
| `GRAPHFX_DUMP_GRAPHS=1` | 输出所有子图到日志文件 |
| `GRAPHFX_FUSED_ADD_RMSNORM_PRECOMPUTE_FP8=1` | add_rmsnorm 跨图 producer 预计算 fp8 |

### 开关优先级

```
enable_fuse_kernels=False → 不安装 GraphFX (纯 baseline)
     ↓ True
ENABLE_GRAPHFX_FUSION=0  → 不安装 GraphFX (原始模型, 无 fusion)
     ↓ =1
各 pass 按 ENV_GATE 单独控制:
  GRAPHFX_*=1         → 启用 (总开关 off 时的 opt-in)
  GRAPHFX_*_DISABLE=1 → 禁用 (总开关 on 时的 opt-out)
```

---

## 9. 模型代码改造点

DSV4-style strip 改造涉及的模型文件及其变更:

### 9.1 mla_attention.py — MlaAttention

**改前** (eager fusion):
```python
# 3 种模式: fp8_dual / bf16 / off
if self._fuse_q_a_norm_mode == "fp8_dual":
    q_c, q_c_fp8, q_c_scale = fused_strided_rmsnorm_per_token_fp8_quant_with_bf16_output(...)
    q = self.q_b_proj(q_c_fp8, input_scales=q_c_scale)
elif self._fuse_q_a_norm_mode == "bf16":
    q_c = fused_strided_rmsnorm(q, ...)
    q = self.q_b_proj(q_c)
else:
    q_c = self.q_a_layernorm(q.contiguous())
    q = self.q_b_proj(q_c)
```

**改后** (pure baseline):
```python
q_c = self.q_a_layernorm(_strided_contig(q))
q = self.q_b_proj(q_c)
```

删除所有 `_fuse_kv_a_norm`, `_fuse_q_a_norm_mode` flag 和对应的 `CudaFp8GEMMLinear`
类型检查。增加 `_strided_contig` helper 调用 `remember_strided` 做跨图 provenance。

### 9.2 causal_attention.py — CausalAttention

**改前**:
```python
if self._fuse_sigmoid_mul_quant and attn_output.dim() == 2:
    fp8_out, scale = sigmoid_mul_fp8_quant_fwd(attn_output, gate, ...)
    output = self.o_proj(fp8_out, input_scales=scale)
elif self._fuse_kernels_enabled:
    attn_output = self.sigmoid_mul(attn_output, gate)
    output = self.o_proj(attn_output)
else:
    attn_output = attn_output * torch.sigmoid(gate)
    output = self.o_proj(attn_output)
```

**改后**:
```python
attn_output = attn_output * torch.sigmoid(gate)
output = self.o_proj(attn_output)
```

删除 `SigmoidMulInplace`, `CudaFp8GEMMLinear`, `sigmoid_mul_fp8_quant_fwd` 导入和所有
flag 初始化。

### 9.3 dense_mlp.py — DenseMLP

**改前**:
```python
if self._fuse_silu_quant and up.dim() == 2:
    fp8_out, scale = silu_and_mul_per_token_group_fp8_quant_dense_packed_fwd(up.contiguous(), ...)
    output = self.down_proj(fp8_out, input_scales=scale)
else:
    activated = self.act_fn(up)
    output = self.down_proj(activated)
```

**改后**:
```python
activated = self.act_fn(up)
output = self.down_proj(activated)
```

### 9.4 generic_moe.py — GenericMoeDecoderLayer

**改前**: 40+ 行 fuse flag 初始化 + 60+ 行 forward 中的 if/elif/else 链。

**改后**: 删除所有 `_fuse_input_norm_quant`, `_fuse_post_norm_quant`,
`_fuse_post_norm_quant_moe` flag 和对应的 `fused_add_rmsnorm_fp8_quant*` 调用。
forward 保留纯 `RMSResNorm + linear` 链。

MoE shared expert combine:
```python
# 改前
self.sigmoid_gate_scale_add(gate_output, shared_expert_output, experts_output)

# 改后
experts_output = experts_output + (torch.sigmoid(gate_output) * shared_expert_output)
```

### 9.5 qwen3_next.py — Qwen3NextGatedDeltaNet

**改前**: `_fuse_norm_quant` flag + `fused_rmsnorm_gated_fp8_quant(...)` 分支。

**改后**: 只保留 `self.norm(x, z)` + `self.out_proj(x)` baseline。

### 9.6 indexer.py — Indexer

**改前**: `_get_logits_head_gate` 中有 `if self._fuse_logits_head_gate:` eager 分支
直接调用 `fused_logits_head_gate(x, q_scale, weight, scale)`。

**改后**: 删除 eager 分支, 只保留 unfused fp32 baseline
`(x_f32 @ weight.T).unsqueeze(-1) * q_scale * scale`。
`_fuse_logits_head_gate` flag 仅用于 init 时预 contiguify weight (一次性成本)。

### 9.7 fp8_gemm_linear.py — CudaFp8GEMMLinear

新增两个 GraphFX 关键路径:

1. `lookup_quant(input)` — cross-graph consumer, 查找 producer token 存储的 (fp8, scale)
2. `torch.compiler.is_compiling()` 时显式 emit `sgl_per_token_group_quant_fp8(input, ...)` —
   保持 quant 在同一 FX 子图内, 让 pass 能匹配 `activation → quant` pattern

---

## 10. 数据流全景图

以 GLM5 (DeepSeek-V3.2) 一个 MoE decoder layer 的 forward 为例:

```
hidden_states, residual
        │
   ┌────▼────┐
   │ input_   │  add_rmsnorm_fp8_quant_fx
   │ layernorm│  fused_add_rmsnorm_mutating → sgl_quant_fp8
   └────┬────┘
        │ normed_hidden (bf16 + fp8)
   ┌────▼────┐
   │ MLA     │
   │ Attn    │
   │         │
   │ split → │  strided_rmsnorm_fp8_quant_fx
   │ q_a_ln  │  fused_strided_rmsnorm(strided → contiguous + rmsnorm)
   │         │
   │ split → │  strided_rmsnorm_fp8_quant_fx
   │ kv_a_ln │  (同上)
   │         │
   │ indexer  │  indexer_logits_head_gate_fx  (子编译边界)
   │ ._get_  │  fused_logits_head_gate(x @ W.T * q_scale * scale)
   │ logits..│
   │         │
   │ fmha →  │
   │ o_proj   │
   └────┬────┘
        │ attn_output
   ┌────▼────┐
   │ post_   │  add_rmsnorm_fp8_quant_fx
   │ attn_ln │  (同 input_layernorm)
   └────┬────┘
        │ normed_hidden (bf16 + fp8)
   ┌────▼────┐
   │ MoE     │
   │ Layer   │
   │         │
   │ shared_ │
   │ expert  │
   │ (Dense  │  silu_and_mul_fp8_quant_fx
   │  MLP)   │  silu_and_mul → sgl_quant_fp8
   │         │
   │ experts │  (MoE routing, 不在 FX 范围)
   │         │
   │ combine │  moe_shared_expert_sigmoid_gate_add_fx
   │         │  experts + sigmoid(gate) * shared → sigmoid_gate_scale_add
   └────┬────┘
        │
   next layer
```

---

## 11. 文件清单

### 框架基础设施

| 文件 | 行数 | 职责 |
|---|---|---|
| `fusion_registry.py` | ~1800 | Pass 注册, custom_op wrapper, Dynamo 配置, 编译后端 |
| `graphfx_injector.py` | ~270 | 安装入口, 主/子编译边界, dynamic dim 标记 |
| `quant_provenance.py` | ~250 | 跨子图张量追踪 (quant + strided 两套 registry) |
| `_pass_helpers.py` | ~245 | FX 节点匹配/操作共享工具集 |
| `add_rmsnorm_runtime.py` | ~336 | add_rmsnorm 跨图 producer/consumer 运行时函数 |
| `__init__.py` | ~19 | 包入口, re-export 7 个 register 函数 |
| `graphfx_compare.md` | ~555 | 架构设计文档 (中文) |

### 7 个 FX Pass

| 文件 | 行数 | 优先级 | 目标层 | 跨图 |
|---|---|---|---|---|
| `add_rmsnorm_fp8_quant_pass.py` | ~631 | 10 | DecoderLayer norm | P+C |
| `indexer_logits_head_gate_pass.py` | ~303 | 12 | Indexer GEMV | - |
| `strided_rmsnorm_fp8_quant_pass.py` | ~403 | 15 | MLA q_a/kv_a norm | P+C |
| `rmsnorm_gated_fp8_quant_pass.py` | ~280 | 15 | Qwen3-Next gated norm | P |
| `moe_shared_expert_sigmoid_gate_add_pass.py` | ~183 | 18 | MoE shared expert | - |
| `silu_and_mul_fp8_quant_pass.py` | ~229 | 20 | DenseMLP activation | P |
| `sigmoid_mul_fp8_quant_pass.py` | ~254 | 25 | CausalAttn gate | P |

### 测试文件

| 文件 | 测试内容 |
|---|---|
| `test/test_add_rmsnorm_fp8_quant_pass.py` | 同图 + 跨图 add_rmsnorm |
| `test/test_add_rmsnorm_cross_graph.py` | 跨图 producer/consumer 端到端 |
| `test/test_silu_and_mul_fp8_quant_pass.py` | silu_and_mul 同图 + producer |
| `test/test_sigmoid_mul_fp8_quant_pass.py` | sigmoid_mul 同图 + producer |
| `test/test_rmsnorm_gated_fp8_quant_pass.py` | rmsnorm_gated 同图 + producer |
| `test/test_graphfx_injector.py` | injector 安装 + dynamic dim 标记 |
| `test/graphfx_fusion_test_utils.py` | 测试共享工具 |

---

## 附录: Pass 执行顺序

```
Priority 10: add_rmsnorm_fp8_quant_fx     (最先, 因为它改写 rmsnorm 节点, 可能影响 strided pass)
Priority 12: indexer_logits_head_gate_fx   (独立子图, 不与其他 pass 冲突)
Priority 15: strided_rmsnorm_fp8_quant_fx  (在 add_rmsnorm 之后, 避免竞争 rmsnorm 节点)
Priority 15: rmsnorm_gated_fp8_quant_fx    (独立 pattern, 与 strided 不冲突)
Priority 18: moe_shared_expert_*_fx        (在 norm pass 之后, 依赖 norm 已处理完)
Priority 20: silu_and_mul_fp8_quant_fx     (activation pass, 低优先级)
Priority 25: sigmoid_mul_fp8_quant_fx      (activation pass, 最后)
```

同优先级的 pass 按注册顺序执行, 但设计上保证同优先级 pass 匹配的 pattern 不重叠。
