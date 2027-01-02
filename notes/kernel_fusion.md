# Kernel fusion：把多个 kernel 合成一个

实验代码：`benchmark/experiments/x4_kernel_fusion.py`。**引擎没有使用融合**，这里只记录做法和效果。

相关笔记：CUDA graph 见 [cuda_graph.md](cuda_graph.md)。

## 结论

- CUDA graph 让**下发**变快，kernel 数量不变；fusion 让 **kernel 变少**。两者可以叠加。
- Python 层面最简单的做法是对小函数用 `torch.compile`，它会生成融合后的 kernel。
- 只融合 RMSNorm 和 RoPE，每步 kernel 从 1785 个降到 658 个。加上 CUDA graph，单请求 decode 从 3.34 ms 降到 2.07 ms。
- 只融合、不用图，反而变慢：10.70 → 16.41 ms。

## 1. 为什么有这么多 kernel

PyTorch eager 模式下，基本上每个算子就是一个 kernel。以 RMSNorm 为例：

```python
x32 = x.to(torch.float32)                                             # 1 个
x32 = x32 * torch.rsqrt(x32.pow(2).mean(-1, keepdim=True) + eps)      # 5 个
return weight * x32.to(x.dtype)                                       # 2 个
```

一共 8 个。每个 kernel 都要下发一次，还要把中间结果写回显存，下一个再读出来。融合以后，一个 kernel 读一次 `x`，在寄存器里算完，只写最后的结果。

Qwen3 每层有 4 个 RMSNorm，RoPE 也由十几个小算子组成，这两处占了大部分 kernel，所以先融合它们。

## 2. 三种做法

| 做法 | 怎么写 | 特点 |
|---|---|---|
| `torch.compile` 小函数 | 一行，见第 3 节 | 简单；自动融合逐元素算子，matmul 和 attention 一般不会合进去 |
| 调用现成的融合 kernel | 例如 FlashInfer 的 attention，本项目已在用 | 最快，但只有常见的算子有 |
| 自己写 kernel | Triton 或 CUDA | 最灵活，工作量最大；SGLang 有一部分 attention 是用 Triton 写的 |

FlashInfer 的 attention 本身就是一种融合：查页表、读 KV、点积、softmax、加权求和都在一个 kernel 里。

## 3. 用 `torch.compile` 融合

把计算写成只依赖 tensor 的纯函数，再编译：

```python
def rms_norm(x, weight, eps):
    x32 = x.to(torch.float32)
    x32 = x32 * torch.rsqrt(x32.pow(2).mean(-1, keepdim=True) + eps)
    return weight * x32.to(x.dtype)

norm_c = torch.compile(rms_norm, dynamic=True)     # dynamic：bs 变化时尽量不重新编译
```

`torch.compile` 分两步：Dynamo 把 Python 函数变成计算图，Inductor 把相邻的逐元素算子合并，生成 Triton kernel。

只编译小函数，不编译整个模型：attention 后端有页表、plan 这些 Python 逻辑，整体编译容易中断或反复重编译。

## 4. 和 CUDA graph 叠加

顺序是**先融合，再录图**。图录下的是融合后的 kernel：

```text
eager             1785 个 kernel，逐个下发
fusion            658 个 kernel，逐个下发，每次调用还要做检查
CUDA graph        1785 个 kernel，一次下发
fusion + graph    658 个 kernel，一次下发
```

每个 decode step 的耗时（ms）：

| bs | eager | 只融合 | 只用图 | 融合 + 图 |
|---|---|---|---|---|
| 1 | 10.70 | 16.41 | 3.34 | **2.07** |
| 32 | 12.01 | 18.18 | 4.65 | **3.15** |
| 128 | 13.24 | 19.81 | 7.62 | **6.13** |

- 只融合反而慢：编译过的函数每次调用都要检查输入是否还符合编译时的条件，每步要调用一百多次。这部分开销在 CPU 上，重放时没有 Python，也就没有了。
- bs 越大收益比例越小，因为 matmul 和 attention 占的时间变多，它们没有被融合。

## 5. 还能继续融合吗

一层 decode 里：

| 部分 | 状态 |
|---|---|
| RMSNorm（含 q_norm、k_norm）、RoPE | 实验里已融合 |
| 残差 `add` + RMSNorm，查 cos/sin 表 + RoPE，`silu` + `mul` | 还能合并 |
| attention | FlashInfer 已经是融合好的一个 kernel |
| 矩阵乘 | 单个大 kernel，一般合不进去 |

能省多少，看小 kernel 占多少 GPU 时间。用 torch profiler 统计 10 个 decode step，取每步平均的 kernel 时间：

| 场景 | 融合前 | 融合后 | 融合后剩下的小 kernel |
|---|---|---|---|
| bs=1，prompt 128 | 3.02 ms | 1.70 ms | 约 0.5 ms |
| bs=128，prompt 128 | 5.03 ms | 3.45 ms | 约 0.9 ms |
| bs=128，prompt 700 | 10.21 ms | 8.59 ms | 约 0.9 ms |

最后一列就是继续融合的上限。最后一行里 attention 占融合前的 63%（6.4 ms），主要是从显存读历史 KV：

```text
128 个请求 × 约 710 token × 112 KiB ≈ 10.4 GB
显存带宽约 1.79 TB/s → 至少 5.8 ms
```

这些数据每步都得读，fusion 省不掉。所以请求多、上下文长时，瓶颈是显存带宽，不是 kernel 数量。

## 6. 为什么还没放进引擎

- **输出会变**。融合后 bs=32 只有 20 条、bs=128 只有 72 条和原来完全相同。很可能是因为融合后中间结果不再逐步舍入到 bf16，但没有确认，也还没有和 fp32 比过精度。
- 启动时要编译，会变慢。

要正式使用，先像 S8 那样和 fp32 比较误差，确认不比现在差，再加一个开关。
