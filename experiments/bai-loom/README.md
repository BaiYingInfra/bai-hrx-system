# AI 300W 的 Qwen-Image-2.1-Turbo 720P 实验

2026-12-14，Windows x64，Radeon 8060S（gfx1151），驱动 32.0.31007.5012，128 GiB 统一内存，显卡专用分区 96 GiB。HRX 基于 ROCm 官方 main 的 `3bb643aa5e48f676d5eb5028acc6f5dac05f51fa`，MSVC 19.44、CMake 4.3.4、Ninja 1.13.2、Release。旧实验提交 `96e33e467e1d97dda196853dcbbe632b7df218b9` 与该上游的差异仅在 experiments/bai-loom。本目录沿用其权重与程序校验探针。

## 瓶颈和改动

1280×720 对应 80×45 = 3600 行图像 token。原调度要求行数整除 256，余下 16 行就会使全部投影回退到 64×64 内核。第一版 `b35619cceceae027d62db6f6fc817d79d00c9a8c` 用 14 个 256 行的大块处理前 3584 行，尾部单独启动一次小矩阵乘法。

第二版 `b35053ec588bf13845ff0cef9fe9216bcd465dd9` 的 `--wide-720p` 做了两项改动。

1. 将 3600 行的 DiT 投影合为一次调度。前 14 块不变，第 15 块读取 [3344, 3600)，只写 [3584, 3600)。每个输出列块重复计算 240 行，省去一次独立读取权重和启动尾部内核的开销。两段写回分别负责每个 64 行区间的前半和后半，最后 16 行只在第二段写出。所有读取均在原视图内，每个输出只写一次。其他行数保留原投影路径。
2. 调换 DiT 融合 RMSNorm 和 RoPE 内核的工作组坐标，让相邻工作组处理同一行的连续注意力头，共用旋转位置数据。此改动也适用于文本前缀和其他分辨率，保持每个头内的归约顺序不变。

第三版延续上述调度，在 3600 行的 DiT 投影中，先将第一批输入和权重放进寄存器。每轮先将当前 64 列写入工作组共享内存，在执行矩阵乘法前发起下一批读取，让访存和计算重叠。最后一批不发起新读取。首批从 0 开始，只有下一批编号小于 K/64 才预读，因此 K 为 64、4096 或 12288 时各列都按原顺序参与一次累加，单批场景也没有越界访问。另将残差门控工作组按同一行的四段连续列调度，不改变元素运算。

只修改独立模型包的程序副本。权重、分词器、128 文本 token、BF16、8 步采样和原生尺寸不变，无成图缓存。离线编译由 33 个内核变为 34 个，均无寄存器溢出。Windows 同盘使用硬链接，勿写入准备目录中的权重或分词器。

## 实测

第三版实测原型与最终脚本生成的 34 个内核打包后逐字节一致，gfx1151 的 image.hsaco SHA-256 为 `2471c2f0c17a4cd56604a4edca35f225fdbaeedc1685d78d05ea76330847bc29`。

各组独立启动，单客户端串行，计入 HTTP、base64 及 PNG 解码和写盘。先生成 256 方图，再请求首张 720P，暖态依次请求湖景、中文招牌、猫贴纸、静物和红色立方体。记录见[基线](baseline.jsonl)、[第一版](wide720.jsonl)、[第二版](fused720.jsonl)和[第三版](prefetch720.jsonl)。第三版使用第二版的 Factory Release 工具，变更只涉及实验目录，未改动运行时。未锁频，桌面存在其他进程。最近秩 P95 在 5 个样本时等于最大值。

| 指标 | 基线 | 第一版 | 第二版 | 第三版 |
|---|---:|---:|---:|---:|
| 启动至模型可见 | 1.51 s | 1.59 s | 1.33 s | 1.30 s |
| 256×256 首图 | 9.97 s | 9.82 s | 9.59 s | 9.86 s |
| 1280×720 首图 | 35.92 s | 25.70 s | 23.55 s | 19.47 s |
| 720P 暖态均值 | 36.57 s | 25.11 s | 22.32 s | 18.57 s |
| 720P 暖态 P50 | 36.15 s | 25.14 s | 22.14 s | 18.42 s |
| 720P 暖态 P95 | 38.47 s | 25.29 s | 22.72 s | 19.08 s |

相对基线加速 1.970 倍，暖态均值下降 49.23%，相对第二版下降 16.82%。四组 7 张 PNG 对应文件逐字节一致。中文招牌及静物顺序正确。猫贴纸仍有灰底，Alpha 范围 250–255，未满足透明背景要求。

## 实验边界

- 将每批从 64 列减至 32 列，编译器估算占用率由 25% 提高到 50%，首张 720P 却需 24.70 s。加预读后为 22.66 s，未采用。
- 保持 64 列，另测[最后一轮重复读取最后一批的对照](clamped720.jsonl)。可在第三版同一循环中把预读索引设为 min(step+1, K/64−1)，无条件读取，最后的读取结果丢弃。暖态均值 18.92 s，输出仍一致。对照内核每线程占用 256 个向量寄存器，第三版为 232 个，均无溢出。各组单独运行，样本少，无法从小幅差异推断稳定优势。
- 在第一版上分别对比原 RoPE 与仅调换坐标的版本。服务增加 `--device_profiling_mode=dispatch-events,executable-metadata --print_device_statistics=true --device_profiling_flush_interval_ms=200`，只请求首张 720P。两次均记录该内核 334 次，累计从 843.445 ms 降至 65.805 ms。两次各丢失 2768 条记录，不能据此推算全图加速。
- 首个尾块原型遗漏第二段写回，PNG 哈希校验失败，成绩作废。修正后对两段写回、所有投影形状和工作组映射增加测试。关闭采样后，组合方案将分组大小设为 4、5、3 的单次首图分别用时 22.225、22.238、23.141 秒，保留上游分组 4。这些探索性请求不计入上表。

100 倍目标对应 0.3657 s，仍需约 50.77 倍加速。按每次乘加计两次浮点运算，单是 32 层图像投影与 MLP 就需要约 2 × 8 × 32 × 3600 × (4 × 4096² + 3 × 4096 × 12288) ≈ 402 TFLOP。保持稠密计算量时，目标要求这些算子持续约 1.10 PFLOP/s，另有注意力、文本编码与 VAE 开销。降低步数或采用其他模型需单独评价质量。

## Windows 复跑

先构建 loom-link、loom-compile、loom-serve。将 `$tools` 设为构建输出的 `loom/src/loom/tools` 目录，`$weights` 设为原始模型目录，`$run` 设为同盘新目录。在此脚本目录运行，需 Python 3.12、Pillow 和 hf CLI。

```powershell
hf download roundhouse-is/Qwen-Image-2.1-Turbo-loom --revision aa520f608ef77a4dd27db38a93a10a55019cb248 --local-dir "$run/src"
curl.exe -fsSL 'https://huggingface.co/api/models/Qwen/Qwen-Image-2.1-Turbo/revision/fc13ba1986fcb905854dc8de2f52eee395f49b5b?blobs=true' -o "$run/meta.json"
python probe.py "$run/src" "$run/meta.json" --weights "$weights" --prepare "$run/model" --tools "$tools" --output "$run/compiled" --wide-720p
& "$tools/loom-serve/loom-serve.exe" "--model=$run/model/model.json" --preset=image --device=amdgpu://0 --pool_backing=fixed --listen=127.0.0.1:18327
```

基线组另用新目录并去掉 `--wide-720p`。等待 /v1/models 列出模型，在另一终端分别执行 `python replay.py "$run/images" smoke`、`python replay.py "$run/images" first`、`python replay.py "$run/images" warm`。每阶段先复核图像和驱动状态，再进入下一阶段。异常、超时或驱动错误时停止。使用 `python test_wide720.py` 验证分块的覆盖和互斥性。
