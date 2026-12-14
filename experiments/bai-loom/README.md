# AI 300W 的 Qwen-Image-2.1-Turbo 720P 实验

2026-12-14，Windows x64，Radeon 8060S（gfx1151），驱动 32.0.31007.5012，128 GiB 统一内存，显卡专用分区 96 GiB。HRX 基于 ROCm 官方 main 的 `3bb643aa5e48f676d5eb5028acc6f5dac05f51fa`，MSVC 19.44、CMake 4.3.4、Ninja 1.13.2、Release。旧实验提交 `96e33e467e1d97dda196853dcbbe632b7df218b9` 与该上游的差异仅在 experiments/bai-loom。本目录沿用其权重与程序校验探针。

## 瓶颈和改动

1280×720 对应 80×45 = 3600 行图像 token。原模型程序只在行数是 256 的整倍数时使用 256×128 矩阵乘法。仅余 16 行也会使全部 3600 行回退到 64×64 内核。启用 `--wide-720p` 时，前 3584 行用 14 个大块，最后一个带边界判断的小块负责余下 16 行。将每个输出列块的写入范围分成 [0,3584) 和 [3584,3600)，两者无交集且并集覆盖所有行。只对 3600 行的 DiT 投影生效，其他行数仍走原调度。仅面向 gfx1151 测试。

此优化发生在复制后的 Loom 模型程序中。权重、分词器、128 文本 token、BF16、8 步采样和 720P 原生尺寸保持不变，无成图缓存。离线编译从 33 个内核变为 34 个，均无寄存器溢出。原始模型包不变。同盘 Windows 使用硬链接，勿写入准备目录中的权重或分词器。

## 实测

单客户端串行请求，时间包含 HTTP、base64 解码、PNG 完整解码和写盘。每组独立启动，先 256 方图，再首张 720P，最后依次请求湖景、中文招牌、猫贴纸、静物和红色立方体。原始记录见 [基线](baseline.jsonl) 和 [分块](wide720.jsonl)。P95 按最近秩计算，5 个样本的 P95 等于最大值，不能据此判断长期尾延迟。

| 指标 | 基线 | 分块 |
|---|---:|---:|
| 启动至模型可见 | 1.51 s | 1.59 s |
| 256×256 首图 | 9.97 s | 9.82 s |
| 1280×720 首图 | 35.92 s | 25.70 s |
| 720P 暖态均值 | 36.57 s | 25.11 s |
| 720P 暖态 P50 | 36.15 s | 25.14 s |
| 720P 暖态 P95 | 38.47 s | 25.29 s |

均值加速 1.456 倍，延迟下降 31.34%。7 组 PNG 均逐字节一致，重复种子也一致。中文“山间咖啡”与红色自行车正确，瓶子、苹果和杯子的左右顺序正确。猫贴纸保留灰底，Alpha 范围 250–255，未满足透明背景要求。两组均有其他桌面进程运行，未锁频，未做交错多轮稳定性测试。

100 倍目标对应 0.3657 s，仍需约 68.66 倍加速。按每次乘加计两次浮点运算，单是 32 层图像投影与 MLP 就需要约 2 × 8 × 32 × 3600 × (4 × 4096² + 3 × 4096 × 12288) ≈ 402 TFLOP。保持稠密计算量时，目标要求这些算子持续约 1.10 PFLOP/s，另有注意力、文本编码与 VAE 开销。降低步数或采用其他模型需单独评价质量。

## Windows 复跑

先构建 loom-link、loom-compile、loom-serve。将 `$tools` 设为构建输出的 `loom/src/loom/tools` 目录，`$weights` 设为原始模型目录，`$run` 设为同盘新目录。在此脚本目录运行，需 Python 3.12、Pillow 和 hf CLI。

```powershell
hf download roundhouse-is/Qwen-Image-2.1-Turbo-loom --revision aa520f608ef77a4dd27db38a93a10a55019cb248 --local-dir "$run/src"
curl.exe -fsSL 'https://huggingface.co/api/models/Qwen/Qwen-Image-2.1-Turbo/revision/fc13ba1986fcb905854dc8de2f52eee395f49b5b?blobs=true' -o "$run/meta.json"
python probe.py "$run/src" "$run/meta.json" --weights "$weights" --prepare "$run/model" --tools "$tools" --output "$run/compiled" --wide-720p
& "$tools/loom-serve/loom-serve.exe" "--model=$run/model/model.json" --preset=image --device=amdgpu://0 --pool_backing=fixed --listen=127.0.0.1:18327
```

基线组另用新目录并去掉 `--wide-720p`。等待 /v1/models 列出模型，在另一终端分别执行 `python replay.py "$run/images" smoke`、`python replay.py "$run/images" first`、`python replay.py "$run/images" warm`。每阶段先复核图像和驱动状态，再进入下一阶段。异常、超时或驱动错误时停止。使用 `python test_wide720.py` 验证分块的覆盖和互斥性。
