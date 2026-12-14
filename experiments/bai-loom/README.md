# bai-loom 验证 Qwen-Image-2.1-Turbo 的 720P 内核

实验 loom-qwen21，运行 20261214-gfx1151-cross-01。验证范围为真实 BF16 权重、模型包契约和 gfx1151 离线交叉编译。没有执行 AMD 推理，没有本机出图速度和质量结果。

## 结果

- 基于 [HRX 3bb643aa](https://github.com/ROCm/hrx-system/tree/3bb643aa5e48f676d5eb5028acc6f5dac05f51fa)，实验入口 [8258dcd8](https://github.com/BaiYingInfra/learn-hrx-system/blob/8258dcd856798495379ca824eaf79dd7090a2ae5/experiments/bai-loom/probe.py)。Ubuntu 26.04.1 aarch64，内核 7.0.0-48-generic，GB10，驱动 595.112.07，GCC 15.2.0，CMake 4.2.3。Python 3.14.4 执行探针。
- [来源包](https://huggingface.co/roundhouse-is/Qwen-Image-2.1-Turbo-loom/tree/aa520f608ef77a4dd27db38a93a10a55019cb248) 独立提供计算程序。用 HRX 的 ModelCard.select 和 ModelLock.cover 选 image / bf16，并以锁文件、Hub 元数据及本地全文哈希三方核对。原版文本塔、分词器、两片 DiT、VAE 共 32,451,556,298 字节，五项全部匹配。使用原始 BF16 文件，不需要改名转换。权重适用 [Qwen Research License](https://huggingface.co/Qwen/Qwen-Image-2.1-Turbo/blob/fc13ba1986fcb905854dc8de2f52eee395f49b5b/LICENSE)，不可据程序包的 Apache 标注推断权重商用权限。
- 630 组边界输入对比模型卡约束和 [image_geometry_valid](https://huggingface.co/roundhouse-is/Qwen-Image-2.1-Turbo-loom/blob/aa520f608ef77a4dd27db38a93a10a55019cb248/program/geometry.loom) 的 Python 复述。固定 1280×720、batch 1、128 文本 token，产生 80×45 共 3600 个图像块。以 generate_image 为根链接，按链接后的 33 个 kernel 入口编译到 AMD HSACO，报告 spill_count 为 0。[结果](20261214/check.json)中的 8 步和 RGBA 是模型接口声明。此处没有执行命令图或测量 GPU 利用率。
- ARM64 默认配置生成时缺少 libamdf 的 Linux DXG connection 目标。仅造离线工具时关闭 AMD 设备驱动和 AMDF。GCC 15 把 continuation.h 的 array-bounds 警告提升为错误，因此在该配置关闭 IREE_ENABLE_WERROR_FLAG，保留警告。未指定 preset 会被拒绝。指定 image 后，用本机工具请求 amdgpu://0 得到[未注册驱动](20261214/driver.txt)，预期内停止。此 ARM 构建不能拿到 AMD 主机当运行时使用。

## 复跑

从仓库根目录执行。QWEN 指向原始模型，以下命令使用已安装的 hf CLI 获取固定程序包，不下载模型权重。输出目录必须是新目录。符号链接需要系统支持，未指定 --prepare 则仅检查和编译。

```sh
hf download roundhouse-is/Qwen-Image-2.1-Turbo-loom --revision aa520f608ef77a4dd27db38a93a10a55019cb248 --local-dir inputs/loom
curl -fsSL 'https://huggingface.co/api/models/Qwen/Qwen-Image-2.1-Turbo/revision/fc13ba1986fcb905854dc8de2f52eee395f49b5b?blobs=true' -o inputs/metadata.json
cmake -S . -B build/cross -GNinja -DLIBHRX_BUILD=OFF -DIREE_BUILD_TESTS=OFF -DIREE_HAL_DRIVER_AMD_GPU=OFF -DIREE_HAL_DRIVER_AMD_XDNA=OFF -DAMDF_BUILD=OFF -DIREE_ENABLE_WERROR_FLAG=OFF
cmake --build build/cross --parallel 12 --target loom-link loom-compile loom-serve
python3 experiments/bai-loom/probe.py inputs/loom inputs/metadata.json --weights "$QWEN" --prepare inputs/package --tools build/cross/loom/src/loom/tools --output build/720p
```

下一步在有足够空闲内存的 128 GiB 8060S 主机上准备同一模型包，用具备 AMD 驱动的 loom-serve 运行，先测 256 方图，通过后再测 1280×720。任一请求失败或驱动异常就停止。设备端保留服务端日志、冷启动、客户端耗时、PNG 和峰值内存。公开[对照](https://huggingface.co/roundhouse-is/Qwen-Image-2.1-Turbo-loom/blob/aa520f608ef77a4dd27db38a93a10a55019cb248/REPORT.md)采用 hrx-loom 0.3.0，在 8060S 上 1024 方图暖态均值约 27.09 秒，不能推算此构建的 720P 成绩。

```sh
loom-serve --preset=image --device=amdgpu://0 --pool_backing=fixed --listen=127.0.0.1:8080 --model=inputs/package/model.json
```
