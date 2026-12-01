# WeLM：CANN 9.2.0 / Ascend 950 的 TopK 与 SwigluGroup 部署

适用基础镜像：
`lmsysorg/sglang@sha256:aedc637ce5ca8c6c50f1bd50d99cc79e536608e669e3c00a90b2d3b8dc487fa8`。
该镜像使用 Python 3.12、Torch/TorchNPU 2.13；运行时仍使用自己的 WeLM SGLang 分支。
以下命令在 Linux 容器内执行，安装文件统一放在 `/usr/local/welm-ops/<算子名称>`。

**CANN 9.2 不需要单独安装 SwigluGroup。上述镜像已确认提供 `cann_ops_nn` 的
SwigluGroup 接口，直接使用 CANN 内置实现即可。** 本次只需单独编译安装
下面的 TopK；不要运行 `swiglu_group_cann91/build_install.sh`，也不要另装
SwigluGroup `.run` 或独立 Torch wheel。

| 算子 | 本次操作 | 本地目录 |
| --- | --- | --- |
| MoeGatingTopK | 构建并安装含 PR #11671 的自定义算子 | `/usr/local/welm-ops/moe_gating_top_k` |
| SwigluGroup | **无需安装**，直接使用 CANN 9.2 内置算子及 Torch 接口 | `/usr/local/welm-ops/swiglu_group` 仅保存本地 JIT 缓存 |

## 1. TopK 完整编译、安装命令

固定使用 PR #11671 的合入提交
`f0bb22d5f26a5997feebe21a4a3298392023da2d`。该版本新增 `norm_type=3`，由
`renorm` 控制 sigmoid 后是否归一化；`norm_type=1` 仍保持原来的归一化行为。
950 上 WeLM 不归一化路由使用 `norm_type=3, renorm=0`。

基础镜像已有 CANN 工具链、git、cmake 和 C++ 编译器。下面只补充 Python 构建工具，
不升级 Torch/TorchNPU/CANN；上游构建需要能下载其第三方依赖。
源码目录使用新的 `ops-transformer-welm-topk`，避免覆盖现有 checkout。

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
source /usr/local/Ascend/cann-9.2.0/share/info/ascendnpu-ir/bin/set_env.sh

# 不启用 nounset：CANN/vendor 的环境脚本可能引用未设置的变量。
set -eo pipefail
export ASCEND_CANN_PACKAGE_PATH="$ASCEND_HOME_PATH"

python3 -m pip install build setuptools wheel ninja

mkdir -p /opt/welm-src
cd /opt/welm-src
git clone https://gitcode.com/cann/ops-transformer.git ops-transformer-welm-topk
cd ops-transformer-welm-topk
git checkout --detach f0bb22d5f26a5997feebe21a4a3298392023da2d

TOPK_INSTALL_DIR=/usr/local/welm-ops/moe_gating_top_k
mkdir -p "$TOPK_INSTALL_DIR"
git rev-parse HEAD | tee "$TOPK_INSTALL_DIR/source_commit.txt"

bash build.sh \
  --pkg \
  --soc=ascend950 \
  --ops=moe_gating_top_k \
  --vendor_name=welm_topk \
  -j16 2>&1 | tee "$TOPK_INSTALL_DIR/build.log"

TOPK_RUN="$PWD/build_out/cann-ops-transformer-welm_topk-linux-$(uname -m).run"
test -f "$TOPK_RUN"
bash "$TOPK_RUN" --quiet --install-path="$TOPK_INSTALL_DIR"

source "$TOPK_INSTALL_DIR/vendors/welm_topk_transformer/bin/set_env.bash"
```

若上述源码目录已经存在，请换一个新的目录名；不要直接清理已有工作区。
固定提交的打包代码使用 `welm_topk-linux-<arch>.run`（连字符），其旧构建说明中的
`welm_topk_linux-<arch>.run` 拼法与该提交打包实现不同。

安装后的关键路径：

```text
/usr/local/welm-ops/moe_gating_top_k/
  source_commit.txt
  build.log
  vendors/welm_topk_transformer/
    bin/set_env.bash
    op_api/lib/libcust_opapi.so
    ...
```

TopK 不需要额外安装 Torch wheel：继续使用 TorchNPU 已有的
`torch.ops.npu.npu_moe_gating_top_k`，通过已加载的自定义算子包调用 ACLNN。

## 2. TopK 调用端与环境变量

SGLang 的 `fused_expert_bias_topk_npu` 已按以下规则接入：

```python
norm_type = 0 if scoring_func == "softmax" else 1
if (
    scoring_func == "sigmoid"
    and not renormalize
    and _USE_SIGMOID_NO_RENORM_OUTPUT
):
    norm_type = 3
```

安装新 TopK 包、更新 SGLang 调用端后，使用：

```bash
export SGLANG_NPU_MOE_GATING_TOPK_SIGMOID_NO_RENORM=1
```

此时直接消费新算子返回的不归一化 sigmoid 权重。开关仍默认关闭；`=0` 保留框架
原来的 `gather(logits, topk_ids) + sigmoid` 权重计算，softmax 及要求 renormalize
的调用也保留原参数。此开关按原有函数调用范围生效，不额外添加 decode-only 限制。

旧的自行修改 `norm_type=1` 语义的 TopK 包不能代替此处的 mode 3 实现。
不要同时加载新旧两个 TopK vendor；更新算子包或切换环境变量后重启服务。

## 3. CANN 9.2：无需安装 SwigluGroup

当前 CANN 9.2 镜像已确认提供标准 `cann_ops_nn` 的 SwigluGroup 接口，直接复用，
无需安装独立算子包或 Torch wheel。SGLang 现在默认选择标准包，并保留
`WELM_SWIGLU_TORCH_PACKAGE` 对旧独立包的覆盖能力。

初始化仍在 FX tracing/图捕获前执行 `builder.load()`。首次加载可能编译 C++
Torch 桥接；GMM1、SwigluGroup 的参数、GMM2 和 SK scope 均保持原样。这里指 BF16
路径的独立 SwigluGroup，不修改 MXFP8 的 GMM+SwiGLU+量化融合接口。

## 4. 每次启动服务前的配置

在新镜像中先完成 TopK 安装，并同步更新 SGLang 分支，然后执行：

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
source /usr/local/Ascend/cann-9.2.0/share/info/ascendnpu-ir/bin/set_env.sh
source /usr/local/welm-ops/moe_gating_top_k/vendors/welm_topk_transformer/bin/set_env.bash

export SGLANG_NPU_MOE_GATING_TOPK_SIGMOID_NO_RENORM=1
export WELM_SWIGLU_TORCH_PACKAGE=cann_ops_nn
export TORCH_EXTENSIONS_DIR=/usr/local/welm-ops/swiglu_group/torch_extensions_py312_torch213
mkdir -p "$TORCH_EXTENSIONS_DIR"

# 随后执行原来的 SGLang 启动命令及 WELM_NPU_SUPERKERNEL_* 配置。
```

不要加载旧 SwigluGroup 独立包的 `env.sh` 或其 OPP/动态库路径，以免自定义库覆盖
CANN 内置实现；保留其他算子实际需要的 vendor。内置 CANN 文件仍留在 CANN 的
安装目录，不复制到 `/usr/local/welm-ops`。

旧 CANN 9.1 的独立安装仍保留，安装根目录也是 `/usr/local/welm-ops/swiglu_group`，
详见 [SwigluGroup 安装说明](../tests/python/sgl_kernel_npu/swiglu_group_cann91/README.md)。

## 依据与验证范围

- [PR #11671 合入提交](https://github.com/hicann/ops-transformer/commit/f0bb22d5f26a5997feebe21a4a3298392023da2d)
- [该提交的构建说明](https://github.com/hicann/ops-transformer/blob/f0bb22d5f26a5997feebe21a4a3298392023da2d/docs/zh/install/compile.md)
- [该提交的打包文件名](https://github.com/hicann/ops-transformer/blob/f0bb22d5f26a5997feebe21a4a3298392023da2d/cmake/package.cmake)
- [CANN 9.2 SwigluGroup Torch 接口](https://github.com/hicann/ops-nn/blob/v9.2.0/activation/swiglu_group/torch_extension/swiglu_group.py)

命令与调用契约按源码核对；未在本地 Windows 环境执行 CANN 编译或 NPU 推理。
接口存在不等同于当前硬件上的数值、静态选核和 SuperKernel 融合已验证。
