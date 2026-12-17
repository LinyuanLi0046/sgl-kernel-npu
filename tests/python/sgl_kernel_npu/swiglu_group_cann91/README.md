# WeLM SwigluGroup：CANN 9.2 内置接口与 CANN 9.1 独立安装

**CANN 9.2 无需单独安装 SwigluGroup，直接使用内置算子和 `cann_ops_nn` 接口。
本目录的 `build_install.sh` 仅用于 CANN 9.1，CANN 9.2 不需要运行。**

这里的 SwigluGroup 是 BF16 routed FFN 中 `GMM1 -> SwigluGroup -> GMM2`
之间的激活算子，不是 MXFP8 的 grouped-matmul-swiglu-quant 接口。

## CANN 9.2：无需安装 SwigluGroup

当前 CANN 9.2 镜像已经确认包含
`cann_ops_nn/ops/activation/swiglu_group/swiglu_group.py`，无需编译或安装
SwigluGroup 的 `.run`，也无需安装独立 Torch wheel。只需配置下面的运行环境。

在每次启动 SGLang 前执行：

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
export WELM_SWIGLU_TORCH_PACKAGE=cann_ops_nn

# 使用新镜像自己的 JIT 缓存，不复用旧 Python 3.11 / Torch 2.10 的目录。
# 此目录只保存本地 Torch 桥接编译产物，CANN 内置算子保留在 CANN 安装目录。
export TORCH_EXTENSIONS_DIR=/usr/local/welm-ops/swiglu_group/torch_extensions_py312_torch213
mkdir -p "$TORCH_EXTENSIONS_DIR"
```

更新后的 SGLang 默认选择 `cann_ops_nn`；显式设置上述环境变量也兼容更新前的
`WELM_SWIGLU_TORCH_PACKAGE` 加载逻辑，并覆盖 shell 中遗留的旧包名。

不要再 source CANN 9.1 独立安装生成的 `env.sh`，也不要同时加载旧 SwigluGroup
vendor 的 OPP/动态库路径；这些自定义库会优先于内置 `libopapi_nn.so` 被查找。
其他算子需要的 vendor 路径可以保留，不要清空整个 `ASCEND_CUSTOM_OPP_PATH`。

初始化仍然导入指定包下的 `ops.activation.swiglu_group.swiglu_group`，并在
FX tracing/图捕获前调用其 `builder.load()`。第一次加载可能 JIT 编译 C++ Torch
桥接；这与重新编译/安装底层 AscendC 算子不同，也不发生在每次 decode replay 中。

计算调用保持如下形式：

```python
hidden_states = torch.ops.cann_ops_nn.swiglu_group(
    hidden_states,
    weight=None,
    group_index=counts.to(torch.int64),
    clamp_limit=-1.0,
)
```

`group_index` 仍为每个本地专家的 token 数；GMM 原本使用的 group-list 格式及其
到 counts 的转换保持不变。GMM1/GMM2、SK scope、prefill 和未启用区域编译的路径
不因这次包加载调整而改变。MXFP8 路径也保持原实现。

TopK 的完整编译安装命令及两者一起启动的配置，见
[CANN 9.2 WeLM 算子部署说明](../../../../docs/welm_cann92_ops.md)。

## CANN 9.1：保留独立安装方式

仅当继续使用 CANN 9.1、需要原来的独立 SwigluGroup 包时，才执行本目录
`build_install.sh`。在实际 serving Python 环境中先加载 CANN；需要 `git`、
`cmake`、`g++`、`realpath`，以及 Python 的 `build`、`setuptools`、`wheel`、
`ninja`。ops-nn 的第三方依赖需要能下载，或已在本地准备好。

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh

cd /.../sgl-kernel-npu
TEST_DIR="$PWD/tests/python/sgl_kernel_npu/swiglu_group_cann91"
INSTALL_DIR=/usr/local/welm-ops/swiglu_group

bash "$TEST_DIR/build_install.sh" \
  --ops-nn /data2/hw_lly/ops-nn \
  --prefix "$INSTALL_DIR" \
  --jobs 16

source "$INSTALL_DIR/env.sh"
```

新安装统一使用以下布局：

```text
/usr/local/welm-ops/swiglu_group/
  vendors/welm_swiglu91_nn/   # .run 的安装产物
  artifacts/                 # .run 与 Torch wheel
  logs/
  torch_extensions/          # 原 CANN 9.1 环境的 JIT 缓存
  env.sh
```

`--prefix` 现在直接作为 `.run --install-path`，不再额外添加 `/opp`。
脚本生成的 `env.sh` 会使用对应的实际 vendor 路径，并显式设置
`WELM_SWIGLU_TORCH_PACKAGE=cann_ops_nn_welm_swiglu91`；旧包的调用接口仍是
`torch.ops.cann_ops_nn.swiglu_group`。已经安装的旧目录不会被脚本迁移或删除；旧
`env.sh` 仍指向其原路径。

安装后只检查 eager 调用和数值，可运行独立的 `verify_eager.py`：

```bash
source /usr/local/welm-ops/swiglu_group/env.sh
python3 tests/python/sgl_kernel_npu/swiglu_group_cann91/verify_eager.py --device 0
```

先 source 对应 CANN 9.1 的 `set_env.sh`，并使用 serving Python 环境。
脚本打印实际 Python、Torch 包、JIT 桥接及加载的算子库路径；默认以 BF16
`[128, 4096] -> [128, 2048]` 分别验证 40、1、128 个有效行，对比 CPU FP32
参考计算舍入到 BF16 的结果。只检查有效行，不要求未定义的 padding 输出清零。
成功输出 `EAGER_PASS`，失败退出码非零；不启动服务、不捕图、不调用编译器进行
静态算子编译，也不采集 profiler。首次加载 Torch 桥接仍可能触发其 C++ JIT 构建。

本目录的 `verify.py` 仍是原 CANN 9.1 专用诊断工具，不属于安装必需步骤，不能
用于宣称 CANN 9.2 的静态编译或 SuperKernel 已验证。包/接口存在也不等于已验证
当前硬件上的数值、静态选核或实际融合结果。
