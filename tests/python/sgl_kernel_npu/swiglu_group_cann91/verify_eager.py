"""Check an installed SwigluGroup with eager NPU calls and a CPU reference.

Source CANN and /usr/local/welm-ops/swiglu_group/env.sh before running.
No SGLang import, graph capture, torch.compile or profiler is used.
"""

import argparse
import importlib
import os
from pathlib import Path
import sys


def print_loaded_libraries():
    maps = Path("/proc/self/maps")
    if maps.is_file():
        paths = set()
        for line in maps.read_text().splitlines():
            fields = line.split(maxsplit=5)
            if len(fields) == 6 and any(
                name in fields[5]
                for name in ("libcust_opapi", "libopapi_nn", "swiglu_group")
            ):
                paths.add(fields[5])
        print("Loaded libraries:", flush=True)
        for path in sorted(paths):
            print(" ", path, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, default=0, help="Logical NPU index")
    parser.add_argument("--rows", type=int, default=128)
    parser.add_argument("--intermediate-size", type=int, default=2048)
    parser.add_argument("--groups", type=int, default=32)
    parser.add_argument(
        "--torch-package",
        default=os.getenv("WELM_SWIGLU_TORCH_PACKAGE", "cann_ops_nn_welm_swiglu91"),
    )
    args = parser.parse_args()
    if min(args.rows, args.intermediate_size, args.groups) <= 0:
        parser.error("rows, intermediate-size and groups must be positive")
    if args.device < 0:
        parser.error("device must be nonnegative")

    import torch
    import torch_npu

    device = torch.device(f"npu:{args.device}")
    torch.npu.set_device(device)
    torch.npu.set_compile_mode(jit_compile=False)
    print("Python:", sys.executable, flush=True)
    print("torch:", torch.__version__, "torch_npu:", torch_npu.__version__, flush=True)
    print("CANN:", torch_npu.npu.utils.get_cann_version(), flush=True)
    print("Device:", device, torch.npu.get_device_name(), flush=True)
    for name in (
        "ASCEND_HOME_PATH",
        "ASCEND_CUSTOM_OPP_PATH",
        "TORCH_EXTENSIONS_DIR",
    ):
        print(f"{name}={os.getenv(name)}", flush=True)

    print(f"Loading {args.torch_package} and its Torch bridge...", flush=True)
    package = importlib.import_module(args.torch_package)
    module = importlib.import_module(
        args.torch_package + ".ops.activation.swiglu_group.swiglu_group"
    )
    extension = module.builder.load()
    print("Torch package:", package.__file__, flush=True)
    print("JIT bridge:", extension.__file__, flush=True)
    print("Schema:", torch.ops.cann_ops_nn.swiglu_group.default._schema, flush=True)

    try:
        with torch.no_grad():
            # Same allocation shape, different active counts, including empty groups.
            cases = dict.fromkeys((min(40, args.rows), 1, args.rows))
            for index, valid in enumerate(cases):
                generator = torch.Generator().manual_seed(2026 + index)
                host_x = torch.randn(
                    args.rows, 2 * args.intermediate_size, generator=generator
                ).to(torch.bfloat16)
                host_x[valid:] = float("nan")
                counts = torch.full(
                    (args.groups,), valid // args.groups, dtype=torch.int64
                )
                counts[: valid % args.groups] += 1
                gate, up = host_x[:valid].float().chunk(2, dim=-1)
                expected = (torch.nn.functional.silu(gate) * up).to(torch.bfloat16)

                print(
                    f"Calling eager SwigluGroup: rows={args.rows}, valid={valid}",
                    flush=True,
                )
                output = torch.ops.cann_ops_nn.swiglu_group(
                    host_x.to(device),
                    weight=None,
                    group_index=counts.to(device),
                    clamp_limit=-1.0,
                )
                torch.npu.synchronize()
                if (
                    output.device != device
                    or output.dtype != torch.bfloat16
                    or tuple(output.shape) != (args.rows, args.intermediate_size)
                ):
                    raise AssertionError(
                        f"Unexpected output: {output.device}, "
                        f"{output.dtype}, {output.shape}"
                    )
                # Padding output is undefined: compare only the active prefix.
                actual = output[:valid].cpu()
                torch.testing.assert_close(actual, expected, rtol=0.02, atol=0.002)
                error = (actual.float() - expected.float()).abs().max().item()
                print(f"PASS valid_rows={valid}, max_abs_error={error:.8g}", flush=True)
    finally:
        print_loaded_libraries()

    print("EAGER_PASS: device execution and numerical comparison passed.", flush=True)


if __name__ == "__main__":
    main()
