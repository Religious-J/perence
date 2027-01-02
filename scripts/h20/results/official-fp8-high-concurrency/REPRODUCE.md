# 复测官方 FP8 的 4 对短测

[结果与边界](README.md) · [验证手册](../../README.md) · [部署与回退](../../../../deploy/h20/README.md)

## 版本和环境

| 项目 | 实测条件 |
| --- | --- |
| 基线 A | `0cfb68df7588518572f9b89dfa055e80d2854c0f` |
| 新版 B | `da3d144479ee714cbb4042ff08a5e851a843a221` |
| 候选版原始实测提交 | `e2f3adbf031e6e33be06b7e09a46b9f24131c979`，与 B 共享文件树 `6763f4bc4a08b87fc4bd485ffa3fd2a5b565d824` |
| 硬件 | NVIDIA H20-3e，78 SM，143,771 MiB，功率上限 500 W |
| 编译环境 | 驱动 570.133.20，CUDA 13.0.88，cuBLAS 130101，GCC 13.3.0，rustc 1.99.0-nightly (af3d95584)，Python 3.12.3 |
| 模型 | Qwen4-35B-A3B-FP8，官方分片直加载，配套 BF16 DFlash2 草稿，248,320 词表 |
| HTTP | 同机流式 `/v1/chat/completions`，温度 0，思考和前缀复用关闭，64 个槽，自动调度 |
| 计时 | 每进程先预热两条，按每档并发另预热 24 个输出 token。各档计时包含起步和排空，关闭 Nsight 和逐步跟踪 |

## 在空闲 H20-3e 上运行

在 `h20/qwen4-unified` 的完整克隆中从仓库根目录执行，不要限制历史深度。基线 A 对应旧版 `2391f51`，新版 B 对应 `050613d`，两组分别核对了全部文件。见[版本对照](../../../../docs/H20.md)。先将 `MODEL` 和 `DRAFT` 设为官方 FP8 和配套 DFlash2 的绝对目录。使用 Linux、支持 SM90a 的 CUDA 工具链和装有 `aiohttp`、`tokenizers`、`prometheus-client` 的 Python 环境。模型目录中需有 `tokenizer-compat/tokenizer.json`。使用干净的环境，避免继承其他实验的 `PERENCE_*` 覆盖项。

```bash
set -euo pipefail
umask 077
: "${MODEL:?set MODEL}" "${DRAFT:?set DRAFT}"
export CUDA_HOME=/usr/local/cuda
export RUSTFLAGS="-C target-cpu=native"
RUN=$(mktemp -d)
echo "$RUN"
git worktree add --detach "$RUN/base" 0cfb68df7588518572f9b89dfa055e80d2854c0f
git worktree add --detach "$RUN/final" da3d144479ee714cbb4042ff08a5e851a843a221
for v in base final; do
  (cd "$RUN/$v" && cargo build --release --locked -p perence-h100 \
    --features hopper --bin perence-h100 --target-dir "$RUN/build-$v")
done
SCRIPT="$RUN/final/scripts/h20"
for i in 1 2 3 4; do
  versions=(base final)
  if [[ $i == 2 || $i == 3 ]]; then versions=(final base); fi
  cases=1:10,8:32,16:64,32:96,64:192
  if (( i % 2 == 0 )); then cases=64:192,32:96,16:64,8:32,1:10; fi
  for v in "${versions[@]}"; do
    python3 -Bu "$SCRIPT/matrix.py" --binary "$RUN/build-$v/release/perence-h100" \
      --gpu 0 --model "$MODEL" --draft "$DRAFT" --depth 3 --kv bf16 \
      --input-len 1024 --output-len 128 --rounds 1 --cases "$cases" \
      --settle-metrics --output "$RUN/full${i}_${v}_d"
  done
  python3 -B "$SCRIPT/audit_prom.py" "$RUN/full${i}_base_d" "$RUN/full${i}_final_d"
done
```

完成后保留 `$RUN` 内数据。可分别用 `git worktree remove "$RUN/base"` 和 `git worktree remove "$RUN/final"` 移除临时源码工作树。两版都用同一份新版压测脚本，`--settle-metrics` 在计时区间外等待连续两次空闲。

## 复算主表

汇总时合并同一并发的四轮请求，吞吐用输出总量除以这四轮对应的墙钟耗时之和。逐轮的 P95 和吞吐直接平均会得到不同的值。下面命令使用上一步的 `$RUN`，同时检查输入顺序与返回长度。

```bash
python3 -B - "$RUN" <<'PY'
import json
import math
import statistics
import sys
from pathlib import Path

root = Path(sys.argv[1])
for c, n in [(1, 10), (8, 32), (16, 64), (32, 96), (64, 192)]:
    reference = None
    for version in ("base", "final"):
        rows = []
        seconds = 0
        for i in range(1, 5):
            path = root / f"full{i}_{version}_d" / f"r1_c{c}" / "rows.json"
            data = json.loads(path.read_text())
            prompts = [r["prompt"] for r in data["rows"]]
            assert len(prompts) == len(set(prompts)) == n
            if reference is None:
                reference = prompts
            assert prompts == reference
            rows.extend(data["rows"])
            seconds += data["seconds"]
        assert all((r["n"], r["m"], r["reason"]) == (1024, 128, "length") for r in rows)
        print(c, version, "tok/s", round(128 * len(rows) / seconds, 2))
        for field in ("ttft_ms", "tpot_ms", "e2e_ms"):
            values = sorted(r[field] for r in rows)
            p95 = values[math.ceil(0.95 * len(values)) - 1]
            print(field, "P50", round(statistics.median(values), 2), "P95", round(p95, 2))
PY
```

## 原始实验的 SHA-256

二进制值用于识别本次测量，重新编译时工具链和构建路径可能改变这些值。下列模型项只覆盖列出的文件。发布权重还需按完整分片清单校验。

```text
b41bac6466442fdefd8ca56c908cf0528d45fbff5e512e1a241d1a3bc9117f18  base/perence-h100
72b94e02617a05dfbb0892c4bc5b6d016f773d4c3e786004d2ff22f947835036  final/perence-h100
b5da5750cf1696c21fed543ff0021afcdb8d089fe9e94bd4b3c3cf2a6ff04476  scripts/h20/matrix.py
fd8c8182b75563f52bec557fabaa54b451dbb2a34ae80e2d641cf1c3ea51e70f  MODEL/config.json
2b2c439ee21216b63d9fb49fe214c37f527077f4b40454a34c6e87ced12c0d28  MODEL/model.safetensors.index.json
acfb8b5f1aefe5b6705cb33f4bd82e0525efcd6c26658f26a15397696983262e  MODEL/tokenizer-compat/tokenizer.json
62812584d0cb5a1824a8141d7996cd546a97df952fe785a8e6e0c07e96a0801f  DRAFT/config.json
50dd263ecee4e8e8ec26c1a7c3d3b9630450305483c35cad2f4b60cb7ad3dc9d  DRAFT/model.safetensors
```
