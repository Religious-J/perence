# H20 单卡验证手册

[H20 功能索引与版本对照](../../docs/H20.md) · [全文一致率与任务准确率](results/official-fp8-high-concurrency/checks/output-agreement.md)

实测记录见 [官方 FP8 高并发复测](results/official-fp8-high-concurrency/README.md)，包含 4 对基线与新版的吞吐、首字和整条延迟，以及固定形状数值核对和复测命令。

从仓库根目录运行，先按 [服务上线手册](../../deploy/h20/README.md) 构建。压测脚本只启动并停止自己的本地测试进程。另有 [preflight.py](../../deploy/h20/README.md#放量前核对单副本) 用于检查已运行的单副本。每次只使用一张空闲卡。每轮使用新输出目录，权限设为仅本人可读。脚本会记录输入和输出摘要、并发、耗时、运行日志和可用的指标快照。

## 输入

使用 Python 3.10 以上、CUDA 环境、`nvidia-smi`。下例假定已设置 `MODEL`、`DRAFT`、`ROW_H8`。需要能独立编码的 Hugging Face tokenizer JSON，默认读 `$MODEL/tokenizer-compat/tokenizer.json`。如果目录只包含原始 tiktoken 数据，可用 `--tokenizer /path/to/tokenizer.json` 指向与模型匹配的等价文件。脚本逐请求核对输入长度和缓存命中情况。

```bash
python3 -m pip install aiohttp tokenizers prometheus-client
(cd scripts/h20 && python3 -B -m unittest discover -s checks)
umask 077
RUN=$(mktemp -d)
BIN=$PWD/target/release/perence-h100
COMMON=(--binary "$BIN" --model "$MODEL" --gpu 0)
OFFICIAL=("${COMMON[@]}" --draft "$DRAFT")
ROW=("${COMMON[@]}" --image "$ROW_H8")
```

## 固定并发和延迟分解

```bash
python3 -B scripts/h20/matrix.py "${OFFICIAL[@]}" --depth 3 --kv bf16 \
  --cases 1:24,8:32,16:64,32:96,64:192 --rounds 2 --output "$RUN/official"
python3 -B scripts/h20/matrix.py "${ROW[@]}" --depth 3 --kv bf16 \
  --cases 1:24,8:32,16:64,32:96,64:192 --rounds 2 --output "$RUN/row"
python3 -B scripts/h20/analysis.py "$RUN/official" "$RUN/row" --csv "$RUN/results.csv"
python3 -B scripts/h20/audit_prom.py "$RUN/official" "$RUN/row"
```

- `并发:总请求` 形式的每档有独立预热，第二轮逆序。只比较相同输入、轮次、并发和请求数，尤其注意单并发的输入分布会影响草稿接受率。
- 默认输入 1,024、输出 128，贪心，关闭思考和前缀复用，完整词表，DFlash2 上限 3。用 `--depth 0` 测无草稿，`--kv fp8` 测 FP8 E4M3 KV。分组对比时只变更一个条件。
- `tps` 是所有成功输出 token 数除以从发起到全部完成的时间。`decode50` 是各请求的 `(输出长度−1)/(末个内容块时间−首个内容块时间)` 的中位数。两者都使用客户端 SSE 时间。TTFT 取第一个非空内容块，TPOT 用同一时间区间，`gap95` 是每请求最大内容块间隔的 P95，`end95` 是端到端 P95。延迟单位为毫秒。P95、P99 使用向上取整的样本序号。
- `--timings` 单独打开，记录每步预填充、混合、解码和分块，方便核对调度。带跟踪的运行单独汇报。可在命令最后追加 `--extra --legacy-scheduler` 比较旧策略。校验实际输出数量、各类请求终态、接受量、步骤计数及 KV 边界。
- 使用 `--settle-metrics` 核对前后两次 Prometheus 采样。每次采样会等到服务连续两次空闲，确保最后一步的提交和槽位回收已经完成。等待发生在客户端计时区间之外，单次上限 10 秒。该选项需要 `prometheus_client` 和可访问的 `/metrics`。
- 旧版缺少 `/metrics` 时仍可做客户端矩阵对比。指标核账只对能导出相关样本的版本运行。

对照两个构建时，在同一机器上使用同一版压测脚本。设置 `OLD_BIN` 为基线二进制，保持模型、KV、请求、运行参数和预热一致。

```bash
python3 -B scripts/h20/matrix.py --binary "$OLD_BIN" --model "$MODEL" --draft "$DRAFT" \
  --depth 3 --kv bf16 --cases 1:24,8:32,16:64,32:96,64:192 --rounds 2 --output "$RUN/baseline"
python3 -B scripts/h20/analysis.py --paired "$RUN/baseline" "$RUN/official" --csv "$RUN/paired.csv"
```

`--paired` 会逐轮核对输入摘要、长度和停止原因。各轮独立计算分位数，再取各轮中位数。`_pct` 是新值相对旧值的变化百分比，延迟为负代表缩短。`same` 是两侧输出文本摘要一致的次数，`same_spec` 是响应里的投机统计一致次数，分母为 `compared`。这些计数覆盖所有轮次，不能替代精度评估。压测配置不含模型路径或内容摘要，仍需自行核实两次加载的是同一份模型。

## 单并发解码分析

使用包含 `nsys` 的 Linux 环境，在空闲 H20 上运行。下面的采集只把两条测试请求写入追踪，预热和前十条请求不计入内核统计。另测逐行 FP8、关闭投机时替换为对应参数。

```bash
python3 -B scripts/h20/nsys_decode.py capture "${OFFICIAL[@]}" --depth 3 --kv bf16 --output "$RUN/nsys"
python3 -B scripts/h20/nsys_decode.py report "$RUN/nsys" --out "$RUN/steps.csv"
```

`capture` 生成的 `steps.csv` 可由 `report` 离线重算，输出路径必须未被占用。每个完整解码步骤从目标模型的嵌入算子开始，截止到最后一次词表读出。投机上限 3 时只取有 3 个候选的完整四行验证步骤。未计入草稿执行、提交、HTTP 或上下文预填充。

各组按单条 CUDA 流上相邻内核的启动时差分摊微秒，最后一个内核计自身耗时。前一内核对应的区间包含启动间隙。每一步各部分加总须和目标段实测时间相等，各分项的中位数不一定可加。多流、非 40 层模型、算子名变动或者步骤边界不符时，先重新确认对应关系。性能结论用没有分析器、没有 `--timings` 的单独运行。

## 固定到达速率与过载

```bash
python3 -B scripts/h20/arrival.py "${OFFICIAL[@]}" --rates 8,12,16 \
  --count 192 --burst 8 --client-limit 64 --slo-ttft-ms 2000 --slo-tpot-ms 50 \
  --output "$RUN/arrival"
python3 -B scripts/h20/arrival.py "${OFFICIAL[@]}" --rates 32 --count 192 \
  --slots 8 --capacity 8192 --max-in-flight 32 --queue-ms 550 --burst 64 \
  --output "$RUN/pressure"
```

每秒按指定速率到达，每批同时发出 `burst` 个请求，每个速率单独计量。限制同时在途客户端至多 64，满额记为 `client_drop`，不积压补发。HTTP 429 记为 `overloaded`，明确的排队超时 503 记为 `queue_timeout`，其余错误使测试失败。每档核对服务端计数差值和 KV 回收。

`lag_ms` 包含负载发生器的发出延迟。`goodput_rps` 只计从目标到达时刻起同时满足首字和 TPOT 预算的完整请求，按发出窗口与实际结束时间中较长的时间折算。示例延迟预算不代表生产承诺。增加 `--legacy-scheduler` 在同一构建产物上重跑旧调度。

## 正确性、稳定性与监控

```bash
python3 -B scripts/h20/isolation.py "${OFFICIAL[@]}" --lengths 768 1024 1025 1536 \
  --count 192 --concurrency 64 --output "$RUN/isolation"
python3 -B scripts/h20/service_checks.py "${OFFICIAL[@]}" --output "$RUN/service"
python3 -B scripts/h20/soak.py "${OFFICIAL[@]}" --seconds 1800 --concurrency 64 \
  --separate-admin --prometheus "$(command -v prometheus)" --output "$RUN/soak"
```

`isolation.py` 检查是否返回其他请求的六位编号，另报完全正确、未命中和截断。它只能发现这个数据集能触发的错误。需搭配权重审计、算子逐位对照和业务精度评估。

`service_checks.py` 在独立进程中验证取消、重试、过载、输入、超时、探针与排空路径。可用 `--scenarios rollout admin overload deadline kv_pressure frames` 选取子集。`rollout` 用部署手册的资源限制和示例联合目标启动服务，核对实际生效配置与端口隔离，再通过 `preflight.py --generate --verify-recovery` 在独立副本上跑一次短 SSE，核对请求用量并连续两次检查资源回收。`kv_pressure` 在 4,096 个 KV token、6 个槽位下检查先到的大请求能否获得资源，另测等待中的取消和空间回收。`frames` 使用本地构造的 PNG 检查单请求图像超限、后续图像排队、聚合预算耗尽、恢复和实际编码计数。故意制造的排空超时应得到非零退出，其他正常停止需返回 0。

`soak.py` 交替使用 256 到 2,048 的多种输入长度，生成预算 32 到 192，覆盖主动断开、无效请求和恢复。每轮结束核对存活、就绪、HTTP 计数、发出量、成功量、KV 空间和资源。内存变化取最后四分之一与第二个四分之一的中位数之差，单次波动与持续增长需分开分析。提供 `--prometheus` 后独立启动一个临时本机 Prometheus，使用临时数据目录和 2 秒抓取周期，核对规则状态及仪表盘查询。未提供的可选系统指标会显式列出。

同时设置 `--prometheus` 和 `--separate-admin` 时，长测还会查询[管理端口与资源面板](../../deploy/h20/grafana-ops.json)。报告的 `ops_dashboard` 标识这组额外查询，验收工具会核对其与监听器配置是否一致。未启用独立管理口时仅校验基础面板和已启用的可选目标。

可在上述 `soak.py` 命令中增加 `--slo-ms 2000 50 500 10000`，按顺序指定首字、平均输出间隔、最长间隔和总耗时的毫秒目标。程序会检查达标请求与输出的计数守恒。在指定 Prometheus 时还会加载可选的有效吞吐规则，检查附加仪表盘的全部查询。核对达标与超标两种极端情况可执行 `service_checks.py` 的 `--scenarios slo slo_tight`。

## 离线验收

`acceptance.py` 读取本版本工具保存的场景子目录。它不启动模型、修改运行结果或执行发布。需要校验测试所用二进制时传入 `--binary`。固定速率测试会在所有档位结束且服务正常退出后写入 `result.json`，只有中间汇总的目录无法通过验收。长测会重新计算各轮请求数、token 计数、资源变化，并与结束时的指标快照对账。

```bash
python3 -B scripts/h20/acceptance.py arrival "$RUN/arrival/arrival" --binary "$BIN"
python3 -B scripts/h20/acceptance.py soak "$RUN/soak/soak" --binary "$BIN" \
  --min-seconds 1800 --require-prometheus
```

核对失败时进程以非零状态退出。以下门槛需要按部署目标显式指定，工具不设默认上线指标。

- 两种场景都可指定 `--min-attainment`，范围 0 到 1。固定速率场景逐档检查客户端达标请求数除以全部计划请求数，包含客户端未发出的请求。长测场景要求测试时启用 `--slo-ms`，检查服务端同时达标的成功生成占全部成功生成的比例。长测主动取消和故意发送的无效输入另行核对。
- 长测支持 `--max-anon-growth-mib`、`--max-gpu-growth-mib` 和 `--max-fd-growth`。使用最后与第二个四分位时间段的中位数差，至少需要 8 轮且必须有相应系统指标。
- `--require-prometheus` 要求长测保存 Prometheus 健康和面板查询结果。`--fail-on-alert` 还要求最后一次观测没有待触发或正在触发的告警。完整的历史告警需在外部监控系统核对。

完整 CUDA 和批处理回归命令见 [Hopper README](../../crates/perence-h100/README.md)。业务数据、模型分片、启动日志和原始追踪文件均应留在获准的存储位置。
