# H20 单卡服务上线手册

[H20 功能索引与版本对照](../../docs/H20.md) · [高并发结果与回退依据](../../scripts/h20/results/official-fp8-high-concurrency/README.md)

适用于 Linux 上的 `perence-h100` 和 78 SM 的 H20-3e。请求处理和调度代码在 [perence-a100](../../crates/perence-a100/src/runtime.rs)，GPU 实现在 [perence-h100](../../crates/perence-h100/README.md)。这里的参数以单副本、单卡、前置网关为例。压测、调度回归和稳定性测试见 [验证手册](../../scripts/h20/README.md)。

## 1. 固定构建产物和模型

在仓库根目录构建。记录 Git 提交、二进制摘要、驱动、CUDA、cuBLAS、模型和 tokenizer 版本。新机器先完成显存、宿主机内存、文件描述符和冷盘启动测试。服务用户应只读访问已完成摘要校验的模型目录。直接加载期间会持续 mmap PLE，升级时保留旧目录直到所有旧进程退出。

```bash
export CUDA_HOME=/usr/local/cuda
cargo build --release --locked -p perence-h100 --features hopper --bins
sha256sum target/release/perence-h100
nvidia-smi --query-gpu=index,name,driver_version,memory.total --format=csv
```

先给 `MODEL`、`DRAFT` 赋值，分别指向官方 Qwen4-35B-A3B-FP8 和配套 DFlash2 目录。以下 Bash 公共参数适合在同机网关后灰度。数值是可复现实验起点，具体容量和时限需要按实际输入、输出和延迟预算校准。

```bash
export CUDA_VISIBLE_DEVICES=0
export PERENCE_MOE_SCHEDULE=down
SERVER=target/release/perence-h100
COMMON=(
  --host 127.0.0.1 --port 8000 --admin-listen 127.0.0.1:9901
  --slots 64 --capacity 1048576 --prefixes 0 --shortlist 0
  --max-seq-len 16384 --max-output-tokens 12288
  --max-in-flight 64 --max-preparing 8 --max-http-connections 256
  --max-request-bytes 16777216 --max-buffered-bytes 268435456
  --max-source-pixels 33554432 --max-image-buffer-bytes 2147483648 --max-websockets 0
  --header-timeout-ms 10000 --write-timeout-ms 30000
  --queue-timeout-ms 30000 --inference-timeout-ms 120000
  --worker-timeout-ms 120000 --drain-timeout-ms 160000
)
```

每张卡仅运行下面一个实例。官方 FP8 的路由专家维持 128×128 分块缩放，保留 BF16 共享专家和 BF16 主投影。直接读取分片，无需生成 H8 中间文件。

```bash
"$SERVER" "$MODEL" --direct-safetensors --draft-model "$DRAFT" --draft 3 --kv-dtype bf16 "${COMMON[@]}"
```

原生逐行 FP8 使用从 BF16 checkpoint 和配套草稿预打包的 `ROW_H8`。构建与校验方式见 [打包说明](../../crates/perence-h100/README.md#build-and-pack)。第二个路径提供匹配的 tokenizer。本例沿用其原生 FP8 E4M3 KV。对比权重量化本身时，两边应显式选同一种 KV。

```bash
"$SERVER" "$ROW_H8" "$MODEL" --draft 3 --kv-dtype fp8 "${COMMON[@]}"
```

关闭投机时用 `--draft 0`，同时去掉 `--draft-model`。正式运行用服务管理器监护进程，确保 TERM 能直接送达。若采用包装脚本，以 `exec` 启动服务。

## 2. 探针与摘流

```bash
curl --fail --silent --show-error http://127.0.0.1:9901/livez
curl --fail --silent --show-error http://127.0.0.1:9901/readyz
curl --fail --silent --show-error http://127.0.0.1:9901/metrics | grep '^perence_server_info'
curl --fail --silent --show-error http://127.0.0.1:8000/v1/models
```

| 检查 | 语义 | 部署动作 |
| --- | --- | --- |
| 启动 | 启动及恢复完成后，`/readyz` 才可用 | 启动探针预算覆盖慢盘和冷读尾延迟，上线前额外做一次真实生成 |
| 就绪 | `/readyz`、`/health`、`/ping` 检查工作线程且未摘流 | 503 或连接失败时从负载均衡摘除。正常排队用准入计数判断 |
| 存活 | `/livez` 检查通道和忙碌线程的进度 | 空闲进程可长期无 token。连续失败要由外部管理器重启 |
| 监控 | 独立端口只提供探针和 `/metrics`，连接上限 16，读头及写阻塞时限 5 秒 | 启用 `--admin-listen` 会移走业务口的 `/metrics`。业务口保留健康接口 |

探针与业务请求共享进程，独立端口能隔离连接额度。若使用 Pod 内回环地址，通过同一网络命名空间的代理或容器内 exec 探针读取。若直接使用 Pod IP，显式设置绑定地址并限制管理端口的来源。

滚动发布时先撤掉后端流量，等待路由传播，再发 SIGTERM。SIGINT 也能触发摘流。已接收的请求继续处理，等待 HTTP 响应写完。超过 `--drain-timeout-ms` 后进程返回错误。终止宽限期需覆盖摘流传播、排空与清理。本例建议从 190 秒开始演练。同步 CUDA 调用或驱动卡死可能阻塞进程内定时器，务必配置外部强制结束和替换实例的策略。

### 放量前核对单副本

在应用容器或同一网络命名空间内运行下方脚本。先安装 `aiohttp` 和 `prometheus-client`。端口必须指向同一实例的本机回环地址，不能经过多个副本共用的负载均衡。官方与逐行 FP8 的模型名可以相同，脚本还会检查实际的权重类型、KV 格式、加载方式、调度策略和草稿上限。

```bash
python3 -B scripts/h20/preflight.py --port 8000 --admin-port 9901 \
  --weights official_fp8 --kv bf16 --loader direct --scheduler h20 --draft 3 \
  --expect prefix_slots=0 --expect max_in_flight=64 --expect max_preparing=8 \
  --expect max_seq_len=16384 --expect max_output_tokens=12288 \
  --expect max_websockets=0 --expect inference_timeout_seconds=120
```

- 默认只发 GET，同时检查就绪、存活、摘流状态、模型列表和两个端口的路由隔离。逐行示例把权重、KV 和加载参数改为 `--weights row_fp8 --kv fp8 --loader image`。启动参数与预期不符、实例不可用或超过总时限（默认 15 秒）时返回非零。
- `--expect` 可重复指定无标签的数值指标，省去 `perence_` 前缀。要核对联合目标可加 `--slo-ms 2000 50 500 10000`，四个零要求关闭，省略则跳过该项。
- 确认实例可承接测试流量后加 `--generate`。它会再发一次最多 8 个 token 的合成流式请求，检查内容、用量与结束标记，计入请求指标。该检查验证生成链路，模型内容和二进制版本仍须另行独立校验。

首次放量前，在**尚未接入其他流量**的副本上将 `--generate --verify-recovery` 一起追加到上述命令。此时会用同一个总超时预算检查以下条件。

1. 发出合成请求前，实例必须空闲。探测只发送一条请求。无需业务网关、外部告警或额外管理权限。
2. SSE 完成后，工作线程可能仍在提交状态和回收槽位。脚本每隔 50 ms 复核，要求连续两次无在途、无排队、无准备任务，HTTP 和图像缓冲、KV 预留都已释放。关闭前缀缓存时 KV 必须全部空闲，开启时允许保留缓存页。输出中的 `all_kv_free` 反映最终观察。
3. 检查权重、KV 类型、调度、草稿、加载方式、运行时间与计数器。成功请求只允许增加一次，输入、生成和已发出 token 增量须与 SSE 用量相符。其他请求计数有变化也会失败。优先排查两个端口是否属于同一副本、是否已接入其他流量或中途重启。

`verification_ms` 含等待下一次采样的时间，不能当作单次 GPU 回收耗时。常规存活和就绪探针继续使用 GET。不要在有正常流量的副本上用独占计数检查来决定是否重启。

## 3. 容量与超时

| 配置 | 默认值 | 需要关注的行为 |
| --- | --- | --- |
| `--slots`、`--capacity` | 64、1,048,576 | GPU 槽位和 KV 总 token 数。页大小 256，按请求上限预留，容量须为页的整数倍 |
| `--max-seq-len`、`--max-output-tokens` | 总容量、单请求上下文上限 | 检查输入加最大输出减 1。请求省略输出长度时默认取 4,096 和配置上限的较小值 |
| `--max-in-flight` | 槽位 × 5 | 从准入到响应结束。断开后仍在后台处理的输入继续占额度 |
| `--max-preparing` | 在途上限与 16 的较小值 | 控制 CPU 分词、媒体处理及解析任务 |
| `--max-request-bytes`、`--max-buffered-bytes` | 64 MiB、1 GiB | 单请求及累计原始 HTTP 消息体预算。未知长度按单请求上限预留。还需为解析后对象、图像和队列预留空间 |
| `--max-source-pixels` | 33,554,432 | 单请求内缩放前各帧累计像素 |
| `--max-image-buffer-bytes` | 2 GiB | 准备完成后等待视觉编码或释放的 RGB 缓冲总预算。单请求本身超限返回 400，多请求占满时返回 429。准备阶段临时内存另受准备并发和像素预算约束 |
| `--max-http-connections` | 在途上限 × 2，限制在 256 到 65,536 之间 | 含已升级的 WebSocket。满额会关闭新连接，网关应设置更小的上游连接池 |
| `--header-timeout-ms`、`--write-timeout-ms` | 各 30 秒 | HTTP 读头和持续写阻塞。写入有进展会重置写计时 |
| `--max-websockets`、`--ws-idle-timeout-ms`、`--ws-session-bytes` | 在途上限、300 秒、64 MiB | 设连接上限为 0 可禁用 WebSocket。开启时同时约束单会话和总连接数 |
| `--queue-timeout-ms` | 30 秒 | 包括上传、准备、通道等待和取得 GPU 槽位之前的等待 |
| `--inference-timeout-ms` | 0，关闭 | 从分配槽位到终止事件的绝对时限。持续出 token 也会到期，工作线程在安全边界回收 |
| `--worker-timeout-ms` | 120 秒 | 忙碌的工作线程长时间未推进时探针失败。要高于已验证的最慢单步 |
| `--drain-timeout-ms` | 30 秒 | TERM 或 INT 后的排空预算 |

- H20 自动调度会优先收尾已切分的短预填充。KV 紧张时，某个等待中的请求自提交已满 500 毫秒且所需页仍不足，就暂停后续准入，直到该请求可以运行、超时或取消。此时可能有空槽，需同时观察等待时间、KV 余量和暂停次数。
- 400 或 413 先检查输入、图像、上下文和输出上限。429 表示准入压力。排队超时返回 503。容量拒绝和排队到期均带 `Retry-After: 1`。工作线程不可用或摘流也可能返回 503。
- 普通请求推理超时返回 504。已发出 HTTP 头的 SSE 应解析 `data` 内的 `error`，并核对终止事件。WebSocket 同样处理会话错误。客户端收到部分内容后自动重放可能重复计费或产生重复输出。
- 网关设置身份鉴别、租户限流、TLS、请求上限和分层超时。关闭 SSE 代理缓冲。清理外部伪造的租户与会话标头，受信网关重新注入。按敏感度设置 `Cache-Control: no-store`，禁止记录原始 prompt、图片、凭据和完整内容。此示例关闭前缀复用。

## 4. Prometheus 和 Grafana

服务自带 Prometheus 文本接口。复制 [prometheus.yml](prometheus.yml) 和 [perence.rules.yml](perence.rules.yml) 到监控实例。示例任务名 `perence-h20` 被规则和面板引用。默认示例采集业务口 8000，使用本文的独立管理口时改为 9901。下面的命令生成同机独立管理口配置，输入文件保持原样。

```bash
cd deploy/h20
CHECK_DIR=$(mktemp -d)
cp perence.rules.yml "$CHECK_DIR/"
sed 's/127.0.0.1:8000/127.0.0.1:9901/g' prometheus.yml > "$CHECK_DIR/prometheus.yml"
promtool check config "$CHECK_DIR/prometheus.yml"
promtool check rules perence.rules.yml
promtool test rules rules.test.yml
```

把规则与配置放在同一目录后再检查实际生效配置。合并到现有监控时保留任务名，确保 `job,instance` 唯一，配置自己的 Alertmanager 路由。导入 [grafana.json](grafana.json) 时选择 Prometheus 数据源。支持按实例过滤。

使用 `--admin-listen` 时，另可导入 [grafana-ops.json](grafana-ops.json) 排查管理端口和进程资源。它按独立监听器选择实例，沿用同一采集任务。管理口上限覆盖探针和抓取连接。读头超时可能来自空闲连接到期，结合 `up`、拒绝、写超时和连接错误判断。工作线程入口通道与内部等待槽位的请求分开计数。视觉面板区分输入准备、槽位等待和暂存区占用。检查进程锁页、换页前，先确认采样年龄和失败次数。

| 观察项 | 如何读数 |
| --- | --- |
| 实例身份 | `perence_server_info` 提供权重、KV、调度、草稿及加载模式。按部署版本保留外部发布标识 |
| 输出速度 | `rate(perence_emitted_tokens_total[5m])` 包括进行中和后来取消的输出。成功生成量用 `rate(perence_generation_tokens_total[5m])` |
| 连接 | `http_header_timeouts_total` 和 `admin_header_timeouts_total` 包含等待下一条请求时的空闲 Keep-Alive 到期。检查实际采集是否失败应看 Prometheus 的 `up` 及管理端拒绝、写超时与连接错误 |
| 失败 | `perence_requests_total{operation,outcome}` 按操作和终态统计。无效输入、取消、容量拒绝、排队到期、推理到期、服务不可用各自独立 |
| 首字 | `time_to_first_token_seconds` 计到服务端响应消费方收到首个模型 token。另看入口代理和客户端首个非空内容块 |
| 逐 token | `time_per_output_token_seconds` 为成功请求首尾 token 时间差除以输出长度减 1。单 token 请求无此项。`inter_token_seconds` 含投机验证突发 |
| 排队 | `preparation_wait_seconds` 与 `prompt_preparation_seconds` 分开计。工作线程收到提交至槽位分配看 `queue_duration_seconds`。槽位至首个预填充调度看 `prefill_wait_seconds`。分块间等待看 `prefill_resume_wait_seconds` |
| KV 和视觉 | 空闲 KV 扣除已承诺的后续增长得到 `kv_headroom_tokens`。上次调度因 KV 或图像暂存而跳过的请求分别看 `blocked_kv_requests`、`blocked_vision_requests`。`kv_admission_pauses_total` 统计为较早请求腾出 KV 而暂停新准入的调度次数 |
| 图像缓冲 | `image_buffer_reserved_bytes` 与 `image_buffer_limit_bytes` 对照。上限拒绝计入 `image_buffer_rejections_total`。网络断开后，尚未释放的图像仍然占用额度 |
| PLE 查表 | `prefill_ple_seconds`、`mixed_ple_seconds`、`decode_ple_seconds` 是各类已完成步骤内收集词表特征的主机端用时，已计入步骤耗时。仅回放前缀不查表，不计入这组直方图 |
| 存储 | `process_major_faults_total`、`process_minor_faults_total`、`process_read_bytes_total`、`process_write_bytes_total` 反映整个进程。主缺页和物理读同步上升时对照 PLE 耗时、缓存占用和存储端延迟，单项无法证明具体原因 |
| 采样 | `greedy_rows_total`、`ranked_rows_total`、`full_logit_rows_total` 反映目标模型回传的数据量与路径。对照 `decode_sampling_seconds` 排查 CPU 采样开销 |
| 内存与限流 | 每 5 秒采集一次 Linux 进程、可用的 cgroup v1/v2 数据。看匿名内存、文件映射、文件缓存、FD 和 CPU 限流周期。cgroup 可能包含其他进程，只展示本级有限配额。缺字段时相应曲线为空 |
| OOM | `cgroup_oom_kills_total` 读取 v1 `memory.oom_control` 或 v2 `memory.events` 中的 `oom_kill`。缺失时不导出，0 表示可读取且计数为零。`memory.failcnt`、`under_oom` 和 `oom_kill_disable` 均不能作为 OOM 终止次数 |
| 硬件 | 服务进程里的 GPU 字节数来自引擎分配。物理卡利用率、功率、温度、显存和 ECC 需另采集 |

表中省略前缀的服务指标统一加 `perence_`。直方图是服务端近似分位数。首个 token 和 token 间隔会覆盖后来被取消的部分流，成功时长和成功 token 计数只在完整生成后更新。

### 按请求衡量有效吞吐

首字 P95 和平均 token 间隔 P95 可能来自不同请求。需要判断同一条请求是否满足全部目标时，为同一业务池设置一致的阈值。以下数字只用于联调。图像、长文本和不同输出长度的生产目标需要分别标定。

```bash
COMMON+=(--slo-ttft-ms 2000 --slo-tpot-ms 50 --slo-gap-ms 500 --slo-duration-ms 10000)
```

四个参数均为非负整数毫秒。默认 0 关闭对应目标。只调整统计，服务超时仍由单独的时限参数控制。四项依次是首个模型 token、首尾 token 之间的平均间隔、相邻模型 token 的最大间隔和到生成完成事件的总耗时。等于阈值算达标。单 token 生成无需满足间隔条件。服务端记录响应消费方时间，客户端体验还会受到网络、代理和缓冲影响。

- 至少开启一项后，每次成功生成只在 `perence_slo_requests_total` 增加一次。标签 `result` 为 `met`、`missed` 或 `empty`。无输出单列。每项超标分别累计到 `perence_slo_misses_total`，同一请求可以有多个原因。
- `rate(perence_slo_output_tokens_total[5m])` 只计算满足全部目标的成功请求输出，在请求完成时入账。它和 GPU 的实时发出量会有时间差。
- 可选 [slo.rules.yml](slo.rules.yml) 依赖基础规则。在同一 Prometheus 的 `rule_files` 追加此文件后导入 [有效吞吐面板](grafana-slo.json)。`instance:perence_good_fraction:ratio5m` 以达标请求速率除以服务请求速率。分母包含容量拒绝、排队超时和服务失败，排除主动取消、无效输入与缓存管理。无有效请求或关闭计量时达标率为空。
- 示例告警的条件为进程已运行 5 分钟、未排空、5 分钟估算服务请求量至少 100 且达标率持续 3 分钟低于 95%。按业务契约调节阈值和样本量。分批升级时给新旧实例配置不同发布标签，避免 5 分钟窗口混合不同目标。

```bash
# 从仓库根目录执行
(cd deploy/h20 && promtool check rules slo.rules.yml && promtool test rules slo.rules.test.yml)
```

### 可选的单卡 NVML 采集

已有 DCGM 时可直接用现有采集。以下命令从仓库根目录运行，选择进程实际绑定的物理 GPU 完整 UUID。采集进程只绑定 127.0.0.1，单独监护，驱动阻塞不会占用推理工作线程。

```bash
python3 -m pip install aiohttp nvidia-ml-py
nvidia-smi --query-gpu=index,uuid --format=csv
python3 scripts/h20/gpu_metrics.py --uuid "$GPU_UUID" --check
python3 scripts/h20/gpu_metrics.py --uuid "$GPU_UUID" --port 9401
```

合并 [prometheus-gpu.yml](prometheus-gpu.yml) 的任务和 [gpu.rules.yml](gpu.rules.yml)，再导入 [grafana-gpu.json](grafana-gpu.json)。采样周期 5 秒，超过 15 秒或读取失败会标为不可用。还需由平台追踪容器重启、探针驱逐、节点异常、GPU Xid 与致命 OOM。进程退出后无法依靠它自身的计数器发现最后一次故障。

## 5. 灰度与回退

1. 在独占卡上验证两种 KV、权重加载、长短输入、业务图像、结构化输出、取消和超时。用固定样本对比准确率和语义质量。JSON 可解析仅代表格式正确。
2. 通过代理做真实客户端压测，按业务预算检查首字、TPOT、最大流间隔、整条请求、拒绝和总成功率。压测期间确认 KV 回收、CPU 限流、匿名内存、FD 和显存趋势。冷启动及升级时单独测试探针时限。
3. 接入告警接收方，演练停止流量、超时、进程重启和坏节点替换。先放少量流量，在业务高峰复核后逐步放量。
4. 发生排队回退时，重启加 `--legacy-scheduler` 可对照旧策略。H20 特定内核可用 `PERENCE_H20_VERIFY=0` 排查。官方 FP8 在主机支持 AVX-512 VBMI 和 BW 时会向量化 PLE 查表，使用原查找表并保留全部 BF16 位。需要对照时在进程启动前设 `PERENCE_PLE_VECTOR=0` 关闭。三个开关互相独立。整体回退使用已经验证的旧二进制和对应模型目录。
