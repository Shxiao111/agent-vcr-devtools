# agentvcr — 本地优先的 Agent 轨迹录制回放、Time-Travel Fork 调试与回归评测

`agentvcr` 是一个**不改 Agent 一行代码**的本地调试工具：把 Agent 的 LLM 流量（OpenAI / Anthropic，HTTP + SSE 流式）
和 MCP 工具流量（stdio / Streamable HTTP）透明地录进 Git 友好的 `.vcr.jsonl` 磁带，然后可以

- **离线回放**：0 次上游调用、0 个写副作用、确定性复现；
- **从第 k 步 Fork**：改 System Prompt / 伪造第 k 步工具输出 / 换模型，只重跑 k 之后的步骤；
- **自动诊断**：8 条确定性规则 0 token 毫秒级标红并给出根因步（可选 L2 LLM 归因）；
- **回归评测**：一组任务跑 k 次，算 pass@k / pass^k，输出 v1 vs v2 回归 Diff；
- **导出**：OpenTelemetry GenAI 语义约定的 OTLP/JSON，可送入 Jaeger / Langfuse / Phoenix。

单进程 Web UI（`agentvcr ui`，无需 Node）提供 Trace 列表与 Fork DAG、FTS5 全文搜索（提示词 / 工具参数 / 输出）、步骤时间轴、可折叠可复制的载荷检查、“根因步 → 预填 Fork 编辑器”一键跳转和主/子分支并排 Diff。

![30 秒演示：录制 → L1 标红根因步 → 从根因步 Fork → 零副作用验证 → 回归 Diff](docs/demo.svg)

<sub>动图由 `uv run python eval/make_demo.py` 基于 mock 上游的真实 CLI 输出生成。</sub>

## 核心特性

| 能力 | 说明 |
|---|---|
| 双协议透明代理 | 只需把 `OPENAI_BASE_URL` / `ANTHROPIC_BASE_URL` 指向代理；SSE 采用 Tee 零拷贝透传（字节先给客户端，再旁路重组），分片 `tool_calls` / `input_json_delta` / `thinking` 完整重组 |
| MCP 拦截 | `agentvcr mcp-stdio -- <server cmd>` 包装 stdio server；`--mcp-upstream name=url` 反代 Streamable HTTP；按 JSON-RPC id 配对；server 往 stdout 打日志记为 `STDIO_POLLUTION` 告警而不是让客户端崩溃 |
| 落盘前脱敏 | 所有步骤（含原始 SSE 块）写盘前经过 Redactor：Authorization/Cookie 头、API Key/Bearer/JWT/云厂商 token 正则、敏感字段名 |
| 三级容错匹配 | Strict 哈希 → Canonical 归一化（去易变字段、键排序、UUID/时间戳掩码）→ 模糊匹配（同工具名 + 逐消息相似度下限 + 数字与否定词必须一致，`42`→`43`、`do`→`do not`、加/删“不”都不会命中旧录音）；Occurrence 游标保证连续同名调用按顺序取到第 1、第 2 次录制；未命中输出字段级 Diff |
| 写工具隔离 | 离线回放永不访问上游；写工具（`send_*`/`db_insert`/`delete_*`… 或 `--write-tool` 指定）未命中时返回 blocked 桩；Fork 中写工具默认冻结 |
| 双层 Fork | 见下节，边界明确 |
| 诊断 | L1：重复同参死循环、参数 Schema 违规、未处理工具错误、空/截断响应、STDIO_POLLUTION、Token 突增、超步数、幻觉工具名（MAST 标签）；L2：按 L1 锚点压缩轨迹后交给任意 OpenAI 兼容模型归因 |
| 评测 | JSON suite + 终态断言、pass@k / pass^k、A/B 换位去偏 LLM Judge、Markdown/HTML 回归报告、pytest 插件 `@pytest.mark.vcr_cassette` |

### Standalone Fork 与 Hybrid Checkpoint Fork 的边界

agentvcr 是进程外代理，**它看不到、也不会改写你 Agent 进程里的私有内存变量**。因此提供两种语义不同的 Fork：

| | Standalone（默认，`--mode standalone`） | Hybrid Checkpoint（`--mode hybrid`） |
|---|---|---|
| 怎么跑 | 前 k-1 步从父磁带复制（标记 replayed）；从第 k 步起由 agentvcr **内置的标准 tool-calling 执行器**接管 LLM ↔ MCP 循环 | **重新启动你的 Agent 进程**；前 k-1 步由代理瞬时从磁带应答（0 token / 0 副作用），第 k 步注入你的编辑，之后切回真实上游 |
| 宿主内存态 | 不涉及：执行器不知道你的 Agent 的私有状态和自定义控制流 | 由你的 Agent 真实执行自身代码重建（不是代理“写进去”的） |
| 适用 | 标准 ReAct/tool-calling 循环，想要最快的改 Prompt / 改工具输出试验 | 有自定义记忆、规划器、多 Agent 编排等宿主逻辑 |
| 前提 | 父轨迹即可 | 需要可重跑的 Agent 命令（`agentvcr run` 会记录命令与 cwd；或在 `--` 后给出） |
| 写工具 | 默认冻结（blocked 桩），`--allow-writes` 放行 | 同左 |

## 安装

要求 Python ≥ 3.12、[uv](https://docs.astral.sh/uv/)；仅改前端时需要 Node 18+。

```bash
uv sync                        # 安装依赖（含 dev 组：pytest、openai、anthropic 等，演示 Agent 需要）
cd web && npm install && npm run build && cd ..   # 构建 UI 到 src/agentvcr/server/static/（该目录被 gitignore，新克隆需执行一次）
uv run agentvcr --help
```

> 若希望 venv 放在仓库外，设置 `UV_PROJECT_ENVIRONMENT`（例如 `C:/Users/<you>/.venvs/agentvcr`）后再执行 uv 命令。
> 走系统代理的机器上，agentvcr 自己的 httpx 客户端不读取代理环境变量，`agentvcr run` 也会把 127.0.0.1 加入子进程的 `NO_PROXY`。

## 快速开始（本地 mock LLM，零成本）

下面用仓库自带的演示 Agent（OpenAI/Anthropic SDK + 本地 MCP server，含读写工具）和 mock LLM 跑通完整调试闭环。
`mock-agent-bug` 模型会给 `db_insert` 传字符串而非对象、重试 3 次后谎称“已保存”。

```bash
# 终端 1：mock LLM 上游
uv run python eval/mock_llm_server.py --port 9100

# 终端 2（bash；pwsh 用 $env:NAME="..." 设置变量）
export AGENT_MODEL=mock-agent-bug OPENAI_API_KEY=sk-fake DEMO_STATE_DIR=$PWD/.agentvcr/demo_state
export MCP_SERVER_CMD='["agentvcr","mcp-stdio","--name","demo","--","python","mcp_server.py"]'   # 相对路径相对于 examples/demo_mcp_agent

# 1) 录制（agent 进程内无需任何改动）
uv run agentvcr run --record bug.vcr.jsonl --openai-upstream http://127.0.0.1:9100 -- python examples/demo_mcp_agent/agent.py
uv run agentvcr ls

# 2) 诊断：0 token 标红，给出根因步与 fork 命令
uv run agentvcr diagnose <trace_id>

# 3) 离线回放：0 上游调用、0 副作用
uv run agentvcr run --replay bug.vcr.jsonl -- python examples/demo_mcp_agent/agent.py

# 4) 从根因步 Fork，改 System Prompt（写工具默认冻结）
echo "Always pass db_insert rows as a JSON object." > fix.txt
uv run agentvcr fork <trace_id> -k <root_step> --system-prompt @fix.txt
uv run agentvcr fork <trace_id> -k <root_step> --mode hybrid --system-prompt @fix.txt   # 重跑宿主 Agent

# 5) 打开 UI 查看时间轴、Fork DAG 与分支 Diff
uv run agentvcr ui            # http://127.0.0.1:8800
```

## 接入真实 Agent

```bash
# 方式 A：agentvcr run 自动起代理并注入 OPENAI_BASE_URL / ANTHROPIC_BASE_URL / AGENTVCR_PROXY
agentvcr run --record runs/today.vcr.jsonl -- python my_agent.py

# 方式 B：常驻代理（默认 127.0.0.1:8787），自己设置环境变量
agentvcr proxy --record runs/today.vcr.jsonl --mcp-upstream fs=http://localhost:3001/mcp
export OPENAI_BASE_URL=http://127.0.0.1:8787/v1 ANTHROPIC_BASE_URL=http://127.0.0.1:8787

# MCP stdio server：在 Agent 的 MCP 配置里把 server 命令包一层
agentvcr mcp-stdio --name fs -- npx -y @modelcontextprotocol/server-filesystem .
```

非标准命名的写工具用 `--write-tool <name>`（可重复）声明。磁带默认已脱敏，可以直接提交到 Git。

## 命令速查

| 命令 | 作用 |
|---|---|
| `agentvcr proxy [--record F \| --replay F] [--port 8787] [--openai-upstream U] [--anthropic-upstream U] [--mcp-upstream name=url] [--write-tool T]` | 前台运行 LLM + MCP 代理 |
| `agentvcr run [--record F \| --replay F] -- <cmd>` | 进程内代理 + 运行 Agent 命令，结束后打印统计 |
| `agentvcr mcp-stdio [--proxy URL] [--name N] -- <server cmd>` | 包装 MCP stdio server |
| `agentvcr ls` / `agentvcr import F...` | 列出 / 导入轨迹 |
| `agentvcr diagnose TRACE [--l2] [--json]` | L1 规则诊断（+ 可选 L2 归因） |
| `agentvcr fork TRACE -k K [--mode standalone\|hybrid] [--system-prompt S\|@file] [--tool-output S\|@file] [--model M] [--allow-writes] [-- cmd]` | Time-Travel Fork |
| `agentvcr eval SUITE.json [-k 3] [--label v1] [--out F] [--set ENV=v]` | 回归评测，pass^k < 1 时退出码 1 |
| `agentvcr eval-diff V1.json V2.json [--md F] [--html F] [--judge]` | v1 vs v2 回归报告 |
| `agentvcr export-otel TRACE [--out F] [--endpoint http://localhost:4318] [--header k=v]` | 导出 OTLP/JSON 或直接推送 |
| `agentvcr ui [--port 8800] [--no-open]` | DevTools UI + JSON API |

退出码：0 = 成功；1 = `eval` 的 pass^k < 1；`run` 透传 Agent 进程的退出码；2 = 用户错误（trace 或文件不存在、`-k` 越界、suite 或磁带格式错误、collector 推送失败），只打印一行 `error: …`。

`TRACE` 可以是 trace id 或 `.vcr.jsonl[.gz]` 路径。数据默认存放在 `./.agentvcr/`（`AGENTVCR_HOME` 可改）。

## 回归评测与 pytest

```bash
agentvcr eval examples/demo_mcp_agent/eval_suite.json -k 3 --label v1 --out v1.json --openai-upstream http://127.0.0.1:9100 --anthropic-upstream http://127.0.0.1:9100
agentvcr eval examples/demo_mcp_agent/eval_suite.json -k 3 --label v2 --out v2.json --set AGENT_MODEL=mock-agent-bug --openai-upstream http://127.0.0.1:9100 --anthropic-upstream http://127.0.0.1:9100
agentvcr eval-diff v1.json v2.json --md diff.md --html diff.html
```

suite 格式见 `src/agentvcr/eval/runner.py` 文档字符串；断言支持 `output_contains`、`output_not_contains`、`tool_ok`、
`no_tool_errors`、`file_contains`、`max_llm_steps`、`no_l1_errors`。

pytest 插件随包自动注册：

```python
@pytest.mark.vcr_cassette("tests/cassettes/flow.vcr.jsonl")   # 有磁带则回放，否则录制；--vcr-record 强制重录
def test_flow(vcr):
    subprocess.run(["python", "agent.py"], env=vcr.env, check=True)
# 回放模式下出现任何磁带未命中、上游调用或写工具外泄都会让测试失败
```

L2 归因与 LLM Judge 使用任意 OpenAI 兼容端点：`AGENTVCR_L2_BASE_URL` / `AGENTVCR_L2_API_KEY` / `AGENTVCR_L2_MODEL`（见 `.env.example`）；
未配置时退化为 0 token 的确定性启发式，不会报错。

## 基准实测（`eval/run_benchmarks.py`，结果归档于 `eval/results/`）

全部在本机（Windows 11）实测完成（`exp1`/`exp2`/`exp4`/`exp5` 用本地 mock LLM 与 Docker，`exp3` 的 LLM 两组用 `gemini-4-hydrogen-high` 实测，无估填）。

| 实验 | 结果 |
|---|---|
| **exp1 代理开销**（`exp1_perf/`） | Record 模式附加 TTFT p50：并发 1 / 10 / 30 = **+1.2 / +6.2 / +3.9 ms**（P95 +1.0 / +5.3 / +15.3 ms；p50 三档均 < 15 ms）；MCP stdio RTT p50 0.61 → 2.43 ms；代理 RSS 空闲 60.6 MB / 峰值 77.6 MB；`agentvcr ui` 冷启动 **1.69 s**、**66.2 MB**；对比 **Langfuse 官方 Docker 栈（`v4.97.0`，7 容器）**：冷启动 **27.56 s**（本平台快 **16.3×**）、空闲总内存 **1,949.2 MiB / ~1.90 GiB**（本平台省 **~29×**） |
| **exp2 匹配与写隔离**（`exp2_matcher/`） | 30 个场景（3 条录制 × 10 种扰动）：命中率 Strict 41.0% → Canonical 83.0% → 三级+游标 **100%**；Prompt 微调命中 0% / 0% / **100%**；错步命中 0；P10（整句换任务）误命中 0/41；agentvcr 实际写泄漏 **0/70 = 0%** |
| **exp3 故障诊断**（`exp3_diagnose/`） | 99 条公开轨迹（Who&When 80 + MAST 19，实测模型 `gemini-4-hydrogen-high`，0 报错）：纯 L1（0 token、4.10 ms/条）Top-1 **12.5%**（随机 7.8%）、Hit@3 27.5%、Macro-F1 0.072；原始 JSON 直喂 LLM Top-1 **36.2%**、责任 Agent **50.0%**、Macro-F1 **0.202**（实测总计 23,083 token/条）；**L1 锚点压缩 + L2** Top-1 **32.5%**、责任 Agent **51.2%**、Macro-F1 **0.183**，输入估算 **−89%**、实测总 token **−69%**（7,253 token/条） |
| **exp4 调试效率**（`exp4_mttr/`） | 10 个注入缺陷任务 × 5 轮修复 × pass^3：Fork 对比全量重跑，Token **−16%**、真实 LLM 调用 −34%、真实工具执行 **−83%**、真实写副作用 −87%、单 Bug 机器时间 68.6 → 52.0 s（−24%）；两组最终都达到 pass^3 = 100% |
| **exp5 模糊匹配阈值扫描**（`exp5_matcher_sweep/`） | `threshold` 0.6–0.95 × `MSG_FLOOR` 0–0.9 共 56 组，数字/否定保护开与关各一遍。默认 0.8 / 0.5 下，数字或否定词改动的难负样本误命中 **88/95 → 0/95**；P1–P9 召回保持 429/429，构造的良性改写 31/32。保护范围之外的改动（反义词、人名、数字单词等）仍误命中 **15/15** |

如何读这些数字：
- exp3：公开数据是纯消息日志（无结构化工具调用 JSON），因此纯 L1 仅能用文本启发式；加上 L2 后 Top-1 跃升至 32.5%、责任 Agent 达 51.2%（反超全量 JSON），同时实测总 token 下降 69%。
- exp5：只调阈值解决不了数字/否定问题，关掉保护时最严的 0.95 / 0.9 仍误命中 27/95，而良性改写召回只剩 7/32。默认值保持 0.8 / 0.5：降到 0.75 时 P10 出现 2/41 误命中，升到 0.85 时良性改写召回降到 26/32。难负样本与保护规则出自同一作者，0/95 只说明已覆盖的写法有效，不是真实流量上的误命中率。
- exp4：根因在 17 步中的第 11 步，越靠后的步骤上下文越长，所以 Token 降幅小于调用次数的降幅。MTTR 是 mock 下的机器时间，不含人工阅读时间。

复现：`uv run python eval/run_benchmarks.py exp1 exp2 exp3 exp4 exp5`（exp3 需先 `uv run python eval/prepare_datasets.py`）。

## 已知限制

- 模糊匹配按词面比较，不理解语义。数字和中英文否定词有硬保护，但反义词（enable→disable）、人名或环境名（staging→production）、数字单词（three→four）、时间单位（3 days→3 weeks）和 MCP 参数改名（`limit`→`offset`）仍可能命中旧录音。工具 schema 与采样参数里的改动也不在保护范围内。
- 数字保护宁可多报未命中：system prompt 里写了当天日期（如 `2026-12-24`）的 Agent，隔天回放会未命中，需要固定日期或重录。完整 ISO 时间戳和 UUID 按易变字段掩码，不受影响，因此只改它们也不会触发未命中。
- 公开数据集（Who&When / MAST）是消息日志，没有结构化工具调用，纯 L1 只能用文本启发式，根因步准确率仅略高于基线（搭配 L2 后 Top-1 升至 32.5%、责任 Agent 达 51.2%）。
- MCP Streamable HTTP：POST 的 SSE 响应边转发边录制，GET 流、DELETE 与 JSON-RPC batch 都会代理。GET 流里 server 主动发出的消息只转发、不录制，所以离线回放时 GET 返回 405（规范允许）。batch 成员逐条转发上游。
- Standalone Fork 按父轨迹录到的 `tools/list` / `tools/call` 建立 tool→server 映射；没见过的工具会对各 server 实时发 `tools/list` 查找。两个 server 暴露同名工具时取先录到的那个。
- Token 统计依赖上游返回的 usage；OpenAI 流式请求未开启 `stream_options.include_usage` 时为空。

## 开发

```bash
uv run pytest -q -p no:cacheprovider tests      # 单元 + 端到端
cd web && npm run build                         # 含 tsc 类型检查；以上两步即 CI（.github/workflows/ci.yml）的内容
node eval/ui_smoke.mjs http://127.0.0.1:8800/ 9222 out/   # 无头 Chrome UI 冒烟（先起 agentvcr ui 与 chrome --headless=new --remote-debugging-port=9222）
```
