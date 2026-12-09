# Aster 与常见编程 Agent 的能力边界（2026-12-09）

核对日期：2026-12-09，北京时间。竞品部分依据本次访问到的官方文档；这些页面会继续更新，本文不是某个固定发布版本的复现报告。本文比较能力和编程模型，**没有进行同模型、同任务、同预算的成功率、延迟或成本 benchmark**。本次未安装竞品、调用真实模型或修改生产代码。

## 比较口径

Aster 当前同时包含终端工作区和 Python agent framework。对照时应分别比较：终端产品的日常使用体验，以及 SDK / runtime 的可编程能力。只拿 Claude Code 的交互界面与 Aster framework 比较，会遗漏 Claude Agent SDK；只拿旧版 OpenCode HTTP 客户端比较，也会遗漏当前 V2 的进程内 SDK。[A1] [C1] [O1]

## Claude Code 与 Claude Agent SDK

| 维度 | 本次核实的官方能力 | 对 Aster 定位的影响 |
| --- | --- | --- |
| 可编程 SDK | Claude Agent SDK 提供 Python 和 TypeScript，将 Claude Code 的 agent loop、内置工具和上下文管理开放为可编程库；可用于代码、研究及业务自动化。[C1] | 不能说 Claude 只能聊天、不能嵌入应用，或 Aster 独有 Python SDK。 |
| 自定义工具 | SDK 支持自定义工具和进程内 MCP server；Python 使用 `@tool` 与 `create_sdk_mcp_server`。工具可以访问应用侧实现。[C2] | “可以调用自定义 Python 函数”不是独有点。可比较的是 Aster 将字段、普通方法和生成方法统一在对象中的表达方式。 |
| 结构化输出 | 支持 JSON Schema，文档展示 Zod / Pydantic 的 schema 生成和验证；验证失败可重试，也存在重试耗尽、轮数限制等失败结果。[C3] | 不能声称只有 Aster 能返回类型化结果；应解释方法返回类型如何成为 Aster 的原生调用契约。 |
| 模型与部署 | 官方文档覆盖 Claude Platform、Amazon Bedrock、Google Vertex AI、Microsoft Foundry，以及经 gateway 接入的路径；SDK 的比较表明确其使用 Claude，与 Anthropic Client SDK 区分在 agent loop / tools 层。[C1] [C4] | Aster 的跨模型抽象可作为相对 Claude 官方产品路线的选择空间优势。但“支持多云”不等于支持任意模型，也不应宣称所有非官方兼容网关都不可用。 |
| 记忆与上下文 | Claude Code 有 `CLAUDE.md`、auto memory、规则文件、自动压缩和按路径作用域加载。文档明确这些指令属于上下文，不等于强制执行的配置或安全边界。[C5] | 有持久记忆、上下文压缩、项目说明本身不是 Aster 的独有优势。 |
| 技能、MCP、子代理 | SDK 官方能力表包含 MCP、skills、subagents、hooks、sessions；skills 通过文件系统设置加载，子代理可程序化定义。[C1] | 不宜把这些通用能力列作“别人没有”。需要比较调度、状态、恢复、可观测性等具体语义。 |
| 用代码组织工具 | Claude Code 已提供实验性 Code Mode：JavaScript 在一次调用中串联或并行调用工具，控制进入上下文的输出。当前默认关闭，有终端交互、模型、账号或部署、最低版本等适用限制。[C6] | “模型写代码作为 action”以及“只让必要中间结果进入上下文”均不能泛称 Aster 独有。Code Mode 是 JavaScript 工具组合；不能据此直接等同 Aster 的 Python 活对象执行模型。 |
| 沙箱与 Windows | Claude Code 内置 shell sandbox 使用 OS 机制限制文件系统和网络，目前文档支持 macOS、Linux、WSL2，明确不支持 WSL1 和原生 Windows。部分命令可按配置在沙箱外执行，因此也不能称全部执行始终被隔离。[C7] | Aster 若有实际验收过的原生 Windows microVM 路径，可针对这一具体执行边界比较；不能由此推导 Claude Code 完全不能在 Windows 使用。 |

## OpenCode

| 维度 | 本次核实的官方能力 | 对 Aster 定位的影响 |
| --- | --- | --- |
| 当前比较对象 | 当前主文档展示 V2，并单独链接 V1 文档。V2 有 CLI、终端 UI、桌面应用和可嵌入 SDK；安装说明提供 Windows 路径。[O2] | 旧版文档中的限制不能直接当作当前产品限制。 |
| 模型供应商 | 官方 providers 文档列出多个云供应商、本地模型与兼容端点配置，包括 Ollama、LM Studio 等。[O3] | 模型自由度不能作为相对 OpenCode 的独有优势。支持接入也不证明所有模型具有同等工具调用质量。 |
| SDK / 扩展 | V2 的 `@opencode/sdk` 直接在当前进程创建 runtime；另有 `@opencode/client` 访问独立服务器，二者不是同一种部署方式。官方还提供 server plugins 的扩展路径。[O1] [O4] | 不能描述 OpenCode 只能操作终端或只有远程 HTTP wrapper；嵌入式 runtime 已有官方方案。 |
| 代码执行 | 内置 `execute` / Code Mode 让模型用 JavaScript 组合和并行调用工具，并保留中间值；runtime 本身没有直接 filesystem、imports、timers，但可 `fetch`，其他操作通过工具。[O5] | Aster 的差异应落到 Python `self`、业务对象、方法接口及状态语义，不能只落到 CodeAct 名称。该 JavaScript 限制也不等于整个宿主执行环境已有 OS 沙箱。 |
| 工具、技能、MCP、子代理 | 官方工具文档覆盖 `task` 子代理、`skill`、MCP 及内置文件和 shell 等工具。[O5] | “能扩展工具、加载技能、接 MCP、调子代理”均不是独有点。 |
| 上下文 | 官方提供 compaction；对话会有上下文上限，压缩通过保留摘要等方式继续任务，具体行为可配置。[O6] | 不能声称 OpenCode 没有上下文管理。本次未完整审计其长期记忆实现，不将未核实当作缺失。 |
| 权限 / 隔离 | 官方 permissions 提供 `allow`、`ask`、`deny` 及工具/路径等匹配规则。[O7] | 权限确认与 OS 级隔离应分开比较。本次未验证一个可直接等同 Aster microVM 的 OpenCode 默认 OS 沙箱，不作“绝对没有沙箱”的结论。 |
| 结构化输出 | 本次确认了当前 SDK / HTTP API 的可编程能力，但没有完成 V2 中与 Aster Pydantic 返回契约一一对应的结构化输出路径核验。[O1] [O4] | 标记为未核实，不能写成不支持；尤其不应混用 V1 的 API 示例来断言 V2 行为。 |

## 可以支持的判断

### Codex 的补充边界

本次同时核对 OpenAI 官方说明：Codex 提供 Python 与 TypeScript SDK，Python SDK 通过本地 app-server 的 JSON-RPC 接口运行；配置允许自定义供应商和 Ollama / LM Studio 等本地路径；Windows 有原生沙箱。因此，“有 Python SDK”“可以换模型”“能在原生 Windows 隔离执行”不能作为相对 Codex 的独有点。[X1] [X2] [X3] 本次不比较其与 Aster 的任务成功率，也未验证任一任意模型在两套 runtime 中的同等兼容性。

### 当前 Aster 本地实现与适用价值

| 已核对的能力 | 本地依据 | 可以表达的价值与边界 |
| --- | --- | --- |
| Python 对象、方法合同与活对象执行 | [tour](tour.md)、[Predict](../src/aster/strategies/predict.py)、[CodeAct](../src/aster/strategies/codeact.py) | 适合把 Python 业务对象、算法、数据库访问工具与生成步骤组合起来；区别在对象/方法表达方式，不在是否拥有 SDK。持久 REPL 的局部变量作用域是一轮生成方法调用，并非所有跨会话对象都自动持久化。 |
| 完成检查可由宿主执行与记录 | [Verification.require_passes](../packages/aster-cli/src/aster_cli/coding/verification.py)、[CodingAgent.verify](../packages/aster-cli/src/aster_cli/coding/agent.py) | 配置 required checks 后可阻止缺少当前证据的完成声明，任务状态可恢复；范围受显式文件和检查合同约束，不是对任意修改自动证明正确。 |
| 共享任务预算与恢复规则 | [Task budgets](task-budget.md)、[recovery](../packages/aster-cli/src/aster_cli/coding/recovery.py) | 能围绕子代理、摘要、重试、恢复建立累计调用/token/时间合同；预算需启用，token 在响应后结算，不是供应商硬消费上限。未知副作用需要核对，不承诺 exactly-once。 |
| 方法级调用树和上下文诊断 | [Tracing](concepts/tracing.md)、[终端上下文检查器](../packages/aster-tui/README.md) | 能连接普通 Python 方法、生成调用、代码 cell、工具调用，适合定位失败、重复请求和状态问题。分类 token 是按文本大小分摊的估计，矩阵格数是近似可视化。 |
| 模型与宿主集成 | [Model configuration](model-configuration.md)、[local models](local-models.md)、[ACP](../packages/aster-acp/README.md) | 可复用已配置模型与工具于终端、编辑器和 Python 应用。多模型也存在于 OpenCode/Codex，价值需要结合具体工作流展示。 |
| 可选 Windows microVM | [Microsandbox assessment](microsandbox-assessment.md) | Aster 已有原生 Windows / WHP 下执行生成 Python 的 microVM 路径，区别于 Claude Code 当前原生 Windows 内置 shell sandbox 边界。模型请求与代理到宿主的 `self.*` 工具仍在宿主执行，不应宣传所有动作都在 VM 中。 |

上述路径来自当前本地文档和源码核对。会话早先跑过 Windows 非压力沙箱套件（313 passed、9 skipped）及 DeepSeek 两次调用的 VM 合成回环；这些证明相应路径可运行，不能代替真实编码任务或竞品对照验收。仓库也已有[小任务验收](../results/terminal-acceptance-20261120-candidate12/report.md)和[三项真实任务试运行](../results/real-work-trial-20261120/README.md)，但日期、模型、任务与完成判据不同，不能据此声称优于 Claude Code。

### 定位建议（判断，非 benchmark 结论）

建议优先突出“面向 Python 团队、可嵌入业务系统的 agent 运行时”，用一条真实业务流程展示类型化输入输出、确定性检查、异常恢复和累计预算。终端与编辑器可作为同一运行时的入口。验证优势应使用固定任务、固定验收、记录模型版本和预算的对照；能使用同一模型时保持同一模型，不能时明确比较的是完整产品组合。记录完整交付率、人工接手次数、总 token / 实付费用和耗时，区分模型能力、工具设计与运行时贡献。

基于本地 README 与以上官方能力，**Aster 更值得验证和表达的是一套 Python 对象编程模型**：字段保存状态、普通方法提供确定性能力、`...` 方法生成结果、docstring 提供指令、类型注解约束接口。它让开发者沿用 Python 对象和编排代码组织智能任务。[A1] 这是编程方式和工程集成上的差异；“更省代码、更易测试、更便宜、更可靠”需要相应项目样例或实验才能升级为量化结论。

同样应区分“有这个功能”与“具体语义更合适”。记忆、技能、MCP、子代理、SDK、结构化输出以及代码式工具调用都已经出现在竞品官方产品中。[C1] [C3] [C5] [C6] [O1] [O5] Aster 的相关实现已按上表核对，但这些实现并未经过竞品对照实验，不能仅凭 feature 名称判断领先。

## 来源

以下均为第一方文档。本地仅复核上文相关路径，没有进行全库审计。未对照固定 tag 的竞品文档，不能作为安装版本的支持承诺。

- [A1] [Aster README](../README.md)
- [C1] [Claude Agent SDK overview](https://platform.claude.com/docs/en/agent-sdk/overview)
- [C2] [Claude Agent SDK custom tools](https://platform.claude.com/docs/en/agent-sdk/custom-tools)
- [C3] [Claude Agent SDK structured outputs](https://platform.claude.com/docs/en/agent-sdk/structured-outputs)
- [C4] [Claude Code third-party integrations](https://code.claude.com/docs/en/third-party-integrations)
- [C5] [Claude Code memory](https://code.claude.com/docs/en/memory)
- [C6] [Claude Code Code Mode](https://code.claude.com/docs/en/code-mode)
- [C7] [Claude Code sandboxing](https://code.claude.com/docs/en/sandboxing)
- [O1] [OpenCode V2 SDK](https://opencode.ai/docs/build/sdk/)
- [O2] [OpenCode V2 documentation / installation](https://opencode.ai/docs/)
- [O3] [OpenCode providers](https://opencode.ai/docs/providers/)
- [O4] [OpenCode client](https://opencode.ai/docs/build/client/) and [HTTP API](https://opencode.ai/docs/build/api/)
- [O5] [OpenCode tools](https://opencode.ai/docs/tools/)
- [O6] [OpenCode compaction](https://opencode.ai/docs/compaction/)
- [O7] [OpenCode permissions](https://opencode.ai/docs/permissions/)
- [X1] [Codex SDK](https://learn.chatgpt.com/docs/codex-sdk)
- [X2] [Codex advanced configuration](https://learn.chatgpt.com/docs/config-file/config-advanced)
- [X3] [Codex Windows sandbox](https://learn.chatgpt.com/docs/windows/windows-sandbox)
