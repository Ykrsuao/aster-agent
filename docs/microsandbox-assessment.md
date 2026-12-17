# Aster 沙箱架构（MXC 默认 + Microsandbox 可选）与原生 Windows 支持

更新日期：2026-12-16。实现保留 `CodeActConfig.execution_backend` 的 `inprocess` / `sandbox` 两种使用方式；启用 `sandbox` 时通过 `SandboxConfig.backend` 选择隔离引擎：

- **`backend="mxc"`（默认）**：基于 [Microsoft eXecution Container (MXC)](https://github.com/microsoft/mxc) 的 OS 原生进程沙箱（Windows 11 ProcessContainer、Linux Bubblewrap、macOS Seatbelt），通过工作区包 `packages/aster-mxc`（PyO3 + `mxc-sdk` v1）接入。直接运行宿主 Python 与 `.venv`，无 microVM 启动、OCI 镜像或路径重映射开销；由内核强制执行文件系统白名单与网络隔离，并通过 Windows 嵌套 Job Object（内存/CPU 限额）或 POSIX `RLIMIT_AS` / `RLIMIT_CPU` 施加资源约束。安装：`uv sync --extra sandbox`。
- **`backend="microsandbox"`（可选）**：硬件虚拟化 Linux microVM 后端（固定 `microsandbox==0.7.15`），提供独立 Linux 内核隔离。安装：`uv sync --extra microsandbox`。

以下为 2026-11-27 之前的 Microsandbox 0.7.15 / 0.8.3 历史评估与回退记录：

---

## 历史记录：Microsandbox 0.7.15 回退（2026-11-27）

**已回退并固定 Microsandbox 0.7.15，暂缓 0.8.3。** 2026-11-27 用户确认：Linux 不可用则先用旧版，待修复后再升级。依赖、锁文件和执行器一起回退到已验证的 0.7.15，移除 0.8.3 专用 `microsandbox-core`，保留挂载工作区 ELF 的回归测试。此前 0.8.3 在 Linux/WSL2 KVM 中执行绑定工作区的 ELF 返回 `126 / Permission denied`，同机 0.7.15 成功；对应上游 [#2121](https://github.com/superradcompany/microsandbox/issues/2121)。后续升级须先验证修复版在 Linux 与 Windows 均通过，再更新 SDK、适配器和锁文件。

## 实现与运行

- `sandbox` 现在只创建 microsandbox microVM，运行一个长期 Python interpreter；旧的 host fork/Pipe 执行器不再启动，也没有回退路径。
- `inprocess` 原生支持 Windows，无需 WSL、WHP 或平台跳过环境变量。Windows shell 使用 PowerShell，Linux/macOS 继续使用 bash。
- 框架导入和 CLI 启动的 Windows 拦截已移除；SQLite/模型密钥文件锁和 `monitor()` 的 Windows 进程清理已适配。
- 沙箱依赖固定为 `microsandbox==0.7.15` 与 cloudpickle；使用含配套 runtime 与 firmware 的完整发行包，不安装 0.8 的独立 core。`uv sync --extra sandbox` 安装已固定的版本；关闭沙箱时不初始化 SDK。
- ACP 支持 `--sandbox` / `--no-sandbox` 和 `ASTER_SANDBOX`；每个 ACP session 使用独立策略，其沙箱 workspace 设置为该 session 的仓库根目录。显式 `--no-sandbox` 覆盖环境设置，默认使用原生执行。

在仓库根目录启用 ACP 沙箱：

```powershell
uv run --project . --extra acp --extra sandbox aster-acp --model my-alias --sandbox
```

ACP 的 stdio 通信、模型请求、workspace skill 导入与 `self.*` 工具仍在宿主执行；生成的 Python 直接操作进入 microVM，运行中取消和关闭负责回收 VM。

默认 guest image 使用宿主的精确 Python 版本。首次启用会在不运行用户代码的准备 VM 中用 uv 安装匹配的依赖，缓存磁盘快照；执行 VM 再以配置的网络权限启动。已预装依赖的镜像可以设置 `SandboxConfig(image=..., prepare_environment=False)`。

microsandbox 的 guest kernel 未提供 Landlock，因此文件白名单由 guest 的私有 mount namespace、只读 bind mounts、chroot 和权限降级实现。网络由 VM 策略及 guest 的 socket filter 约束。CPU/内存由不可提高的 guest rlimits 和资源观察约束，超时或异常清理会销毁整个 VM。

Windows 授权 workspace 在 guest 中使用 `/workspace`，额外 allow 路径使用 `/allowed/N`；参数、结果和工具调用中的授权路径在宿主与 guest 间转换。Python 状态、函数、`self.*` 同步/异步代理、结构化结果、异常、输出/媒体限额、恢复与清理均由新适配层承担。

现有 `self.*` 工具仍按框架语义在宿主执行；这些工具动作的授权由工具接口负责。microVM 限制约束 guest Python 的直接操作。

## 0.7.15 回退验证（2026-11-27）

依赖、锁文件、旧版适配器和发行约束一起回退后，本轮验证结果如下：

| 环境与范围 | 结果 |
|---|---|
| Windows：宿主沙箱回归与发行安装链路 | 325 passed，134 deselected |
| Windows x64/WHP：真实 VM、挂载 ELF 和 ACP stdio/取消/会话复用 | 16 passed，376.74 秒 |
| Linux/WSL2 KVM x86_64：当前 Aster 适配器的真实 VM 回归 | 3 passed，297.76 秒 |
| Linux/WSL2 KVM x86_64：独立 SDK 同字节 ELF 挂载执行 | 退出码 0 |
| 执行器 Pyright | 0 errors |

已离线重建并安装本机 Aster `0.0.13.dev48`，实际安装的 Microsandbox 为 `0.7.15`，`microsandbox-core` 已移除；468 个安装文件与新构建包匹配。安装后验证了会话恢复不重新执行旧操作、继续对话和原始输入字节保留。这是同一 `dev48` 的重装，不作为跨版本升级验证。实际安装的 Python 3.13 环境也完成真实 VM 探针，验证持久变量、宿主工具返回 `18`、Linux guest 执行和 VM 正常关闭。

回退验证使用独立 `MSB_HOME`。确认没有活动 VM 后，已将默认 0.8 缓存目录在同卷完整改名备份，并建立空的默认 home，保留旧存储供后续恢复。本轮未覆盖 macOS、ARM64 或真实模型调用；Linux 结论限定于上述 WSL2/KVM x86_64 环境。详细日志与安装证据保存在仓库同级的 `evidence/microsandbox-rollback-20261127/`。

## 0.8.3 历史评估（已暂缓）

以下是回退前候选版本的验证记录，不是当前 0.7.15 实现。降级不能只替换 Python 接口，必须同时使用 0.7.15 配套 runtime。0.8.3 的 catalog、settings 与快照可能不被旧工具接受；保留新版存储，回退验证使用独立 `MSB_HOME`，不自动转换或删除用户缓存。

单个磁盘快照使用 `Checkpoint`，通过 `LocalContext.checkpoints` 访问；`Snapshot` 现在表示历史组，`vm.name` 是同步字符串。准备 VM、缓存查询/发布和执行 VM 的创建/恢复共享一个 `LocalContext`。创建上下文时固定本次启动的绝对 `MSB_HOME`，文件锁使用同一路径，避免等待期间环境变量变化导致查询与锁错位。

0.8 的历史组绑定源 VM；不能再把多个准备 VM 的快照写进同一个 `aster-runtime` 组，也不能向旧版未绑定的组追加。新缓存采用 `aster-prepare-<uuid>` 组，成员名仍保存环境键；删除缓存后重建会使用新组。旧 `aster-runtime` 组和旧 `aster-prepare-*` 组保留读取兼容。

最终验证：Python 3.12 的沙箱普通回归与安装链路 326 项通过；Python 3.13 普通沙箱回归 283 项通过。Windows x64/WHP 的后端、挂载 ELF 和 ACP stdio/取消/会话复用 16 项通过，另有 Python 3.13 真 VM 1 项通过。执行器 Pyright、相关 Python 文件 Ruff/格式/SPDX、两份锁文件检查通过。

两个 0.7.15 磁盘快照复制到全新存储后，在 0.8.3 中成功恢复并读写，Aster 实际缓存查询命中旧组；不同环境与同键重建也成功发布到独立历史组。复制未沿用旧数据库、运行目录或硬链接，原存储文件状态与小元数据哈希未变。旧 RAW 层没有记录完整性摘要，SDK `verify()` 返回不完整覆盖，不能把恢复成功视作全部磁盘字节完整性认证。

本次 Linux/KVM 的 0.7.15 / 0.8.3 对照使用各自官方完整 SDK 和配套 firmware，证明发行包整体升级回归，未单独隔离 runtime 与 firmware 的因果。Windows x64/WHP 已验证挂载 ELF 可以执行，不能据此解除 Linux 发布阻断。尚未验证 ARM64、macOS、旧 CPU 或 TLS 存储回滚；不新增平台支持承诺。

管理员策略或自定义 `paths.snapshots` 可覆盖 SDK 的实际存储位置，Python SDK 未公开最终解析路径；本次不新增内部配置解析，也不承诺这类共享目录配置的跨进程锁语义。标准 `MSB_HOME` 布局是本次验证范围。

## 历史验证（0.7.15 及此前）

- 官方 Microsandbox 0.7.15 升级：335 项原生与模拟后端回归通过；主环境及沙箱入口环境各完成一次真实 ACP stdio 验证，在 Windows 用户目录中进入 Linux guest、输出 `42`、正常退出且没有新增 VM 残留。两套环境的 SDK、运行时和 firmware 均通过官方发行文件校验。
- 原生 Windows：23 项导入、CLI、inprocess、shell/原始 stdin、SQLite 和配置测试通过；默认环境的 `windows_smoke.py` 通过。
- 真实 WHP microVM：状态、CodeAct、异步延迟调用、路径、精确文件授权、网络、输出截断、超时/恢复/关闭、CPU/内存测试已通过；原有六项 CodeAct sandbox 端到端测试通过。
- Linux 回归：72 项 shell/存储/进程测试和 260 项 CodeAct 测试通过。
- ACP：94 项普通回归测试通过，3 项既有 xfail；另有 2 项真实 stdio + WHP microVM 测试通过，覆盖 Linux guest 内执行 Python、运行中取消和 session 关闭。模型响应使用 FakeLLM；测试后 `msb ls` 确认无残留沙箱。
- 新核心模块的类型检查及 Ruff 检查已通过。
- 本机未实际运行 macOS；macOS 保留原 host 路径，并通过同一 microsandbox adapter 使用 Linux guest。

## 环境缓存与启动诊断

环境快照按基础镜像、固定 uv 版本和依赖版本列表生成缓存键，不包含工作区路径，因此相同环境可由多个工作区共享。0.7.15 使用 `Snapshot.open("aster-runtime:aster-runtime-<hash>")` 查找固定组，再查找 `aster-prepare-*` 组中同名、同镜像的成员，通过 `item.open()` 重新读取候选，以处理查询后删除的竞态。新建快照写入 `aster-runtime` 组。

在 `MSB_HOME`（默认 `~/.microsandbox`）中按环境键加文件锁，覆盖查找、依赖安装和快照发布全过程，避免标准存储布局下不同进程同时创建同一环境。等待锁会让出事件循环，取消或退出会释放锁。只把 SDK 的 `FileNotFoundError` 视作缓存未命中，其余权限和损坏错误正常上报；每次查询当前存储，避免返回已经删除或来自其他存储目录的旧缓存对象。组内选择器会校验成员文件；SDK 后续底层再次读取文件时仍可能把某些 I/O 错误归为不存在，本适配不扩大异常吞并范围。

ACP 可通过 `ASTER_STARTUP_TIMING=1` 在 stderr 记录导入、配置及会话准备各阶段的墙钟和 CPU 耗时，不记录模型配置或请求内容。自动探测默认本地 tracing viewer 的超时缩短为 0.1 秒；显式配置端点保留原有默认值，`OTLP_PROBE_TIMEOUT` 仍可覆盖。新的进程不等于开机冷启动，首次启动性能还需区分操作系统和安全软件的缓存影响。

## 补审修复

本轮修复此前提交中确认的八项问题，并为实际触发路径补充回归测试：

- Windows 用户脚本放入独立的持久 PowerShell runspace，防止 `$inputFile`、`$control` 等同名变量改变清理和通信；每条命令单独创建执行对象。原生 stderr 交给 `Out-Default` 输出，保留命令的真实退出码及后续语句执行，避免 Windows PowerShell 把普通诊断输出当作终止错误。
- CodeActV2 的 `python_cell_state()` 在 guest 中重建，仅传输入名称，不再序列化捕获宿主 `CurrentCall` 和 asyncio task 的闭包。
- bootstrap 按值携带本地 helper 模块及其本地依赖链，并在启动解释器时设置 guest 工作目录。
- 文件隔离先建立目录结构和遍历权限，再挂载授权路径，避免对已经挂载的 workspace 祖先目录执行 `chmod`。
- 路径转换保留嵌套 NamedTuple 的类型和字段访问。
- VM 销毁失败时保留句柄以便重试；取消等待关闭的调用不会丢失仍在运行的清理任务。
- 沙箱测试使用映射后的路径和 guest 当前目录，兼容 Windows 与 POSIX；不可见文件允许返回 `FileNotFoundError`，同时验证内容未泄露。
- Windows 搜索锚点按 PowerShell 规则引用参数，支持带单引号的文件名及后续替换。

扩展验证还发现 CPU 硬限额终止 worker 与宿主轮询之间存在竞态：限额已执行，但 SDK 的 `-1` 退出码不足以还原原因。guest 启动器先用 `waitid(WNOWAIT)` 保留退出进程，读取与内核限额同源的 `CPUCLOCK_PROF` 用量，再通过 `wait4` 回收并取得终止信号。`wait4` 的 CPU 统计口径不同，实际超限退出时可能略低于限额，不能用于严格的限额归因。guest 在 ready 消息中回传实际安装的 `RLIMIT_CPU` 绝对阈值，宿主收到 ready 时即保存，避免用稍后采样的 CPU 基线重新推算限额，以及 ready 与退出消息同批到达时的调度竞态；原有限额保持不变。回归用例将轮询间隔设为 60 秒且禁用 cell 墙钟超时，直接验证内核限额这条路径。

CPU 用量达到实际限额且收到 `SIGKILL` 或 `SIGXCPU` 时按预算耗尽分类，该分类确认资源状态，但无法区分内核限额终止与同一时刻发生的外部终止。

提交前复查的本地验证结果：

| 环境与范围 | 结果 |
|---|---|
| Windows / Python 3.13.12：原生 shell、环境缓存、wire、清理、viewer 探测及 ACP | 202 passed，3 项既有 xfail |
| WSL Linux / Python 3.12.3：环境缓存、wire、清理、tracing、shell 及 ACP | 520 passed，3 项既有 xfail |
| Windows WHP：bootstrap、真实 VM、CodeAct、文件/网络/资源限额、数据边界及 ACP stdio/取消 | 25 passed（其中 4 项为不启动 VM 的 bootstrap 检查） |
| Linux root：真实 mount namespace / chroot 中的嵌套授权权限回归 | 1 passed |
| 启用启动计时后的 ACP 子进程协议 | 2 passed |

Ruff lint、format、SPDX 和 `git diff --check` 通过。Windows 安装包 smoke 检查同时覆盖原生 stderr 与退出码回归。远端 CI 状态以对应提交的 Actions 记录为准；macOS 的验证边界仍如下。

## macOS CI 与实际 VM 验证

当前正式支持范围为 Linux 和原生 Windows，macOS 暂不支持。保留现有兼容代码，并在每次 CI 运行中使用 `macos-15` 的 Apple Silicon 运行机，分别验证 Python 3.12 和 3.13 的原生 CodeAct、shell、存储与 ACP。普通 push、pull request 和手动运行均执行这两组检查，无需额外开关。

[GitHub 托管 macOS 运行机不支持嵌套虚拟化](https://docs.github.com/en/actions/reference/runners/github-hosted-runners)。初次实测中 SDK 安装和 doctor 检查通过，但创建 VM 失败于 `VmSetup(VmCreate)`，尚未进入 Aster guest。真实 VM 和 ACP 沙箱验证保留为手动 `workflow_dispatch` 的 `macos_sandbox` 选项，要求仓库已有能创建 VM 的 `[self-hosted, macOS, ARM64]` 运行机；没有运行机时保持未验证状态。

下面保留迁移验收要求和初始源码依据。

## 已明确的目标

- **完整替换 Aster 内置沙箱。** 启用 sandbox 后，由 Microsandbox 承担隔离和执行，新适配层承接原沙箱的全部框架职责。旧 `SandboxedExecutor`、fork/Pipe 和 guards 隔离路径不再执行，也不能作为失败回退。
- **关闭沙箱也正式支持原生 Windows。** 删除框架导入和 CLI 启动时拒绝 Windows 的平台检查，取消对 `ASTER_SKIP_PLATFORM_CHECK` 的依赖；`inprocess` 不依赖 WSL、WHP 或 Microsandbox 初始化。操作系统识别用于选择匹配平台的实现。
- Microsandbox 的 Linux、macOS、Windows SDK/runtime 作为现成依赖直接使用；本次不改造其跨平台实现。把整套 Aster 外包进 VM，或只隔离 shell 命令，都不满足上述完整替换目标。

当前 Aster 默认 `inprocess`，可选 `sandbox`；CodeAct 硬编码创建旧执行器，再由 actor 分派 `run_cell()`。[N1][N5] 此开关、生命周期与分派需要进入新后端，同时保留框架的 cell 语义。

## 新后端必须承接的职责

| 原沙箱职责 | 迁移要求 |
|---|---|
| 每 session 的持久 REPL、模块/参数初始化、async cell、显式和末尾表达式返回。[N2][N3][N7] | 在 guest 中运行长期 Python worker，初始化不能再依赖宿主 fork 继承 live Agent、CurrentCall 和闭包。 |
| `self` 同步/异步工具、属性读写、nested proxy、模块可变状态的只读语义。[N4][N8] | 保留 Agent 接口与状态语义，以明确协议提供对象描述、数据传输和受限 broker。 |
| `return_result` 控制信号、结构化结果/异常、stdout/stderr、诊断截断与媒体。[N4][N7][N9] | 完整还原 `ExecutionResult`；guest 上行数据仍须安全解码，不能让宿主直接 unpickle 不可信内容。 |
| cell 硬超时、broker 独立超时、CPU/内存限制、取消。[N2][N10] | broker 等待不能消耗 cell deadline；内存 headroom 和 CPU-seconds 不能简单换成 VM 总内存或 vCPU 数，配置须有准确映射。 |
| workspace、额外 allow/read-only 授权、system paths、network 开关。[N3] | 使用 runtime 的挂载、网络和资源接口；明确宿主/guest 路径及编码，不能照搬 Linux 宿主路径或静默扩大权限。 |
| 崩溃/超限硬终止、`restart_empty`/`disabled`、非阻塞清理。[N2][N10] | 恢复清空 namespace 或禁用会话的行为必须保留，清理不得阻塞宿主事件循环或遗漏进程。 |
| 配置合并、能力失败、真实约束 context block、验证/middleware/hooks/tracing。[N3][N5][N8] | 旧配置的保留、改义或移除需明确；runtime 无法启动或兑现限制时报告错误，禁止回到旧沙箱或自动改为 inprocess。 |

Microsandbox `exec()` 每次启动新的 guest 执行进程；反复 `exec("python", ["-c", code])` **不保留 Python 变量**。[M4] 现成 `exec_stream()`、可写 stdin 和输出事件可承载 Aster 的长期 worker 协议；这属于 Aster 后端适配，不是 Microsandbox 的跨平台改造。[M5]

现有 `self.*` broker 在宿主执行工具。[N4] 新后端必须明确这些动作的权限边界：让 guest 请求宿主任意执行 shell 或读写文件，会绕过 VM 的相应约束。需要隔离的动作应在 guest 执行，宿主 broker 只提供明确授权的能力。[M6]

## 原生 Windows 不启用沙箱的独立验收

当前 Aster 和 CLI 都有 Windows 拒绝策略；shell、SQLite 会话锁和 `monitor()` 还依赖 POSIX。[W1–W4] 既有 Windows smoke 设置 override，只能证明部分核心代码可运行，不能证明完整原生支持。[W5] 下列范围必须独立验收：

- **导入与 CLI：** 移除主动拒绝 Windows 的启动检查；不设置 override 正常 import、运行 CLI、模型配置和 Predict；关闭 sandbox 时不加载或启动 Microsandbox，也不要求 WHP。
- **inprocess CodeAct：** 多 cell 持久状态、工具调用、结构化返回、异常和取消在原生 Windows 正常工作。
- **shell：** 可用的本机 shell、进程启动、控制 pipe/句柄、stdout/stderr/退出状态、取消及整棵子进程树清理；不能继续依赖 `/bin/bash`、`pass_fds`、`killpg`。[W2]
- **存储与 monitor：** 文件型 SQLite 锁的竞争、释放、重开和删除；`monitor()` 输出与取消清理；不能只验内存 SQLite。[W3][W4]
- **路径与测试：** Windows 路径、空格/Unicode、编码和句柄资源；将拒绝策略/override smoke 改为原生 Windows 正向测试，并保持 Linux/macOS 回归覆盖。[W5]

启用 sandbox 的三端 runtime 集成验证与上述 Windows inprocess 验证是两个独立验收组。任何一组未通过，均不能报告完整替换和完整 Windows 支持已完成。

## 实现接口核对

以下为初始迁移时 Python 0.7.13 SDK 的可调用接口核对，核对时未运行 VM。新后端可通过 guest 持久 Python worker 复用 `cell_core` 和 `wire.Codec`，重建 `self`/框架能力的 broker；不调用旧 fork worker 或 `install_guards()`。

| 工作 | 可用接口 |
|---|---|
| 创建和挂载 | `await Sandbox.create(name, image=..., memory=512, cpus=1, volumes={"/workspace": Volume.bind(host_absolute_path, readonly=False)}, network=Network.none())`；memory 单位为 MiB，挂载字典的 key 属于 guest。[I1] |
| 文件和启动脚本 | `await sandbox.fs.mkdir(guest_dir)`、`fs.write(guest_file, bytes)`、`fs.copy_from_host(host_file, guest_file)`；目录用 `Patch.copy_dir()` 或只读 bind。`Patch.file()`/`Patch.text()` 可在 create 时通过 `patches=` 写入 rootfs。[I2] |
| 长期进程和下行 | `handle = await sandbox.exec_stream("python", ["-u", worker_path], stdin=Stdin.pipe(), tty=False, timeout=None)`；`sink = handle.take_stdin()` 只能获取一次，随后 `await sink.write(bytes)`/`close()`。[I3] |
| 上行和终止 | `await handle.recv()` 或 `async for event in handle`；检查 `event.event_type`、`data`、`code`、`pid`。`await handle.signal(guest_linux_signal_number)`/`kill()` 与接收独立；不能并发 `recv()` 和 `wait()`/`collect()` 消费同一流。[I3] |
| 进程资源 | `rlimits=[Rlimit.cpu(seconds), Rlimit.as_(soft=absolute_bytes, hard=absolute_bytes)]`，必须传 SDK `Rlimit` 实例；限制在 guest exec 前应用。[I4] |

通信必须有长度边界和独立接收泵，Exec stdout chunk 不等于消息。可信宿主到 guest 可以用 cloudpickle；guest 到宿主只用受限 msgpack/`Codec`，包括结果中的嵌套载荷。启动最早可复制 stdout fd 留给协议，再把普通 stdout fd 重定向到 stderr，避免 `os.write(1)` 和导入输出污染协议；stderr 也须限制累计大小。

bootstrap 只传经过可见性筛选的 namespace 数据、类型和能力描述；不要直接序列化整个 Agent、CurrentCall 或捕获客户端/锁的闭包。`self`、`return_result`、`_call`、`show` 等能力须在 guest 重建。cloudpickle 默认对可导入模块按引用保存；动态定义须明确按值传输或部署模块，并保持两端 Python 精确版本、cloudpickle 和数据类型依赖一致。不能静默丢弃无法迁移的 namespace 值。初始审计版本的 Aster 未声明 cloudpickle 依赖；仅复制源码或 rootfs patch 不会安装 Aster 的依赖，Windows `.pyd`/宿主 venv 也不能直接充当 Linux guest 依赖。[I5][I8]

`Rlimit.cpu()` 是长期进程的累计 CPU 时间，SDK `Rlimit.as_()` 是绝对地址空间字节数。要保留原来的“初始化后 VmSize + headroom”，可先让可信 bootstrap 报告 guest PID/VmSize，再通过 runtime exec 的 guest helper 使用 `resource.prlimit()` 设置该进程的最终限制后才接收 cell；不能把 VM memory 指标当作 worker VmSize。受限制的 worker 应使用非 root guest user，避免生成代码提高硬限制；root 仅做可信准备。`RESTRICTED` 本身只移除 mount-admin 能力，不等于移除所有资源管理权限。[N10][I4][I6]

runtime 的进程组 kill 不等于保证回收主动创建独立会话的所有进程；硬失败/会话关闭要终止并销毁对应 VM。SDK context manager 的退出会尝试 kill/remove，但会忽略清理错误，可靠 `aclose()` 需要显式确认和记录清理结果。[I3][I7]

## 源码依据

- [N1] [strategy_config.py](../src/aster/config/strategy_config.py)，L109–117：执行后端和默认值。
- [N2] [executor.py](../src/aster/runtime/sandbox/executor.py)，L3–9、L74–84、L253–354：持久 worker、能力要求、结果和 deadline。
- [N3] [config.py](../src/aster/runtime/sandbox/config.py)，L36–123、L225–266；[executor.py](../src/aster/runtime/sandbox/executor.py)，L172–187：配置、路径和 fork 初始化。
- [N4] [worker.py](../src/aster/runtime/sandbox/worker.py)，L52–127、L179–336、L357、L431；[executor.py](../src/aster/runtime/sandbox/executor.py)，L441；[wire.py](../src/aster/runtime/sandbox/wire.py)，L3–11：代理、namespace 和安全上行协议。
- [N5] [actor.py](../src/aster/runtime/actor.py)，L1630–1645；[codeact.py](../src/aster/strategies/codeact.py)，L839–868、L939–940：分派、hooks 和生命周期。
- [N7] [cell_core.py](../src/aster/runtime/sandbox/cell_core.py)，L3–9、L75–120、L135–152：cell 和返回语义。
- [N8] [readonly.py](../src/aster/runtime/sandbox/readonly.py)，L3–16、L159；[context_block.py](../src/aster/runtime/sandbox/context_block.py)，L15：只读模块状态和约束说明。
- [N9] [serialization.py](../src/aster/runtime/sandbox/serialization.py)，L99–179、L313：结果/异常/信号 DTO。
- [N10] [executor.py](../src/aster/runtime/sandbox/executor.py)，L217–246、L348–398；[guards.py](../src/aster/runtime/sandbox/guards.py)，L207–229：非阻塞终止、broker deadline 和资源语义。
- [W1] [_platform_policy.py 基线快照](https://github.com/NVIDIA-NeMo/labs-OO-Agents/blob/fe7a849e791019c2db8b5b69683eea78f0c85f68/src/nooa/_platform_policy.py#L57)；[_platform.py](../src/aster/_platform.py)，L3–14；[CLI __init__.py](../packages/aster-cli/src/aster_cli/__init__.py)，L80–99、L128：迁移前拒绝策略。
- [W2] [_bash_session.py](../src/aster/tools/_bash_session.py)，L224–244、L799–817、L863–867：POSIX shell、控制 pipe、进程组。
- [W3] [sqlite.py](../src/aster/storage/sqlite.py)，L672–727：文件型会话锁。
- [W4] [producers.py](../src/aster/runtime/producers.py)，L74–117：monitor 子进程与清理。
- [W5] [test_windows_platform.py](../tests/test_windows_platform.py)，L33–48；[windows_smoke.py](../scripts/windows_smoke.py)，L5、L23；[ci.yml](../.github/workflows/ci.yml)，L244–258：当前拒绝测试和 override smoke。
- [M1] [Cargo.toml](../../microsandbox/Cargo.toml)，L55：初始核对版本。
- [M4] [execution.mdx](../../microsandbox/docs/sdk/python/execution.mdx)，L45；[agent.rs](../../microsandbox/crates/agentd/lib/agent.rs)，L2897；[session.rs](../../microsandbox/crates/agentd/lib/session.rs)，L1268、L1402：exec 进程模型。
- [M5] [execution.mdx](../../microsandbox/docs/sdk/python/execution.mdx)，L151–182；[_microsandbox.pyi](../../microsandbox/sdk/python/microsandbox/_microsandbox.pyi)，L675–690：长期 worker 所需 I/O。
- [M6] [filesystem.mdx](../../microsandbox/docs/security/filesystem.mdx)，L7–16、L40–44；[isolation.mdx](../../microsandbox/docs/security/isolation.mdx)，L44–54：VM 文件权限和宿主控制通道。
- [I1] [_microsandbox.pyi](../../microsandbox/sdk/python/microsandbox/_microsandbox.pyi)，L174–211、L856–871；[types.py](../../microsandbox/sdk/python/microsandbox/types.py)，L1882–1893：创建、bind 和网络工厂。
- [I2] [fs.rs](../../microsandbox/sdk/python/src/fs.rs)，L84–97、L207–222；[types.py](../../microsandbox/sdk/python/microsandbox/types.py)，L1088–1150：文件 bytes、单文件复制和 patches。
- [I3] [exec.rs](../../microsandbox/sdk/python/src/exec.rs)，L130–180、L221–237；[session.rs](../../microsandbox/crates/agentd/lib/session.rs)，L977–989：stdin、事件消费锁、独立 control 和 guest 进程组信号。
- [I4] [types.py](../../microsandbox/sdk/python/microsandbox/types.py)，L565–582；[sandbox.rs](../../microsandbox/sdk/python/src/sandbox.rs)，L2179–2190；[session.rs](../../microsandbox/crates/agentd/lib/session.rs)，L1290–1317：CPU/AS 资源工厂、精确类型检查与 exec 前限制。
- [I5] [pyproject.toml](../pyproject.toml)，L14–53；[__init__.py](../src/aster/__init__.py)，L30–44：Python/依赖要求和导入链。
- [I6] [isolation.mdx](../../microsandbox/docs/security/isolation.mdx)，L61–64；[session.rs](../../microsandbox/crates/agentd/lib/session.rs)，L1495–1545：guest 默认身份与 restricted capabilities。
- [I7] [sandbox.rs](../../microsandbox/sdk/python/src/sandbox.rs)，L1488–1508：context manager 的退出和清理错误处理。
- [I8] [cloudpickle 官方 README](https://github.com/cloudpipe/cloudpickle/blob/master/README.md)：可信来源、Python 精确版本、按值/按引用和 import 依赖限制。
