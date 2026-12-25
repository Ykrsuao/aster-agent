# 双上游更新评估（2026-11-27）

评估对象：Aster `c216bd510cfea2096faa708a8f49f9a2f7e3b1a8`。日期采用北京时间。此次只评估并保存报告，没有升级依赖、合并上游或修改生产代码。

## 建议顺序

1. **先单独升级 Pydantic 安全修复。** 当前锁定版本处于官方公告的受影响范围；需要同时处理依赖最低版本、发布时间限制和锁文件。
2. **再吸收三个已在 Aster 离线复现的小修复：SQLite 摘要顺序、父任务取消传播、默认 prompt cache key 长度。** SQLite 项仍是上游开放 PR，须作为独立修复审查，其余两项已合入上游主线。
3. **Microsandbox 0.8.3 单独做兼容迁移。** 当前 Aster 的快照 API 调用存在明确不兼容，不能只修改依赖版本。迁移验收前继续使用当前 0.7.15；0.7.16 也不能视作已经验证的过渡版本。
4. **Atom、统一 runtime、live context 新默认值暂不整体导入。** Aster 已有独立的 Windows、microVM、TUI、恢复、预算和记忆实现，按具体收益拆分评估。

## 基线与最新状态

| 对象 | Aster 当前基线 | 本次确认的上游状态 | 含义 |
| --- | --- | --- | --- |
| NVIDIA OO Agents | 上次主线评估至 `707e1ce31f1a6a28f848aab7902ab0e8fb1a0628`；另已吸收 #563、#560 的特定补丁 | `main` 为 `d4daffba3d5d97419c02bea33d1a7a47b21edf8a`，提交时间 2026-11-27 04:54:50 +08:00 | 上游两快照之间有 302 个可达新增提交、29 个 first-parent 提交，净变化 584 文件、118,310 行新增、4,633 行删除；Atom 是主要增量。统计描述上游演进规模，实际吸收范围须逐项判断。[N1] [N2] |
| NOOA Release | Aster 已有晚于旧发布版的主线改造 | 最新 GitHub Release 仍是北京时间 2026-11-07 04:15:24（UTC 11 月 6 日）的 `v0.0.12` | 主线更新与正式发布进度不同；不能以“升级到最新 Release”代替此次补丁筛选。[N3] |
| Microsandbox | `uv.lock` 为 0.7.15；声明 `>=0.7.15,<0.8` | PyPI 与 GitHub 最新稳定版均为 **0.8.3**；GitHub 发布时间 2026-11-26 15:45:42 +08:00，tag commit `0dad6d434ea94fbf74c9f02a88cd9ff12f8420ff` | 已跨越本地允许的版本范围，且有 API 变化。[M1] [M2] |
| Microsandbox 主线 | 未接入 | `ab152d65e1c2f1f12897b9664a9d3f137ca30d96` | 相对 0.8.3 仅多锁文件更新，本次未发现能解决下述迁移问题的新 Python runtime 修复。[M3] |

本地基线依据：[上次上游吸收记录](upstream-assessment-2026-11-10.md)、[沙箱迁移记录](microsandbox-assessment.md)、[pyproject.toml](../pyproject.toml) 第 80、96、161 行及 [uv.lock](../uv.lock) 第 1609、2200、2215 行。旧文档中的“开放 PR”“待实施”是当时状态，本文使用本次核对结果。

## 第一批：安全依赖与三个局部修复

### Pydantic 安全升级

上游 [#648][N4] 已于 2026-11-26 合并，最低版本提高到 `>=2.14.2`，其锁文件采用 Pydantic 2.14.3 / pydantic-core 2.50.4。本地仍锁定 **2.14.1 / 2.50.1**，根项目与 memory 包的声明均为 `pydantic>=2.14`。

官方 [GHSA-3r8g-cqwr-jr29][P1] 将 `>=2.0,<2.14.2` 列为受影响范围，涉及允许 extra data 的 TypedDict/dataclass 中带别名字段的校验绕过。另外两项 [GHSA-r49w-vh47-r4hf][P2]、[GHSA-jfv7-ghgv-gx4x][P3] 涉及 V1 / `pydantic.v1` 的特定路径。**本次确认的是锁定依赖处于受影响区间，没有证明这三个漏洞均能通过 Aster 当前使用路径触发。**

最小范围：根 `pyproject.toml`、`packages/aster-memory/pyproject.toml`、`uv.lock`；为 `pydantic` 和 `pydantic-core` 分别调整单包发布时间限制，保留其他包的截止策略。全局 `exclude-newer = "2026-10-21T00:00:00Z"` 会挡住后续修复版本，仅执行升级命令不足以完成更新。

验证重点：结构化返回值校验、模型 schema、序列化/快照和跨 microVM 数据传输，以及 memory 模型与存储回归。建议先对齐上游已采用的 2.14.3 / 2.50.4 作为候选，再以 Aster 测试决定采用；本文不宣称它们是 PyPI 全局最新版本。

### 三个已复现的问题

| 顺序 | 上游来源和状态 | Aster 上的证据 | 建议修复边界 |
| --- | --- | --- | --- |
| 1 | [#674][N5] SQLite collapse 顺序修复；**open，尚未合并**，固定头 `a8c9fc94a6e7ef49ecdfaaf968f348fecfb13a1b` | `src/aster/storage/sqlite.py:525` 将逻辑列表位置与有间隙的持久化 position 混用。20 条事件连续折叠 `3..6`、`12..15`、`17..18` 后，SQLite 将后两段摘要放到事件 7、8 后，而内存后端保持预期顺序。 | 在共享 SQLite 插入位置换算处修复；回归比较内存/SQLite 多次折叠、恢复后的相同顺序。观察到的是上下文排序错误，没有证据表明数据库文件损坏。 |
| 2 | [#291][N6] 父任务取消传播；**已合并**，`11dd2132e2fac2fdd4de8b0ea81a60831875b0c1` | `src/aster/runtime/channels.py:167,916` 的 `JobHandle.cancel()` / `race()` 在清理等待期间吞掉调用者取消。两个探针中 `caller.cancelled()` 均为 false；race 继续返回 winner，且未归还队列。 | 区分目标作业结束导致的取消与调用者本身的取消；连同第 1153 行 shutdown 的并发取消、未完成 handles 保留一起检查。增加清理等待时取消、winner 归还和 shutdown 中断的回归，再检查 TUI/ACP 取消传播。 |
| 3 | [#119][N7] 默认 prompt cache key 有界化；**已合并**，`8803d3b220631a9427f2fa7690f96e1e85191b42` | `src/aster/runtime/actor.py:1148,1239` 直接拼接 agent 标识和策略名。长模块名的 standalone 生成调用，经 FakeLLM 实际捕获到 **113 字符**的默认 key。 | 借鉴上游稳定摘要生成默认 key 的做法；保留用户显式 key，兼顾普通 agent 与 standalone 调用。验收长度有界、相同身份稳定、不同身份区分。未请求真实供应商，不把超长样本写成已经观察到线上拒绝。 |

以上探针使用 Aster 当前代码、临时数据和 FakeLLM，不连接真实模型，也不修改现有会话数据库。它们证明问题在指定场景可复现；未实施修复，因而没有“修复后通过”的结论。

## 第二批：Microsandbox 0.8.3 迁移

### 明确的兼容阻断

| 变化 | Aster 使用位置 | 迁移要求 |
| --- | --- | --- |
| 旧单件快照类型改为 `Checkpoint`；新 `Snapshot` 表示分组 | 当时 `src/aster/runtime/sandbox/microsandbox_executor.py:238,250,257,307` 的 `Snapshot.open/list`、恢复和快照创建 | 根据新版对象模型适配准备环境快照的创建、枚举、打开与恢复，不能只保持原 import 名称。[M4] |
| `name` 变为同步属性 | 同文件第 308 行仍 `await vm.name` | 迁移该调用，并检查 mock 是否仍模拟旧的异步属性。[M9] |
| 0.8.3 引入 configured contexts / retained metadata | 准备环境创建、缓存查找和恢复 | 将这些操作绑定到一致的本地存储上下文，使 SDK 的存储位置与 Aster 依照 `MSB_HOME` 获取的文件锁一致；验证旧缓存迁移或可控重建。[M1] [M10] |
| Python wheel 新增 `microsandbox-core==0.8.3` 依赖 | 根依赖声明、单包截止策略、锁文件及发行安装链路 | 同时处理 `<0.8`、`microsandbox` 的 11 月 13 日截止及 **新增 core 包**的放行。只放行 microsandbox 仍会被全局 10 月 21 日截止阻断。[M2] [M6] |

检查到 `exec_stream`、`Stdin.pipe()`、`take_stdin()`、输出事件、`Volume.bind()`、`destroy(force, timeout)` 的核心接口仍存在。这使迁移可以围绕快照和配置生命周期展开，但不等于运行行为已经兼容。

本地没有调用 0.8.1 变更的 `Snapshot.load` 或 0.8.3 移除的 backend-info getters，不为这些变化新增兼容封装。Aster 的准备环境缓存使用 `full=False`，应验证磁盘快照路径，不能把其他用户的全内存快照跨 CPU 问题直接当作该路径故障。[M5] [M10]

新版对 Aster 有价值的改进包括：共享 NTFS 驱动器上的私有 `MSB_HOME` 支持，批量取消/断连时的 agentd 队列清理，以及 Unix 进程归属检查和 Linux VM 子进程回收。私钥放到用户 profile 的能力带来存储与回滚边界变化；当前未启用的 TLS 功能不计入必得收益。固件也改善了文件时间戳粒度，但本次没有性能实测。[M11] [M12] [M13] [M14] [M15]

迁移收益应以真实 VM 的启动、恢复、取消与清理结果衡量。保留 Aster 已有的清理 ownership 和长期 Python worker 协议；不需要为升级增加 remote、resize 或 lean distribution 用户入口。

### 为什么不先盲升 0.7.16

0.7 系列最新版本是 2026-11-18 的 0.7.16，但官方 [#2121][M7] 仍报告从该版本出现的 Linux bind mount ELF 执行 `EACCES` 回归。0.8.3 的相关 [Unix xattr 处理][M8] 仍对隐藏的 `security.capability` 返回 `EACCES`。这构成需要验证的风险线索，**本次未在 Aster 真机复现该问题，也不把所有挂载执行都判为失败**。Aster 同时支持 Linux 和 Windows，过渡版本仍须覆盖实际挂载场景，特别是从 workspace 运行编译后的 ELF 程序。

### 最小迁移验收

- 在独立环境与独立 `MSB_HOME` 中验证，保留原来的用户运行环境和数据；覆盖冷启动、环境缓存命中，以及从 0.7.15 缓存迁移或重建的路径。
- Windows x64 WHP 与 Linux KVM 均跑真实 VM：长期 Python 状态、stdin/输出背压、路径与挂载、网络/文件权限、超时、取消、异常清理、进程退出后的 VM 残留。
- 回归 guest → host 方法调用、数据类型传输、admission/任务预算错误传播，以及真实 ACP stdio 的启动、取消与恢复。
- 更新旧 SDK doubles，使测试能发现 `Checkpoint` 和同步 `name` 的契约变化；当时测试入口包括[沙箱获取取消测试](https://github.com/Ykrsuao/aster-agent/blob/bf244dbeba3711968cc5b2d5ad9963d9063fec8f/tests/runtime/sandbox/test_sandbox_acquisition_cancellation.py)、[Microsandbox 后端测试](https://github.com/Ykrsuao/aster-agent/blob/d803234a12275016df27c458262c9418ca04057d/tests/runtime/sandbox/test_microsandbox_backend.py)和 `test_codeact_sandbox.py`。
- 保留[环境缓存测试](https://github.com/Ykrsuao/aster-agent/blob/7d0bd4a2342cc12609034de42e8ffee73a5ea1e3/tests/runtime/sandbox/test_environment_cache.py)中并发创建、删除、权限和损坏处理的语义；缓存 miss 仍只接受真正不存在的资源。
- 检查 Windows 发行包升级：`scripts/install_terminal.ps1:69` 会保留已安装的沙箱依赖并采用新 wheel 的支持范围。新版 SDK 的解析与安装也需要覆盖该路径。

当前 CI 的 Linux `sandbox` 作业运行真实 VM，而 Windows 常规 smoke/security 作业明确排除 sandbox。因此普通 Windows CI 通过不能替代这次 WHP 验收；对应定义见 `.github/workflows/ci.yml:124,435`。

## 大改动与已有能力

| 上游变化 | 本次建议 | 原因 |
| --- | --- | --- |
| [#356][N8] 输出截断后自动续写 | 局部修复之后单独评估 | 可能改善长输出，但须接入 Aster 的累计预算、输出契约和 ACP 流式事件；避免续写重复产生动作或绕过配额。 |
| [#660][N9] live context 默认每 5 turn append | 保留本地默认，另做语义和缓存评估 | Aster 的 `AGENTS.md:138` 明确 expression context 每次 LLM turn 重算。变更默认值会影响动态状态的时效性。 |
| [#671][N12] append 快照的 context budget 修复 | 与 live context 一并评估 | 该候选仍未合并，修正 append 快照绕过上下文预算的问题；不能仅迁入 #660 的默认行为。 |
| [#515][N13] 有界 snapshot/输出预览 | 有测量证据后再选取 | Aster 已有截断流和输出上限；上游涉及 53 文件的完整机制，不适合与局部正确性修复捆绑。 |
| [#583][N10] runtime 统一 | 独立架构评估 | 与 Aster 的 runtime、microVM 适配、取消、快照和预算交叉，不能用主机 fork 实现覆盖本地后端。 |
| [#558][N11] Atom 及其后续功能 | 按缺失能力选取 | Aster 已有会话树、恢复、持久验收、预算、项目记忆、MCP/skills 和 Rust TUI。整体导入的整合成本明显高于三个局部修复。 |
| #603 Summary 重折叠、#615 LiteLLM 更新 | 已有相关实现或较新依赖，不重复列为待补齐 | 本地 collapse 已有 Summary 原位更新分支，LiteLLM 已锁定 1.109.1；这不替代 SQLite 多次折叠排序修复。 |
| 旧 #242、#511、#563、#560 | 保留已吸收行为，后续仅评估新增差异 | 本地有 Bash/PowerShell 锁、connect 输出隔离、admission 异常终止和协议 v4 有界队列；新的开放分支状态不能否定已吸收的固定补丁。 |

需要保留的本地合同包括：PowerShell/Job Object 原生 Windows 支持；microVM 与宿主工具的边界；`/recovery` 的副作用核对；fork 不退款的任务预算；跨回合验收；记忆的显式开启和可关闭行为。项目记忆当前明确关闭原始事件自动保存与后台 reflection（`packages/aster-cli/src/aster_cli/coding/project_memory.py:238`），上游反思机制应另行评估。

本地状态参考：[成熟度报告文末实施记录](project-maturity-2026-11-21.md)、`src/aster/task_budget.py:77`、`src/aster/storage/sqlite.py:1232`、`packages/aster-acp/src/aster_acp/server.py:990`、`packages/aster-cli/src/aster_cli/coding/verification.py:83`。成熟度报告前半的历史缺口不能直接当作当前未实现功能。

## 证据范围与限制

核查使用官方 GitHub API、固定提交源码、官方发布记录、PyPI 元数据和实际 wheel METADATA；Context7 仅辅助定位官方 SDK 文档。NOOA 在仓库外独立检出比较；没有改动 Aster 的 Git remote、分支或锁文件。

执行了三个针对性离线探针；未运行全部 Aster 测试、真实供应商请求或新版 Microsandbox 真机测试。上游 584 文件的净变化用于定位范围，本次按相关性选择源码检查，不构成整个上游的全面代码审计。安全依赖的实际可利用性、迁移后的兼容性和性能收益仍需实施阶段验证。

本机探针脚本位于 `C:\Users\QinGu\AppData\Local\Temp\aster-nooa-assessment-20261127\probe.py`，同目录的 `probe-results.json` 保存结果。脚本隔离用户配置，SQLite 使用 `:memory:`；三个探针执行完成退出 0，JSON 中的 false 表示捕获到现状缺陷，不能解释为修复测试通过。复现命令：

```powershell
uv run --no-sync --offline python -X utf8 'C:\Users\QinGu\AppData\Local\Temp\aster-nooa-assessment-20261127\probe.py'
```

SQLite 探针的关键结果保留如下，便于临时目录清理后仍能理解发现：

```text
内存后端：1,2,3..6,7,8,9,10,11,12..15,16,17..18,19,20
SQLite：  1,2,3..6,7,12..15,8,17..18,9,10,11,16,19,20
```

Microsandbox 已发布的 Windows x64 0.8.3 wheel 经下载后只读取 ZIP/METADATA/AST，没有安装或执行；SHA256 为 `d8690dcc4476cd5a9ad86db38f43fe46e15c6327e5fb037ee30b23878961e264`，与 PyPI 元数据一致。专项原始笔记和下载材料位于 `C:\Users\QinGu\AppData\Local\Temp\aster-microsandbox-audit-20261127`。

## 一手来源

[N1]: https://github.com/NVIDIA-NeMo/labs-OO-Agents/commit/d4daffba3d5d97419c02bea33d1a7a47b21edf8a
[N2]: https://github.com/NVIDIA-NeMo/labs-OO-Agents/compare/707e1ce31f1a6a28f848aab7902ab0e8fb1a0628...d4daffba3d5d97419c02bea33d1a7a47b21edf8a
[N3]: https://github.com/NVIDIA-NeMo/labs-OO-Agents/releases/tag/v0.0.12
[N4]: https://github.com/NVIDIA-NeMo/labs-OO-Agents/commit/864a6c8021228da2a048ba6d95c37bcbed9a995e
[N5]: https://github.com/NVIDIA-NeMo/labs-OO-Agents/pull/674
[N6]: https://github.com/NVIDIA-NeMo/labs-OO-Agents/commit/11dd2132e2fac2fdd4de8b0ea81a60831875b0c1
[N7]: https://github.com/NVIDIA-NeMo/labs-OO-Agents/commit/8803d3b220631a9427f2fa7690f96e1e85191b42
[N8]: https://github.com/NVIDIA-NeMo/labs-OO-Agents/pull/356
[N9]: https://github.com/NVIDIA-NeMo/labs-OO-Agents/pull/660
[N10]: https://github.com/NVIDIA-NeMo/labs-OO-Agents/pull/583
[N11]: https://github.com/NVIDIA-NeMo/labs-OO-Agents/pull/558
[N12]: https://github.com/NVIDIA-NeMo/labs-OO-Agents/commit/b2a8d2bac3ec7a22564fbe15c7f115c7bc4cdb49
[N13]: https://github.com/NVIDIA-NeMo/labs-OO-Agents/commit/af61c13c67fab3e500877c24f128c37d594838f1
[P1]: https://github.com/pydantic/pydantic/security/advisories/GHSA-3r8g-cqwr-jr29
[P2]: https://github.com/pydantic/pydantic/security/advisories/GHSA-r49w-vh47-r4hf
[P3]: https://github.com/pydantic/pydantic/security/advisories/GHSA-jfv7-ghgv-gx4x
[M1]: https://github.com/superradcompany/microsandbox/releases/tag/v0.8.3
[M2]: https://pypi.org/pypi/microsandbox/0.8.3/json
[M3]: https://github.com/superradcompany/microsandbox/compare/0dad6d434ea94fbf74c9f02a88cd9ff12f8420ff...ab152d65e1c2f1f12897b9664a9d3f137ca30d96
[M4]: https://github.com/superradcompany/microsandbox/blob/0dad6d434ea94fbf74c9f02a88cd9ff12f8420ff/sdk/python/microsandbox/__init__.py
[M5]: https://github.com/superradcompany/microsandbox/releases/tag/v0.8.1
[M6]: https://pypi.org/pypi/microsandbox-core/0.8.3/json
[M7]: https://github.com/superradcompany/microsandbox/issues/2121
[M8]: https://github.com/superradcompany/microsandbox/blob/0dad6d434ea94fbf74c9f02a88cd9ff12f8420ff/crates/filesystem/lib/backends/passthroughfs/unix/xattr_ops.rs#L105
[M9]: https://github.com/superradcompany/microsandbox/blob/0dad6d434ea94fbf74c9f02a88cd9ff12f8420ff/sdk/python/microsandbox/_microsandbox.pyi#L414
[M10]: https://github.com/superradcompany/microsandbox/blob/0dad6d434ea94fbf74c9f02a88cd9ff12f8420ff/docs/migrations/v0.8.mdx
[M11]: https://github.com/superradcompany/microsandbox/commit/1d705cba528927164ff787e7db247a00724dfc29
[M12]: https://github.com/superradcompany/microsandbox/commit/1102191f53385012da0d35995915df5306e85588
[M13]: https://github.com/superradcompany/microsandbox/commit/fd8c0e68bf357a9cc3fbe2c981fbed71b57390f7
[M14]: https://github.com/superradcompany/microsandbox/commit/abff71505fc46416b3d704ee2787f8e55ae66efa
[M15]: https://github.com/superradcompany/microsandbox/commit/1036199453b592d0cb002a99b35d00ff825ba08c
