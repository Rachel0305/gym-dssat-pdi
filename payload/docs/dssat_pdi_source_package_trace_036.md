# 036 `dssat-pdi` 源码包与构建来源追踪

## 结论与访问边界

**当前可用项目内资料不足以可靠重建旧 PDI runtime，037 隔离重建门禁未放行。** 项目已保存标准 DSSAT `v4.8.0.24` 的选定文件，以及旧 `dssat-pdi 4.8.0.24+2~a4ae650-1` 包版本与二进制哈希；没有该修订版完整 native 源码、PDI/ZMQ hooks、Debian packaging/patchset 或 build provenance。`source_recovery_status=BLOCKED_BY_ACCESS`，同时说明项目内的部分上游源码证据仍可用；见[最终门禁](../results/dssat_pdi_source_trace_036/final_gate.json)。

036 文件要求仅在 `AGENTS.md` 明确允许时追踪外部网络来源；项目 `AGENTS.md` 限定只读写当前项目目录，并要求文件在项目外时请用户放入项目。因此本轮仅检查项目内历史文件和本仓库 Git 对象/remote 配置，没有访问公开站点、下载元数据、进入容器安装目录或查询系统包。`EXTERNAL_TRACE_BLOCKED_BY_PROJECT_BOUNDARY` 是**本次审计访问边界**，不是“公开源码确实不存在”的证据。本轮没有运行 DSSAT、WGEN、PPO，也没有打补丁或编译。

## 项目内实得线索

[历史证据索引](../results/dssat_pdi_source_trace_036/project_evidence_index.csv)汇集 003_06_07_01、003_06_07_02、004_22、030、034、035：

| 线索 | 已记录事实 | 能证明的范围 |
| --- | --- | --- |
| native 安装件 | `/opt/dssat_pdi/dscsm048`，历史大小 10,630,088 字节，SHA-256 `a0714e0fe7cdc6dc62114647142d202286ed37fa2e4dfcded6e0a8b1c08637d5` | 004_22 与 003_06_07_01 的历史身份，不是当前实时哈希 |
| 包版本 | 004_22 `dpkg-query` 输出 `dssat-pdi 4.8.0.24+2~a4ae650-1` | 包版本曾与上述二进制在同一历史环境出现；无源包绑定 |
| 编译时路径 | 二进制字符串出现 `dssat-pdi-4.8.0.24+2~a4ae650/...` | patched 修订路径线索；004_22 同时记录该目录当时不存在 |
| 容器 | 004_22 保存 container/image ID | 可供将来核对镜像；没有 Dockerfile 或 image build 记录 |
| Python 侧 | 003_06_07_01 历史 import `gym-dssat-pdi==0.0.5`；`requirements.txt` 声明本地 `0.0.9` | import 与声明不同，Python 包来源/commit 未闭合 |
| 标准上游 | 项目内 v4.8.0.24 选定源码文件，历史审计记录提交 `caaa55c6bee21aa894b325b67dad7ccacb05295b` | 官方上游静态源，不等于 `+2~a4ae650` PDI 包源码 |

## 版本串与 `a4ae650`

`4.8.0.24+2~a4ae650-1` 是历史 `dpkg-query` 所见版本。按格式可候选拆为上游版本字段 `4.8.0.24+2~a4ae650` 与 Debian revision `1`；`+2` 与 `~a4ae650` 的含义尚无 changelog 或 Git 对象核实。详见[版本串分析](dssat_pdi_version_string_analysis_036.md)。项目仓库 `git cat-file -t a4ae650` 没有找到对象；这不排除外部仓库存在。[短串追踪表](../results/dssat_pdi_source_trace_036/a4ae650_trace.csv)把包 metadata、二进制字符串和未验证的外部对象分开记录。不能把 `a4ae650` 宣布为真实 Git commit 或 tag。

## 仓库、源码与 hook

项目内论文文本提到原 Gym-DSSAT/PDI 的 `https://gitlab.inria.fr/rgautron/gym_dssat_pdi`，是**公开仓库候选地址**，本轮未访问，未核对 owner、branch/tag、commit、native source、packaging 或与 `a4ae650` 的关系。项目本身 Git remote 为 `git@github.com:Rachel0305/gym-dssat-pdi.git`，这是研究项目 checkout 的 remote，不能视为安装包源仓库。未找到本地 `.dsc`、`.orig.tar.*`、`.debian.tar.*`、`debian/control`、`rules`、`changelog`、patchset、Dockerfile 或 CI/build script。

项目保存的 Python wrapper 使用 `zmq.PAIR` 与 native 进程通信，但[hook 清单](../results/dssat_pdi_source_trace_036/native_pdi_hook_inventory.csv)没有任何**native PDI/ZMQ hook** 可核对。上游保存的 `CSM.for` 文件没有 PDI 标记，不能由此断言外部完整仓库没有 hooks。未发现能建立 `REBUILDABLE_COMPATIBLE_BRANCH_FOUND` 的完整候选源树。

## `ipexp.for` 与包/二进制绑定

项目上游 `InputModule/ipexp.for` SHA-256 是 `ff2258ae95fa12765178a3f3b359d563b45ae22865506d16b288fb9117d9f4d4`，其 `IPFLD` 三处 `IOSTAT=0` 后覆写坐标和后续 `ERRNUM .NE. 0` 门禁，在**上游保存文件**中可复核。`+2~a4ae650` PDI 候选的 `ipexp.for` 没有找到，故[比较表](../results/dssat_pdi_source_trace_036/ipexp_source_compare.csv)将包内文件状态记为 `NOT_FOUND`；不能判断其 SHA、是否还有相同 bug，或包 patchset 是否已经处理坐标。

历史 `dpkg-query` 包版本与二进制 SHA 在 004_22 同一次检查里出现，故[二进制绑定记录](../results/dssat_pdi_source_trace_036/binary_source_binding.json)仅给 `PACKAGE_VERSION_MATCH_ONLY`。没有源包文件、构建日志或公开 binary package 的可比校验和，不能把标准上游源码与这个已安装二进制强绑定。[来源链](../results/dssat_pdi_source_trace_036/build_provenance_chain.md)逐段标明确认、支持和未解决的环节。

## 037 门禁及最小缺口

`candidate_for_037_isolated_rebuild=false`。最小缺口是把 **`dssat-pdi 4.8.0.24+2~a4ae650-1` 的完整可审计源包或源仓库快照**放入项目，至少包括准确 `InputModule/ipexp.for`、native PDI/ZMQ hooks、Debian packaging/patchset、构建脚本/依赖，以及源版本与历史二进制哈希的绑定证据。收到后再核对 `a4ae650` 对象和坐标逻辑，并重新审查 037 门禁。若旧包确实无法获取，应设计明确版本的新 PDI-enabled runtime 分支并把它标为新实现，不能称为旧 runtime 的原样重建。
