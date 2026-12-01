# 036 `dssat-pdi 4.8.0.24+2~a4ae650-1` 源码包与构建来源追踪

## 0. 任务目标

本任务承接 035。

035 已确认：

- 历史 Gym-DSSAT/PDI 启动链为：

```text
gym_dssat_pdi
  ↓
/opt/dssat_pdi/run_dssat
  ↓
/opt/dssat_pdi/dscsm048
```

- 历史 native 二进制 SHA-256 为：

```text
a0714e0fe7cdc6dc62114647142d202286ed37fa2e4dfcded6e0a8b1c08637d5
```

- 历史安装包版本为：

```text
dssat-pdi 4.8.0.24+2~a4ae650-1
```

- 二进制字符串中出现编译时源码路径：

```text
/home/gymdev/gym_dssat_pdi/dssat-pdi-4.8.0.24+2~a4ae650/...
```

- 当前项目内只有标准上游 DSSAT `v4.8.0.24` 的部分源码文件；
- 没有找到与 `4.8.0.24+2~a4ae650-1` 对应的完整 PDI-enabled native 源码树；
- 没有找到 native PDI/ZMQ hooks；
- 没有找到该包的完整 patchset、Debian packaging、build script 或构建日志；
- `a4ae650` 目前只是版本串线索，**不能直接当作已经核验的 Git commit**；
- 035 门禁为：

```text
runtime_source_match_status = MATCH_PARTIAL
build_contract_status = BLOCKED_MISSING_SOURCE
```

本任务只做**来源追踪与证据恢复**，不编译、不打补丁、不替换 runtime。

核心目标：

> 找到或尽可能锁定 `dssat-pdi 4.8.0.24+2~a4ae650-1` 对应的完整源码来源、版本标识、PDI native hooks、Debian/包构建文件、patchset 和 build provenance。

---

# 1. 严格边界

本任务为：

```text
SOURCE_PACKAGE_AND_BUILD_ORIGIN_TRACE_ONLY
```

禁止：

- 修改 `/opt/dssat_pdi`；
- 修改当前 `dscsm048`；
- 修改项目已有源码；
- 打补丁；
- 编译；
- 安装任何系统包；
- 安装新 Python 包；
- 修改 Docker 镜像；
- 修改 FileX / WTH / CLI / D222；
- 运行 DSSAT；
- 运行 WGEN；
- 运行 PPO；
- 自动重跑 YC/HLA；
- 自动 commit；
- 自动 push。

允许：

- 只读搜索项目内现有历史记录；
- 只读读取 Git history；
- 只读读取已归档 package/version/source-path 证据；
- 如果 `AGENTS.md` 明确允许，且当前环境具备网络：
  - 搜索公开仓库；
  - 搜索 Debian/Ubuntu source package 索引；
  - 搜索 GitHub/GitLab/公开 release；
  - 搜索 PyPI / package metadata；
  - 搜索历史文档与安装说明。
- 允许下载**纯文本/源码元数据或源码归档**到项目内专用审计目录，但仅在：
  1. `AGENTS.md` 允许；
  2. 网络访问允许；
  3. 来源为公开可审计来源；
  4. 不执行下载内容。

若 `AGENTS.md` 不允许访问项目外或网络：

- 不越界；
- 记录为 `EXTERNAL_TRACE_BLOCKED_BY_PROJECT_BOUNDARY`；
- 仍完成项目内线索整理；
- 不猜测。

---

# 2. 需要追踪的核心标识

以下字符串必须逐项追踪：

```text
dssat-pdi
4.8.0.24+2~a4ae650-1
4.8.0.24+2~a4ae650
a4ae650
dscsm048
gymdev
gym_dssat_pdi
dssat-pdi-4.8.0.24+2~a4ae650
```

同时搜索可能的近似版本：

```text
4.8.0.24
4.8.0.024
0.0.5
0.0.9
```

注意：

- 不把 `a4ae650` 自动解释为 Git commit；
- 必须找到仓库对象、package metadata、changelog、source archive、build record 等证据后才能分类。

---

# 3. 项目内历史证据再整理

先从已有结果中提取并结构化以下证据：

- 003_06_07_01
- 003_06_07_02
- 004_22
- 030
- 034
- 035

重点记录：

- package version；
- binary hash；
- binary size；
- source path strings；
- package manager 输出；
- image/container ID；
- build metadata；
- wrapper/package version；
- requirements 声明；
- Python import 实际版本；
- native launch path；
- upstream DSSAT commit。

输出：

```text
results/dssat_pdi_source_trace_036/project_evidence_index.csv
```

字段至少：

- evidence_id
- source_file
- evidence_type
- value
- timestamp_if_known
- confidence
- interpretation
- limitation

---

# 4. 判断包版本格式来源

专门分析：

```text
4.8.0.24+2~a4ae650-1
```

需要判断它是否符合：

- Debian package version；
- Ubuntu package version；
- custom dpkg build；
- internal CI version；
- Git-describe 派生版本；
- 其他 packaging convention。

必须把版本串拆解为候选组成：

```text
upstream_version
local_revision
git_fragment
debian_revision
```

但在没有证据时，用：

```text
POSSIBLE
LIKELY
UNCONFIRMED
```

不要写成确定事实。

输出：

```text
docs/dssat_pdi_version_string_analysis_036.md
```

---

# 5. 公开源码与仓库追踪

若允许网络，搜索公开来源：

## 5.1 Git 仓库

搜索：

- GitHub
- GitLab
- Bitbucket
- 公开镜像

查询组合至少包括：

```text
"dssat-pdi"
"gym_dssat_pdi"
"dssat-pdi 4.8.0.24"
"a4ae650"
"gymdev dssat"
"dscsm048 zmq"
"dssat pdi zmq"
```

若发现仓库：

记录：

- repository URL
- owner
- branch/tag
- commit
- commit date
- whether `a4ae650` matches
- whether full native source exists
- whether PDI/ZMQ hooks exist
- whether package/build scripts exist
- whether `InputModule/ipexp.for` exists
- whether package version is reproducible

不要 clone 整个大型仓库，除非：

- 项目边界允许；
- 且确有必要。

优先：

- Git remote metadata；
- raw file；
- source archive；
- tag/commit page；
- package release metadata。

---

## 5.2 Debian / Ubuntu / apt source

搜索：

```text
dssat-pdi
4.8.0.24+2~a4ae650-1
```

目标找：

- `.dsc`
- `.orig.tar.*`
- `.debian.tar.*`
- `debian/control`
- `debian/rules`
- `debian/changelog`
- `debian/patches/`
- package source URL
- maintainer
- build dependencies
- binary package mapping

若找到 source package：

只读检查其 metadata。

如果允许下载，保存到：

```text
results/dssat_pdi_source_trace_036/external_source_metadata/
```

不要安装。

---

## 5.3 PyPI / Python 包来源

搜索：

- `gym-dssat-pdi`
- `gym_dssat_pdi`
- 0.0.5
- 0.0.9

检查：

- project URLs；
- source repository；
- release files；
- metadata；
- maintainer；
- installation docs；
- native runtime dependency说明。

目标不是证明 Python 包等于 native 包，而是寻找：

> Python wrapper 与 native `dssat-pdi` package 的共同来源仓库/维护者。

---

# 6. `a4ae650` 追踪

单独建立：

```text
results/dssat_pdi_source_trace_036/a4ae650_trace.csv
```

至少列：

- candidate_repository
- candidate_object_type
- candidate_full_hash
- match_status
- date
- message_or_tag
- relationship_to_dssat_pdi
- evidence_strength

状态：

- `EXACT_COMMIT_MATCH`
- `TAG_OR_VERSION_MATCH`
- `PACKAGE_METADATA_MATCH`
- `STRING_ONLY`
- `NO_MATCH`
- `UNRESOLVED`

只有找到公开仓库中以 `a4ae650...` 开头的真实 commit，且内容与 dssat-pdi 对应，才能称：

```text
EXACT_COMMIT_MATCH
```

---

# 7. PDI / ZMQ native hooks 搜索

如果找到候选源码树，重点搜索：

```text
zmq
ZMQ
PAIR
socket
connect
bind
PDI
pdi
send
recv
recv_json
send_json
DailyWeatherCheck
```

记录：

- native hook file；
- language；
- call site；
- protocol；
- build dependency；
- whether Python wrapper contract can map to it。

输出：

```text
results/dssat_pdi_source_trace_036/native_pdi_hook_inventory.csv
```

字段：

- repository_or_package
- file
- symbol
- role
- dependency
- wrapper_contract_match
- confidence

---

# 8. `ipexp.for` 对应关系

如果找到候选完整源码：

比较其：

```text
InputModule/ipexp.for
```

与项目现有上游文件：

```text
results/yc_wgen_cli_pilot/003_06_07_02/upstream_source/v4.8.0.24/InputModule/ipexp.for
```

重点比较：

- SHA-256；
- `IPFLD` 坐标读取逻辑；
- `ERRNUM/IOSTAT` 条件；
- PDI package 是否对该文件另有 patch；
- package patchset 是否已经修过坐标问题。

输出：

```text
results/dssat_pdi_source_trace_036/ipexp_source_compare.csv
```

状态：

- `IDENTICAL`
- `PATCHED`
- `DIFFERENT`
- `NOT_FOUND`

---

# 9. Packaging / build provenance

如果找到：

- Debian source package；
- Dockerfile；
- CI workflow；
- build shell script；
- Makefile；
- CMake wrapper；
- package build script；

建立构建来源链：

```text
source repo/commit
    ↓
package patchset
    ↓
build dependencies
    ↓
build command
    ↓
binary package
    ↓
/opt/dssat_pdi/dscsm048
```

输出：

```text
results/dssat_pdi_source_trace_036/build_provenance_chain.md
```

其中每一步必须标：

- `CONFIRMED`
- `SUPPORTED`
- `UNRESOLVED`

---

# 10. 与历史二进制哈希的绑定

当前历史 SHA-256：

```text
a0714e0fe7cdc6dc62114647142d202286ed37fa2e4dfcded6e0a8b1c08637d5
```

如果找到公开 binary package：

允许只读比较：

- package filename；
- package checksum；
- extracted binary checksum（若项目边界允许离线解包）；
- size；
- build ID；
- debuglink；
- version strings。

若不能合法/安全获取对应 binary：

不要猜。

输出：

```text
results/dssat_pdi_source_trace_036/binary_source_binding.json
```

状态：

- `HASH_MATCH_CONFIRMED`
- `PACKAGE_VERSION_MATCH_ONLY`
- `SOURCE_VERSION_MATCH_ONLY`
- `NO_MATCH`
- `UNRESOLVED`

---

# 11. 来源可信度分级

对每个外部来源标记：

## A 级

- 官方/原作者仓库；
- 官方 package source；
- 官方 release；
- package maintainer archive。

## B 级

- 可信镜像；
- institutional archive；
- package index mirror。

## C 级

- 第三方 fork；
- 搜索缓存；
- 非官方转载。

不要使用 C 级来源单独宣布源码匹配。

---

# 12. 最终门禁

输出：

```text
results/dssat_pdi_source_trace_036/final_gate.json
```

至少包含：

```json
{
  "task": "036",
  "purpose": "DSSAT_PDI_SOURCE_PACKAGE_AND_BUILD_ORIGIN_TRACE",

  "runtime_modified": false,
  "build_executed": false,
  "patch_applied": false,
  "dssat_executed": false,
  "ppo_executed": false,

  "package_version": "4.8.0.24+2~a4ae650-1",

  "source_repository_status": "",
  "a4ae650_status": "",
  "native_pdi_source_status": "",
  "pdi_hooks_status": "",
  "packaging_source_status": "",
  "ipexp_match_status": "",
  "binary_source_binding_status": "",

  "source_recovery_status": "",
  "candidate_for_037_isolated_rebuild": false,
  "recommended_next_step": ""
}
```

`source_recovery_status` 只能是：

- `RECOVERED_EXACT`
- `RECOVERED_STRONG`
- `RECOVERED_PARTIAL`
- `NOT_FOUND`
- `BLOCKED_BY_ACCESS`
- `INCONCLUSIVE`

---

# 13. 放行 037 的最低条件

只有达到：

```text
source_recovery_status = RECOVERED_EXACT
```

或在证据充分时：

```text
RECOVERED_STRONG
```

并同时满足：

1. 找到完整 PDI-enabled native source；
2. 找到 PDI/ZMQ hooks；
3. 找到 packaging/build source；
4. 找到明确版本/commit；
5. 能解释 `4.8.0.24+2~a4ae650-1`；
6. `ipexp.for` 可以对应到候选源码；
7. 有至少强证据把该源码与历史 binary/package绑定；

才允许：

```text
candidate_for_037_isolated_rebuild = true
```

---

# 14. 如果只找到标准 DSSAT 上游源码

若最终只找到：

```text
DSSAT-CSM v4.8.0.24
```

而没有：

- PDI native hooks；
- package patchset；
- packaging/build scripts；

则：

```text
source_recovery_status = RECOVERED_PARTIAL
candidate_for_037_isolated_rebuild = false
```

不要重复 034/035 的失败路径。

---

# 15. 如果找不到旧 PDI 源码

如果确认：

- 旧 source package 不公开；
- 历史 repo 不可访问；
- package archive 不存在；
- PDI hooks 无法恢复；

则最终明确：

```text
LEGACY_PDI_RUNTIME_NOT_REPRODUCIBLE_FROM_AVAILABLE_SOURCES
```

并建议下一条路线改为：

> 设计一个明确版本、可审计、可重建的新 PDI-enabled DSSAT runtime 分支。

此时不要继续尝试把旧 runtime 强行“修复”。

---

# 16. 中文报告

生成：

```text
docs/dssat_pdi_source_package_trace_036.md
```

必须回答：

1. `4.8.0.24+2~a4ae650-1` 是什么来源的版本串？
2. `a4ae650` 是否能对应真实 Git commit/tag/package对象？
3. 是否找到原 Gym-DSSAT/PDI 源仓库？
4. 是否找到完整 native PDI 源码？
5. 是否找到 PDI/ZMQ hooks？
6. 是否找到 Debian/Ubuntu source package 或 packaging 文件？
7. 是否找到 build script / Dockerfile / CI？
8. 候选源码里的 `ipexp.for` 与项目保存文件是否一致？
9. 候选源码中是否仍有同一坐标 ERRNUM/IOSTAT 逻辑？
10. 是否能把候选源码与历史 binary/package 做强绑定？
11. 是否可以进入 037 隔离重建？
12. 如果不能，最小剩余缺口是什么？

---

# 17. 输出目录

总目录：

```text
results/dssat_pdi_source_trace_036/
```

至少输出：

```text
project_evidence_index.csv
a4ae650_trace.csv
native_pdi_hook_inventory.csv
ipexp_source_compare.csv
binary_source_binding.json
build_provenance_chain.md
final_gate.json
```

如果允许外部公开来源元数据：

```text
external_source_metadata/
```

只保存：

- metadata；
- small text files；
- source manifest；
- checksum；
- package index；
- source archive metadata。

不要提交大型 binary。

---

# 18. Git 管理

本轮默认：

- 不 commit；
- 不 push。

未经用户明确确认，不上传 GitHub。

---

# 19. 停止条件

完成以下任一即可停止：

## 路线 A：成功恢复

找到足够强的：

- source repo / source package；
- PDI hooks；
- packaging；
- build provenance；
- version/commit绑定。

输出：

```text
candidate_for_037_isolated_rebuild = true
```

然后停止。

不要编译。

---

## 路线 B：仍找不到

若所有允许范围内均未找到：

输出：

```text
source_recovery_status = NOT_FOUND
```

或：

```text
BLOCKED_BY_ACCESS
```

并明确：

> 旧 runtime 无法从当前可用来源可靠重建。

然后停止。

不要继续猜。
不要打补丁。
不要编译。
不要运行 DSSAT。
不要运行 PPO。
