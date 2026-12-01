# 035 PDI Runtime 源码与构建合同恢复审计

## 0. 任务目标

本任务承接 034。

034 已确认：

- HLA / YC 的 FIELD 坐标在渲染后的 FileX 中可以保持正确值；
- 但 native DSSAT 生成的 `DSSAT48.INP/INH` 仍变为缺失值；
- 项目内保存的上游 DSSAT `v4.8.0.24` `InputModule/ipexp.for` 中，`ERRNUM/IOSTAT` 坐标逻辑确实可疑；
- 但当前实际运行的 **PDI-enabled `dscsm048`** 与这份上游源码之间的对应关系没有被证明；
- 项目内缺少完整的 PDI-enabled 源码树、PDI/ZMQ hooks、依赖、编译器、flags 和可复跑构建命令；
- 因此 034 停在：
  - `runtime_source_match_status=UNRESOLVED`
  - `build_status=BLOCKED_BY_BUILD_CONTRACT`

本任务目标不是修 bug，而是恢复或核实：

```
当前 PDI-enabled runtime
        ↓
对应源码来源
        ↓
PDI / ZMQ 修改
        ↓
依赖
        ↓
编译器 / flags
        ↓
构建命令
        ↓
可复跑 build contract
```

最终回答：

> 我们是否已经拥有足够证据，在下一任务中安全地隔离重建一个与当前 Gym-DSSAT/PDI 兼容的 `dscsm048`？

---

# 1. 严格边界

本任务为 **READ-ONLY RUNTIME PROVENANCE / BUILD-CONTRACT AUDIT**。

禁止：

- 修改 `/opt/dssat_pdi`；
- 修改已安装 `dscsm048`；
- 修改 `run_dssat`；
- 修改 Python 环境；
- 安装编译器、CMake、Fortran、ZMQ 或其他依赖；
- 打补丁；
- 编译任何新二进制；
- 修改正式 FileX；
- 修改 WTH / CLI / D222；
- 运行 PPO；
- 运行天气增强训练；
- 宣布旧 YC 结果失效；
- 自动重跑任何旧实验。

允许：

- 只读检查项目目录；
- 只读检查现有容器/当前 PDI 安装环境；
- 读取文件、版本、SHA-256、包元数据、软链接、启动脚本；
- 读取 shell history / Docker metadata / package metadata（若权限和项目规则允许）；
- 读取当前 runtime 依赖；
- 读取现有源码/README/安装脚本；
- 读取 Git 历史。

如果某项读取违反 `AGENTS.md` 或当前目录权限：

- 不越界；
- 记录为 `NOT_ACCESSIBLE_UNDER_CURRENT_BOUNDARY`；
- 不猜。

---

# 2. 为什么本任务必须检查项目外当前安装环境

034 已经证明：

仅检查项目目录无法建立完整 build contract。

因此，本任务允许在**只读前提下**检查当前实际使用环境，例如：

- `/opt/dssat_pdi/`
- 当前容器中的 PDI 安装目录；
- 当前运行 Python 环境；
- 已安装 Gym-DSSAT/PDI 包位置；
- 可执行文件动态依赖；
- 启动脚本；
- 包元数据；
- 容器镜像元数据。

但：

**绝对禁止写入或修改这些位置。**

---

# 3. 当前 runtime 身份核对

首先确认当前实际运行入口。

需要记录：

## 3.1 启动链

追踪：

```
Gym-DSSAT / wrapper
    ↓
run_dssat
    ↓
dscsm048
```

记录：

- wrapper 实际调用路径；
- `run_dssat` 内容；
- `dscsm048` 实际路径；
- 是否为软链接；
- 最终 resolved path。

---

## 3.2 当前二进制身份

只读获取：

- 文件名；
- 大小；
- SHA-256；
- 修改时间；
- `INFO.OUT` 中版本标识；
- `strings` 中可识别版本信息（若安全可用）；
- 动态库依赖；
- 是否包含 PDI / ZMQ 相关 symbol 或字符串。

输出：

`results/pdi_build_contract_035/runtime_identity.json`

以及：

`results/pdi_build_contract_035/runtime_dependencies.csv`

---

# 4. 当前 Gym-DSSAT / PDI Python 包来源

记录：

- package name；
- package version；
- package install path；
- `pip show` / metadata；
- wheel / editable install / source checkout；
- `direct_url.json`（若存在）；
- package RECORD；
- Git commit / source URL（若 metadata 提供）；
- PDI client / ZMQ client 源码位置；
- 启动 native runtime 的代码位置。

重点回答：

> 当前 Python 侧是从哪个仓库/版本安装的？

输出：

`results/pdi_build_contract_035/python_package_provenance.csv`

---

# 5. PDI-enabled native 源码来源搜索

系统性搜索以下关键词：

- `dscsm048`
- `dssat_pdi`
- `PDI`
- `ZMQ`
- `zmq`
- `pyzmq`
- `socket`
- `bind`
- `connect`
- `run_dssat`
- `CSM.for`
- `ipexp.for`
- `CMakeLists.txt`
- `Makefile`
- `gfortran`
- `ifort`
- `cmake`
- `build`
- `install`
- `Dockerfile`
- `setup.py`
- `pyproject.toml`
- `requirements`
- `environment.yml`
- `conda`
- `apt install`
- `libzmq`

搜索范围：

1. 项目目录；
2. 当前 Gym-DSSAT/PDI Python 包安装目录；
3. `/opt/dssat_pdi`；
4. 当前容器内与该 runtime 明确相关的源码/脚本目录；
5. Git 历史；
6. Dockerfile / compose / image build metadata；
7. 已有 docs / results 中历史构建痕迹。

禁止无边界扫描整个磁盘。

---

# 6. 检查是否存在完整 PDI 源码树

如果找到源码树，必须核对它是否至少包含：

- DSSAT native 源码；
- `InputModule/ipexp.for`；
- `CSM.for`；
- PDI / ZMQ hooks；
- client/server protocol相关 native 代码；
- build system；
- dependency declaration；
- version or commit metadata。

输出：

`results/pdi_build_contract_035/native_source_tree_inventory.csv`

字段至少：

- path
- component
- exists
- sha256_or_git_commit
- pdi_related
- build_related
- evidence_strength
- notes

---

# 7. 当前 runtime 与源码匹配证据

不要仅凭版本号一致宣布匹配。

分别评估：

## 强证据

例如：

- binary build metadata 明确记录 source commit；
- Dockerfile 指向具体 commit；
- build script 明确编译该 source tree；
- package release 包含与 binary 对应 hash；
- source embedded build ID；
- Git commit + binary checksum 有历史记录；
- 可复现的 release artifact记录。

## 中等证据

例如：

- 相同版本号；
- 相同目标名；
- 相同源码日期；
- PDI hooks 与运行协议高度一致。

## 弱证据

例如：

- 只有 `v4.8.0.24`；
- 只有文件名 `dscsm048`。

最终状态：

`runtime_source_match_status`

只能是：

- `MATCH_CONFIRMED`
- `MATCH_STRONGLY_SUPPORTED`
- `MATCH_PARTIAL`
- `MISMATCH`
- `UNRESOLVED`

输出：

`results/pdi_build_contract_035/runtime_source_match.json`

---

# 8. 构建工具链恢复

只读确定当前或历史构建需要：

- OS / container base；
- Fortran compiler；
- compiler version；
- CMake / Make；
- C/C++ compiler；
- ZeroMQ；
- Fortran ZMQ binding（若有）；
- Python package依赖；
- include路径；
- link flags；
- runtime library path；
- build flags；
- PDI feature flags。

寻找：

- Dockerfile；
- shell script；
- CI workflow；
- install script；
- README build commands；
- Makefile / CMake preset；
- historical terminal command logs。

禁止现在安装任何缺失工具。

输出：

`results/pdi_build_contract_035/toolchain_inventory.csv`

---

# 9. 构建命令恢复

目标是恢复一个**可审查的候选 build recipe**，但本任务不执行。

格式示例：

```
source tree:
<path / commit>

dependencies:
...

configure:
...

compile:
...

output:
...

PDI runtime launch:
...
```

所有命令必须来自已有证据。

禁止：

- 凭经验补全未知 flag；
- 自行发明 CMake option；
- 自行猜 ZMQ 链接方式。

若某项未知，明确写：

`UNKNOWN`

输出：

`results/pdi_build_contract_035/recovered_build_recipe.md`

---

# 10. 检查容器 / 镜像构建来源

如果当前 runtime 在 Docker 容器中：

只读检查可获得的：

- image ID；
- image tags；
- image history；
- labels；
- Dockerfile路径记录；
- compose配置；
- volume mounts；
- creation time。

重点寻找：

- runtime 是否在 image build 阶段编译；
- 是否从外部 release artifact 拷入；
- 是否从 Git clone 构建；
- 是否存在源代码路径已被删除。

输出：

`results/pdi_build_contract_035/container_provenance.json`

---

# 11. 检查历史安装痕迹

在明确相关目录中搜索：

- `.bash_history`（仅当前环境且权限允许时）
- install logs
- build logs
- shell scripts
- pip logs
- conda metadata
- apt package status

如果包含无关私人信息：

不要复制完整历史，只记录与 DSSAT/PDI 构建直接相关的命令片段和来源。

---

# 12. Build contract 判定

最终判断：

`build_contract_status`

只能为：

- `RECOVERED`
- `PARTIALLY_RECOVERED`
- `BLOCKED_MISSING_SOURCE`
- `BLOCKED_MISSING_PDI_HOOKS`
- `BLOCKED_MISSING_TOOLCHAIN`
- `BLOCKED_UNKNOWN_BINARY_ORIGIN`
- `UNRESOLVED`

### RECOVERED 最低要求

必须同时具备：

1. PDI-enabled native source tree；
2. source version / commit；
3. PDI hooks / protocol source；
4. build system；
5. compiler / dependency requirements；
6.明确 build command；
7. candidate output binary location；
8. runtime launch contract；
9. 有合理证据说明该源码对应当前或历史实际 runtime。

---

# 13. 若找到源码但与当前 runtime 不完全匹配

不要强行归类为当前正式 runtime 源码。

可以判断：

`REBUILDABLE_COMPATIBLE_BRANCH_FOUND`

但同时：

`runtime_source_match_status != MATCH_CONFIRMED`

这种情况下下一步只能做：

**兼容性隔离重建实验**

不能说：

“重建当前正式 runtime”。

---

# 14. 不做任何编译

本任务即使成功恢复：

- 完整源码；
- 编译器；
- CMake命令；
- ZMQ依赖；

也必须停止。

禁止在 035 中：

- build；
- patch；
- run candidate binary。

下一任务再进行。

---

# 15. 输出目录

总目录：

`results/pdi_build_contract_035/`

至少输出：

- `runtime_identity.json`
- `runtime_dependencies.csv`
- `python_package_provenance.csv`
- `native_source_tree_inventory.csv`
- `runtime_source_match.json`
- `toolchain_inventory.csv`
- `recovered_build_recipe.md`
- `container_provenance.json`
- `evidence_index.csv`
- `final_gate.json`

中文报告：

`docs/pdi_runtime_build_contract_recovery_035.md`

---

# 16. final_gate.json

至少包含：

```json
{
  "task": "035",
  "purpose": "PDI_RUNTIME_SOURCE_BUILD_CONTRACT_RECOVERY",
  "read_only": true,
  "runtime_modified": false,
  "source_modified": false,
  "build_executed": false,
  "patch_applied": false,
  "ppo_executed": false,

  "runtime_identity_status": "",
  "runtime_source_match_status": "",
  "pdi_source_status": "",
  "toolchain_status": "",
  "build_recipe_status": "",
  "build_contract_status": "",

  "candidate_for_isolated_rebuild": false,
  "recommended_next_step": ""
}
```

---

# 17. 中文报告必须回答

1. 当前真正被 Gym-DSSAT 调用的 native runtime 是哪个文件？
2. 当前 runtime 的 SHA-256、版本、动态依赖是什么？
3. 当前 Gym-DSSAT/PDI Python 包来自哪里？
4. 是否找到完整 PDI-enabled native 源码？
5. 是否找到 PDI/ZMQ hooks？
6. 是否能确认该源码就是当前 runtime 的源码？
7. 是否恢复了编译器、依赖和 build flags？
8. 是否恢复了明确的构建命令？
9. build contract 是否达到可隔离重建级别？
10. 如果没有，具体缺什么？
11. 下一步是否可以进入“036 隔离重建 + IPFLD patch A/B”？
12. 如果不能，最小还缺哪一项证据？

---

# 18. 下一步判定

## 若 `build_contract_status=RECOVERED`

推荐：

`036_ISOLATED_PDI_REBUILD_AND_IPFLD_PATCH_AB`

但 035 不执行。

---

## 若 `PARTIALLY_RECOVERED`

明确列出最少缺失项。

不要重复泛化搜索。

---

## 若仍 BLOCKED

如果确认：

- 当前 PDI binary origin 无法恢复；
- PDI source不在环境中；
- build recipe不存在；

则给出：

`BLOCKED_BY_RUNTIME_PROVENANCE`

并建议后续只考虑：

1. 获取原 Gym-DSSAT/PDI 项目/作者提供的源码与构建说明；
2. 或重新建立一个明确版本的新 PDI-enabled runtime 分支。

禁止继续盲猜 patch。

---

# 19. Git 与版本管理

本任务只新增：

- 报告；
- CSV；
- JSON；
- 小型文本证据索引。

不要复制提交大型二进制。

未经用户明确确认：

- 不 commit；
- 不 push。

---

# 20. 停止条件

完成：

- runtime身份；
- source provenance；
- PDI hooks；
- toolchain；
- build recipe；
- build contract判定；

后立即停止。

不要编译。
不要打补丁。
不要运行 PPO。
不要修改正式 runtime。
