# 036 `dssat-pdi 4.8.0.24+2~a4ae650-1` 版本串分析

`004_22` 的项目内历史 `dpkg-query -W` 输出记录包名 `dssat-pdi`、版本 `4.8.0.24+2~a4ae650-1`。这**确认它曾是容器所见的 dpkg 包版本字符串**；不能仅凭字符串确认它来自 Debian/Ubuntu 官方仓库、内部 CI 或维护者自建包。035/036 未访问外部包索引或当前容器。

按 Debian 版本号的常见写法，该字符串可以**句法上**拆为：

| 片段 | 候选解释 | 可信程度 |
| --- | --- | --- |
| `4.8.0.24+2~a4ae650` | 上游版本字段（最后一个 `-` 之前） | LIKELY；由 dpkg 版本格式和历史输出支持 |
| `4.8.0.24` | DSSAT 核心版本基底 | LIKELY；与历史 `INFO.OUT` 的 `4.8.0.024` 相符，但尾部零格式不同 |
| `+2` | 本地/派生修订次数或 packaging 变体 | POSSIBLE；没有 changelog 解释其语义 |
| `~a4ae650` | 带波浪号的修订片段；可能取自短 Git 哈希 | POSSIBLE；没有相应 Git 对象或标签证明 |
| `-1` | Debian revision 字段 | LIKELY；不等于已证明的官方 Debian 包 |

`a4ae650` 在历史包版本和二进制编译路径中重复出现，但项目仓库执行 `git cat-file -t a4ae650` 返回“Not a valid object name”。这只说明**当前项目 Git 对象库**没有该对象。没有查询原作者仓库、包 changelog 或 source archive，因此其 Git commit/tag 身份为 **UNCONFIRMED**，不可扩写为完整哈希。

`gym-dssat-pdi==0.0.5` 是历史 Python 实际 import 版本；`requirements.txt` 中的 `gym-dssat-pdi-0.0.9` 是项目依赖声明。这两者与 native `dssat-pdi 4.8.0.24+2~a4ae650-1` 是不同版本空间，不可合并成一个版本结论。
