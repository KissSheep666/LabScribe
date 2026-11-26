# LabScribe SOP 条件图设计（提议稿）

> **状态：提议，尚未实现。**
> 本文描述的 `transitions` / `run_state` / `ConditionEvaluator` / `labscribe sop graph` 都还不存在于代码中。
> 当前实现仍是线性列表：`labscribe/schema.py::SOP.steps`，`validate_step_order` 只放行"第一个未完成步骤"。
> 写这份文档的目的是把"要不要改、怎么改、怎么验证"讲清楚，而不是宣布它已经可用。

一句话对照：

| | 现状（线性 SOP） | 本文提议（条件图） |
| --- | --- | --- |
| 结构 | `steps` 列表 | 节点 = 步骤，边 = 带条件标签的转移 |
| 推进 | 只认"第一个未完成步骤" | 存 `current_step`，查它的合法出边 |
| 重复 | 主键 + 完成集合，事实上只能一次 | `visits` 计数 + `max_visits` |
| 分支 | 无法表达 | 同一步可以有多条出边 |
| 决策 | 没有决策，只有"下一步" | 规则判确定的，模型判语义的 |

---

## 1. 问题：线性 SOP 假设不成立

### 1.1 现在的实现

`labscribe/schema.py` 里，一个 SOP 就是一串步骤：

```python
@dataclass(slots=True)
class SOP:
    experiment_id: str
    name: str
    version: str
    steps: list[SOPStep]
```

`labscribe/agent/tools.py::validate_step_order` 的判定只有这一条：

```python
expected = next((s for s in sop.steps if s.id not in completed), None)
```

也就是说：**"下一步"永远等于"第一个没做完的步骤"，只允许它。**

### 1.2 真实流程不是一条直线

实验室里至少有四类结构是列表表达不了的：

| 结构 | 例子 | 列表模型的表现 |
| --- | --- | --- |
| 分支 branch | 终点清晰 → 记录；终点模糊 → 复核 | 只能有一条"next" |
| 循环 loop | 冲洗 3 次 | 第二次进入被当成重复 |
| 回退 rollback | 复核完回到"判断终点" | 完成过的步骤无法再次推进 |
| 并行 parallel | 两个通道同时处理 | 只能串行 |

### 1.3 一个具体的失败例子

假设滴定 SOP 的 S4 是"判断终点"，它有三个结局：

- S5 记录结果（终点清晰）
- S6 指示剂复核（终点模糊）
- S7 异常上报（读数超限）

并且 S6 复核完成后要**回到 S4** 再判断一次。

当 S1–S3 已完成时，`expected` 是 S4。此时操作者请求 S6：

```text
validate_step_order("S6") → { "allowed": False,
                              "message": "out of order: expected step S4 (...)" }
```

**系统不会崩溃，这才是最麻烦的地方。** 它只是安静地拒绝了一个正确操作，操作者卡在 S4，
表现上像是"Agent 不会干活"，实际是门禁只认识直线。

### 1.4 四个被写死的假设

| 假设 | 写死在哪 | 现实 |
| --- | --- | --- |
| (a) 每步只发生一次 | `step_state` 的 `PRIMARY KEY (experiment_id, session_id, step_id)` | 冲洗、复核会重复 |
| (b) S4 之后一定是 S5 | `steps` 列表顺序 | 可能是 S5/S6/S7 |
| (c) 不能回退 | 完成集合只增不减 | 复核后回 S4 |
| (d) 没有条件 | 没有字段能写"什么情况下走哪条" | 终点清晰度是核心判断 |

### 1.5 第二个独立障碍：数据库主键

即使把 `validate_step_order` 改成图，也还不够。`labscribe/store/db.py` 里：

```sql
CREATE TABLE IF NOT EXISTS step_state (
    experiment_id TEXT,
    session_id TEXT,
    step_id TEXT,
    completed_at REAL,
    PRIMARY KEY (experiment_id, session_id, step_id)
);
```

`mark_step_complete` 用的是 `INSERT OR REPLACE`。同一个步骤完成第二次时，不是新增一条记录，
而是**覆盖第一次的 `completed_at`**；`completed_steps` 又按步骤去重返回。
所以从物理上就无法留下"S8 来过三次"的证据。

> **类比：单行道上的打卡机。** 同一个站只能打一次卡，第二次经过时它把第一次的时间改掉。
> 你想修的是"路线图"，但打卡机本身也不支持回头。

结论：结构改造必须同时动"图的数据结构"和"运行状态表"，只改工具函数属于治标。

---

## 2. 两个不同的问题（重要区分）

这是整份设计里最需要说清楚的一点：**结构问题和决策问题不是一回事。**

| | 结构问题（能不能去） | 决策问题（该去哪） |
| --- | --- | --- |
| 本质 | 图的可达性：有没有这条边 | 语义判断：现在算不算"终点已到" |
| 例子 | S4 有没有到 S6 的边 | 最近 2 秒的读数斜率算不算走平 |
| 谁来解 | 代码查表，确定性、可单测 | 规则或模型 |
| 失败表现 | 正确操作被拒（allowed=False） | 选错分支（走了 S5，其实是 S6） |
| 需要 AI 吗 | **不需要** | 需要 |

顺序不能反。**如果结构问题没解决，模型的判断只会被门禁拒掉**：模型说"应该去 S6"，
`validate_step_order` 回答"只能去 S4"，于是模型什么也做不了。

这也解释了现在 Agent 为什么显得窄：一个线性的 5 步 SOP 根本没有岔路口，
模型能做的只有"按顺序点名"，判断力没有用武之地。结构先打开，决策才有意义（详见 [§7](#7-决策分层三类条件谁来判断)）。

---

## 3. 目标形态：带条件的图

定义很朴素：

- **节点 Node = 一个步骤**（`SOPStep`）。
- **边 Edge = 一条转移**（`Transition`），边上挂一个**条件标签**。

下面是一个比现有 `data/sop/titration.yaml` 多几步的假设流程（现有文件只有 S1–S5，没有 S6–S9），
用来展示分支、回退和自环：

```text
                    ┌─ endpoint_clear ──────────► S5 记录结果 ─┐
                    │                                          │
S1→S2→S3→S4 ────────┼─ endpoint_ambiguous ──────► S6 指示剂复核 ─┼─► S8 清洗与复位
   判断终点         │          │                               │        │
                    │          └─ review_done（回退）► S4       │        ├─ rinse_count_lt_3 ─► S8（自环）
                    │                                          │        │
                    └─ reading_out_of_range ──► S7 异常上报 ───┘        └─ rinse_count_gte_3 ► S9 结束
```

同样的信息，用表格更精确：

| 从 | 条件标签 `when` | 到 | 说明 |
| --- | --- | --- | --- |
| S4 | `endpoint_clear` | S5 | 读数斜率趋零、颜色稳定 |
| S4 | `endpoint_ambiguous` | S6 | 颜色有变化但读数未稳 |
| S4 | `reading_out_of_range` | S7 | 超出 `events.limits` |
| S6 | `review_done` | S4 | 复核完成，回到判断 |
| S5 | —（无条件） | S8 | 记录完进入清洗 |
| S7 | —（无条件） | S8 | 上报后进入清洗 |
| S8 | `rinse_count_lt_3` | S8 | 还要再冲一次 |
| S8 | `rinse_count_gte_3` | S9 | 冲洗完成 |

> **类比：地铁线路图，不是时刻表。** 图只告诉你"这一站能到哪些下一站"，不规定你必须几点坐哪班车；
> 走哪条线由当前情况（条件）决定。

---

## 4. 数据结构改动

### 4.1 字段

`SOPStep` 增加两个字段，`SOP` 增加起点和两个小工具方法：

| 类型 | 字段 | 含义 |
| --- | --- | --- |
| `SOPStep` | `transitions: list[Transition]` | 从本步出发的合法边；空表示无出边 |
| `SOPStep` | `max_visits: int \| None` | 最多进入几次；`None` 表示不限制 |
| `SOP` | `start: str \| None` | 起始步骤；缺省取 `steps[0]`（兼容旧文件） |
| `Transition` | `to: str` | 目标步骤 id |
| `Transition` | `when: str` | **条件标签**，不是表达式 |
| `Transition` | `description: str` | 给人看的解释，进入审计与 prompt |

### 4.2 示意代码

```python
@dataclass(slots=True)
class Transition:
    to: str
    when: str                       # 标签，如 "endpoint_clear"，不是 "reading > 14"
    description: str = ""

@dataclass(slots=True)
class SOPStep:
    id: str
    name: str
    instruction: str
    transitions: list[Transition] = field(default_factory=list)
    max_visits: int | None = None
    # ... 其余字段不变
```

`SOP` 上的两个 helper 只做查表，不含判断逻辑：

```python
def allowed_next(self, current_step: str) -> list[Transition]: ...
def is_terminal(self, step_id: str) -> bool:
    return not self.get_step(step_id).transitions
```

### 4.3 `when` 是标签，不是表达式

这是一个**刻意的限制**。不要写：

```yaml
when: "reading > 14"     # 不做这个
```

原因有三条：

1. 表达式会把业务逻辑散进 YAML，改一个阈值要改数据文件，且难以单测；
2. 表达式无法交给模型判断——模型能理解"终点是否清晰"，但没法可靠地替你求值一个字符串；
3. 标签是一个稳定接口：代码可以注册求值器，模型可以按标签讨论，日志可以按标签统计。

标签到"谁来判"的映射见 [§7](#7-决策分层三类条件谁来判断)。

### 4.4 YAML 形态

只展示有结构变化的部分（S1–S3、S5、S7、S9 的正文省略）：

```yaml
experiment_id: exp-titration
version: "2.0"
start: S1
steps:
  - id: S4
    name: 判断终点
    transitions:
      - { to: S5, when: endpoint_clear,     description: 读数斜率趋零且颜色稳定 }
      - { to: S6, when: endpoint_ambiguous, description: 颜色有变化但读数未稳 }
      - { to: S7, when: reading_out_of_range, description: 超出 events.limits }
  - id: S6
    name: 指示剂复核
    transitions:
      - { to: S4, when: review_done, description: 复核完成，回到终点判断 }
  - id: S8
    name: 清洗与复位
    max_visits: 3
    transitions:
      - { to: S8, when: rinse_count_lt_3,  description: 还需要再冲洗一次 }
      - { to: S9, when: rinse_count_gte_3, description: 冲洗完成 }
```

注意 S8 的 `max_visits: 3`：第一次进入算 1 次，自环两次后 `visits=3`，
`rinse_count_gte_3` 成立，走 S9。自环和上限都要能被测试（见 [§10](#10-验证清单)）。

---

## 5. 状态管理

### 5.1 为什么要新表

`step_state` 回答的是"哪些步骤做过"，而图需要回答两个新问题：

- **我现在在哪？**（位置）
- **这一步来了几次、按什么顺序来的？**（次数与路径）

`step_state` 的主键从物理上禁止重复，`INSERT OR REPLACE` 还会覆盖时间戳，
所以不是加两列能解决的。新增一张按"一次实验运行"组织的表：

| 字段 | 类型 | 说明 |
| --- | --- | --- |
| `run_id` | TEXT PK | 一次运行的主键 |
| `experiment_id` | TEXT | 对应哪个 SOP |
| `session_id` | TEXT | 最近一次触碰它的视觉会话 |
| `current_step` | TEXT | 当前所在步骤，显式存储 |
| `visits` | JSON | 各步骤进入次数，如 `{"S8": 2}` |
| `path` | JSON | 实际走过的步骤序列，如 `["S1","S2","S3","S4","S6","S4","S5"]` |
| `status` | TEXT | `running` / `done` / `aborted` |
| `started` / `updated` | REAL | 起止时间，便于统计与清理 |

### 5.2 位置必须显式存

旧模型里"当前位置"是**推**出来的：第一个不在 `completed` 里的步骤。
有了回退和循环后，"第一个未完成"不再唯一——S4 去过两次，它算完成还是没完成？
显式存 `current_step` 就没有这个歧义：位置是事实，不是推断。

### 5.3 `path` 是可审计的轨迹

`visits` 只给次数，`path` 给顺序，两者互补。一次带复核和冲洗的实验可能是：

```text
S1 → S2 → S3 → S4 → S6 → S4 → S5 → S8 → S8 → S8 → S9
```

只看 `{"S4": 2, "S8": 3}` 不知道是先复核还是先记录；只看路径又不好做上限判断。
所以两个都存。事故复盘时，`path` 就是"他实际怎么走的"的直接证据。

### 5.4 跨会话怎么算

现有实现用 `progress:<experiment_id>` 让 SOP 进度跨视觉会话保留（人走开 1.2 秒再回来，
实验不重做）。`run_state` 延续同一语义：新建运行时写一行，之后按"该实验进行中的 run"查找；
`session_id` 只记录最近是哪个摄像头会话碰过它，不参与定位。**会话 ≠ 实验**这条原则不变。

---

## 6. 工具接口的语义变化（核心）

| 工具 | 现在 | 提议 |
| --- | --- | --- |
| `get_sop_step("next")` | 返回**一个** next 步骤 | 返回 `current_step` + `candidates`（所有合法出边） |
| `validate_step_order` | 比较"是否等于第一个未完成步骤" | 查边："从 current_step 到目标步有没有边" + `max_visits` |
| `advance_sop_step` | 标记完成，next = 第一个未完成 | 更新 `current_step` / `path` / `visits`，返回新的 `candidates` |

`get_sop_step("next")` 的返回从"一个答案"变成"一组合法选项"：

```json
{
  "current_step": "S4",
  "candidates": [
    {"to": "S5", "when": "endpoint_clear", "resolvable": false},
    {"to": "S6", "when": "endpoint_ambiguous", "resolvable": false},
    {"to": "S7", "when": "reading_out_of_range", "resolvable": true}
  ]
}
```

`resolvable` 表示这条边能否被确定性规则直接判掉；`false` 意味着需要语义判断。

### 6.1 `validate_step_order` 变成边查找

新判定只有两步：

1. `current_step` 到请求步骤是否存在一条边；
2. 目标步骤的 `visits` 是否已经达到 `max_visits`。

旧返回里的 `already_completed` 概念在 P3 之后应当消失——图里没有"完成过就不能再来"，
只有"这条边通不通、次数超没超"。

### 6.2 "下一步"从单数变复数

这是对 prompt 影响最大的一处。以前模型看到的是"下一步是 S4"，现在看到的是
"你在 S4，可以去 S5/S6/S7，其中 S7 已经被规则判定为真"。

> **类比：从"报幕员"变成"岔路口的向导"。** 报幕员只需要念下一句台词；向导要说明有几条路、
> 每条路通向哪里，再把选择权交给能看懂路况的人。

---

## 7. 决策分层（三类条件，谁来判断）

图只提供"可选边"，不提供"选哪条"。选哪条按条件类型分工：

| 条件标签 | 类型 | 谁判断 | 依据 |
| --- | --- | --- | --- |
| `reading_out_of_range` | 确定性 | 代码 | 当前读数与 `events.limits` 比较 |
| `rinse_count_lt_3` / `rinse_count_gte_3` | 确定性 | 代码 | `visits["S8"]` 与常量比较 |
| `endpoint_clear` | 语义 | 模型 | 最近 N 帧的读数斜率 + 颜色比例趋势 |
| `endpoint_ambiguous` | 语义 | 模型 | 同上，处于边界情况 |
| `review_done` | 事件驱动 | 代码 | 是否已有复核完成事件 |

求值器的形状很简单：能判就返回 `True/False`，判不了就返回 `None`，表示"问模型"。

```python
class ConditionEvaluator:
    def evaluate(self, label: str, ctx: RunContext) -> bool | None:
        if label == "reading_out_of_range":
            return ctx.reading is not None and not ctx.limits.contains(ctx.reading)
        if label == "rinse_count_gte_3":
            return ctx.visits.get("S8", 0) >= 3
        if label in {"endpoint_clear", "endpoint_ambiguous"}:
            return None          # 语义条件，交给模型
        return None              # 未登记的条件一律不擅自判
```

### 7.1 Agent 回合的顺序

1. 图给出 `candidates`（合法出边集合）；
2. `ConditionEvaluator` 先判能判的，**异常类条件优先级最高**；
3. 只剩未判定的语义边交给模型；
4. 模型选完之后，仍然要过 `validate_step_order`——它只能选图里的边。

**模型永远不能离开图。** 图是护栏，模型是在护栏内做选择的人；没有"模型觉得该去 S9 就去 S9"这回事。

### 7.2 规则优先于模型

如果 `reading_out_of_range` 成立，就应走 S7，即使模型说"终点清晰"。

这不是不信任模型，而是优先级设计：读数超限是**不可协商的安全事实**，语义判断只在安全边界内有效。
实现上，异常命中时 S4 的其他出边在本次决策中不可选；模型若仍请求 S5，
`validate_step_order` 返回 `allowed=False`，reason 记为 `priority_rule: reading_out_of_range`，
并把这次覆盖写进 `agent_steps`，方便事后解释"为什么没听模型的"。

> **类比：飞行员和自动驾驶。** 自动驾驶可以选航线，但"发动机过热"告警一响，
> 就必须先执行检查单，不能因为算法觉得"前方天气不错"而忽略。

---

## 8. 图的来源：显式标注 vs 文字提取

### 8.1 默认来源是显式标注

**SOP 的图由 SOP 自己声明**，写进 YAML，放在 git 里：可评审、可 diff、可签名。
运行时只读这份已经确认的 YAML，**绝不调用模型来决定图长什么样**。

### 8.2 文字提取只用于离线起草

有些 SOP 只有一段自然语言。可以用模型离线抽一版**草稿**，但草稿必须：

- 每条边带 `source` 标签；
- 每条边引用原文句子（`cite`）；
- 由人确认或修改后，才允许进入运行时。

| `source` | 含义 |
| --- | --- |
| `sop_text` | 原文直接支持 |
| `inferred` | 由原文两句合并推理得出 |
| `implicit` | 原文没写，但属于通用安全/物理约束 |
| `inferred_video` | 从示范视频的动作序列推断 |

```yaml
    transitions:
      - to: S5
        when: endpoint_clear
        source: sop_text
        cite: "读数稳定且颜色不再变化时判定终点"
      - to: S6
        when: endpoint_ambiguous
        source: inferred
        cite: "颜色变化时应复核指示剂"
      - to: S7
        when: reading_out_of_range
        source: implicit
        cite: "（原文未写，按 events.limits 通用安全规则补充）"
```

### 8.3 规则：文本没写就不猜

宁可少一条边，也不要多一条猜出来的边。

| 错误 | 后果 | 发现难度 |
| --- | --- | --- |
| 漏一条边 | `validate_step_order` 拒绝，操作者立刻卡住 | **低**，当场暴露、当天修 |
| 猜错一条边 | 错误动作被"合法"放行 | **高**，可能跑几百次都不报错 |

漏边是显性失败，猜错是隐性放行。两种错误的代价不对称，所以默认选择保守：
**没有原文或明确规范支持的边，不写进图。**

---

## 9. 迁移路径（4 步，每步可独立测试）

改造不能一次推倒重来。分成四步，每一步都能单独合并、单独验证：

| 阶段 | 改什么 | 行为差异 | 风险 |
| --- | --- | --- | --- |
| **P1** | `SOPStep.transitions` + 解析；未声明时自动补 `{to: next}` | 现有线性 YAML 完全不变 | 极低 |
| **P2** | 新增 `run_state` 表；`advance_sop_step` 双写 | 仍读旧状态，只多写一份轨迹 | 双写不一致 |
| **P3** | `get_sop_step` / `validate_step_order` 改读 `run_state.current_step` | 返回从"一个步骤"变为"current + candidates" | 工具返回值需兼容 |
| **P4** | 加 `ConditionEvaluator` + 分支版 `titration.yaml` | 第一次真正出现分支，Agent 开始做选择 | 语义判断质量 |

### 9.1 P1 的关键：隐式链

`_sop_from_dict` 解析时，如果某个步骤**没有声明** `transitions`，就按列表顺序自动补：

```text
S1 → S2 → S3 → S4 → S5        （每一步补一条无条件边）
```

这让现有的 `data/sop/titration.yaml` 和 `spectrophotometry.yaml` **一行不改**继续工作。
**隐式链是让迁移非破坏的那块桥板**：先让数据结构支持图，再逐步把真正的分支显式写出来。

需要提醒的是，隐式链只是兼容手段，不是目标形态：P4 之后新写的 SOP 应显式声明；
一个文件里"部分步骤显式、部分步骤隐式"虽然能解析，但容易补出意料之外的边，
解析器应当给出 warning。

### 9.2 各阶段的验收方式

- P1：跑现有线性 SOP 测试，`allowed` 序列与改造前逐项一致；
- P2：对比 `step_state` 与 `run_state.path`，确认双写一致；
- P3：用同一批事件回放，确认 `current_step` 推进与旧的"第一个未完成"一致；
- P4：只在新分支 SOP 上启用，用测试用例覆盖三条出边、回退与自环。

---

## 10. 验证清单

| 测试 | 输入 | 期望 |
| --- | --- | --- |
| 线性兼容 | 现有 `titration.yaml`，依次 S1–S5 | 与旧版结果一致，全部 `allowed=True` |
| 分支可达 | `current_step=S4`，分别请求 S5/S6/S7 | 三条都是 `allowed=True` |
| 越界拒绝 | `current_step=S4`，请求 S9 | `allowed=False`，并列出合法候选 |
| 循环上限 | S8 已访问 `max_visits` 次后再次请求 S8 | `allowed=False`，reason 指向 `max_visits` |
| 自环计数 | S8 连续自环 | `visits["S8"]` 每次 +1，`path` 每次都留痕 |
| 路径审计 | 走一次"分支 + 回退 + 自环" | `path` 与人工记录逐项一致 |
| 图外选择 | `current_step=S4`，模型选择 S9 | `validate_step_order` 拒绝，模型不能越图 |
| 规则优先 | 读数超限，同时模型称 `endpoint_clear` | 强制 S7；若模型请求 S5 则拒绝并记录覆盖原因 |

最后两条是这份设计的安全底线：**图约束模型，规则约束图内的选择。**

---

## 11. 明确不做

本节同样是提议的一部分——先说清楚不做什么，避免设计无限膨胀。

| 不做 | 为什么 |
| --- | --- |
| 不引入 BPMN / 工作流引擎 | 200 步以内的实验 SOP，邻接表 + 条件标签足够；上引擎是杀鸡用牛刀，还引入新部署依赖 |
| 不做可视化编辑器 | 手写 YAML + `labscribe sop graph <id>` 打印文本图，已经够评审和排错 |
| 不把条件写成可执行表达式 | `when: "reading > 14"` 会把业务逻辑散进数据文件，且无法交给模型判断 |
| 不在运行时用模型生成图 | 图必须可评审、可 diff、可签名；运行时只消费已确认的 YAML |

关于 `labscribe sop graph <id>`：它同样**尚未实现**，设计上只是把邻接表按文本缩进打印出来，
方便在评审时快速看出"哪些步骤是死胡同、哪些条件没有出边"。

> **类比：不用为了画一条 8 步的滴定流程去学整套 BPMN。** 一张手绘线路图能解决的问题，
> 不需要引入一个需要专门培训的建模工具。

---

## 12. 这一步对 Agent 价值的意义

改造之前，Agent 在线性 SOP 里的工作是"按顺序点名"：知道下一步是 S4，然后请人确认 S4。
模型的语言能力没有参与任何真正的判断。

改造之后，在 S4 这个岔路口，模型终于有实事可做：

- 输入：最近约 2 秒的读数斜率、颜色比例趋势、当前步骤的期望范围；
- 判断：`endpoint_clear` 还是 `endpoint_ambiguous`；
- 输出：选择 + 理由（写进 `agent_steps`，可回放、可审计）。

而图负责另一件事：**判断这个选择是否合法**。模型可以选错，但不能走出图。

这正好对应 JD 里那句「融合视觉与 Agent 能力，将视觉识别结果转化为可追溯的结构化信息，
支持实验状态判断」：

| JD 要求 | 在这个设计里的落点 |
| --- | --- |
| 融合视觉与 Agent | 视觉给出读数/颜色趋势，Agent 在 S4 做语义判断 |
| 转化为结构化信息 | 判断结果落成一条带 `when` 标签的边，而不是一段自由文本 |
| 可追溯 | `path` + `visits` + `agent_steps` 三层证据 |
| 支持实验状态判断 | `current_step` 显式存储，分支和回退都有据可查 |

> **一句话总结：** 以前模型只能念"下一步"，现在它能在岔路口说明"为什么走这条"；
> 而图保证它无论怎么选，都走在可审计的轨道上。
