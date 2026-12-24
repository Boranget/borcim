# Borcim — 遥控器气泡输入法

只用 5 个键（↑ ↓ ← → + Enter）在电视上输入中英文。

核心想法：**把下一次操作当成概率问题**。字母、RIME 候选、联想词、补全短语、
功能键都是「动作」，各有概率；布局把高概率动作放到焦点附近，把低概率动作
留在原地，于是大多数时候按 0～2 次方向键就能完成下一步。

> 目前是 PC 原型：Python 后端直接调 librime，浏览器前端渲染 8×5 气泡网格。
> 下一阶段是 Android TV 端。

## 产品原则

1. **只有五个键。** 任何操作都必须能通过方向键加 Enter 完成，不能出现只有
   鼠标或触屏才能到达的功能。遥控器/键盘有数字键时，数字键只是气泡的别名快捷键，
   完整路径仍在网格里。
2. **只有一张 40 格的网格。** 字母、候选、联想、补全、功能键、标点竞争同样的
   40 个格子。没有额外的候选条，也没有第二套焦点系统。
3. **焦点是「最可能的下一步」。** 最高权重动作进焦点格，概率最高的四个动作
   优先占焦点四邻域；其余动作按全局最优分配。
4. **可以连续按的键留在原地。** 退格、展开按一次后停在焦点格，再按 Enter 还是
   同一个动作；按方向键就解除。
5. **固定布局只有两个例外。** 数字和算术符号固定在电话键盘格；九键的 8 个字母组
   键只用软位置先验（权重为组内字母概率之和），不占硬格子。
6. **展开是为了浏览，不是为了藏键。** 环视图保证字母层 26 个字母（九键的 8 个
   字母组）都在；展开后显示更多候选，可以暂时挤掉低权重键，`收起` 一定回到环。

## 现在能做什么

- 五键完成全流程：移动焦点、打拼音、选候选、选联想、接受补全、切层、退格、
  换行、中英切换、切换 26 键 / 九键。
- **九键（T9）输入，中英文共用一套框架**：字母层可切到电话键盘的 8 个字母组
  （`abc/def/ghi/jkl/mno/pqrs/tuv/wxyz`，格子下方标数字 2–9）。按一次组键发送
  一个不可解释的数字码，由后端解歧义：中文 `64426 → 你好`、`9426 → 小/现/效`，
  英文 `9434 → wifi`、`4663 → good/home/gone`（结合前一词语料重排）。
  `fn:keypad` 在 26 键与九键间切换；有 preedit 时先提交再切换并回到环视图。
  26 键仍保留全部字母，两种布局随时可切。
- **九键数字键直输（可选加速）**：遥控器或 PC 键盘的数字键在九键字母层直接
  触发对应气泡——`2–9` = `abc/def/…/wxyz`，`0` = 空格，`1` = 符号层；
  数字层 `0–9` 直输对应数字。气泡右上角的数字角标和底栏提示标出物理键与
  气泡的对应关系；五键方向键 + Enter 路径完全保留。映射只在当前投影里存在
  的动作上生效（全页浏览时数字键不回退到隐藏动作）。
- **退格气泡随误选恢复靠近，但不抢焦点**：有 preedit 或光标前已有已提交文字时，
  `fn:backspace` 权重提升并进入焦点四邻域，同时 `focus = FORBID`，Enter 仍然
  落在候选/联想/字母上；空输入或光标在句首时回到字母层 home。误选候选后只需
  一次方向键 + Enter 就能退回，不用跨网格找退格。
- **候选先验与上下文重排，生僻字降权但不丢**：RIME 候选按语言数据先验稳定重排：
  GB2312 一级常用字和常用词在前，二级字其次，含 GB2312 外异体/生僻字的候选
  （`妳`、`暱`、`伱`）排到本页末尾，仍可通过展开/翻页选中。无上下文时单字保持
  RIME 预设词频顺序，多字词按词频先验重排；光标前有中文时，26 键和九键共用字符级
  n-gram 上下文模型（前 1–2 字预测下一字/词）重排同带候选。选中显示气泡时用映射
  索引找到 RIME 原始候选，提交的文字始终和气泡标签一致。
- **英文输入**：打字母时给出单词候选（`wi` → `wifi`、`hd` → `hdmi`、`ap` →
  `app`），空格或 Enter 上屏；上屏后按 TV 语料联想下一词（`turn` → `on` /
  `off`，`hello` → `there` / `everyone`），并自动处理词间空格和句首/全大写。
  常见拼写错误会纠错（`recieve` → `receive`、`teh` → `the`），纠错词与正常
  候选在同一个 40 格网格里竞争。九键英文按单词数字码检索词库，同码词按
  wordfreq + TV 权重和前一英文词的 bigram 排序。
- **上下文补全**：根据光标前的整句内容推荐短语尾巴（「我想看」→「电影」），
  接受后整段插入，并记入本机历史。
- **本地小模型补全**：停顿后 Qwen2.5-0.5B 在后台猜一个接下来的短语；结果异步
  返回，上下文已经变化就丢弃。AI 气泡不占焦点格和环，误猜不会改变 Enter 的含义。
- **可重复功能键**：退格、展开连续按。
- RIME 简体拼音（`luna_pinyin_simp`）+ `predict.db` 联想 + octagram 语言模型。
- 候选带真实词频：jieba 常用词 + 搜狗细胞词库，`yiyuan`→医院、
  `bilibili`→哔哩哔哩。
- 8 列 × 5 行 = 40 格；字母 / 数字 / 符号三层。
- 候选渐进展开：焦点周围 4 个 → 10 → 16 → 22 → 全页 37 个 + 上一页/下一页；
  全页是浏览模式，`收起` 就在焦点格，Enter 直接退出。
- 字号按格子尺寸自动计算，长候选折行而不是缩成小字。
- WebSocket 实时协议，点击按动作 id 生效；PC 鼠标只用于调试。
- 每次上屏记录方向键次数到 `proto/metrics.jsonl`。

## 快速开始

需要 Python 3.12、Node 18+，以及仓库里的 `rime/` 运行时。

```powershell
pip install onnxruntime tokenizers

# 1. 生成实验用 user 目录（不会碰 rime/user）
python proto/adapters/setup_user_proto.py

# 2. 跑测试
python -X utf8 -m pytest proto/tests -q

# 3. 构建前端并启动
cd proto/frontend; npm install; npm run build; cd ../..
python proto/server.py
# 打开 http://127.0.0.1:8000
```

英文词频和联想数据已随仓库提供；修改 `proto/tools/corpus/english_phrases.txt`
或 TV 高频词权重后重新生成：

```powershell
python proto/tools/build_english.py
```

前端开发模式：

```powershell
cd proto/frontend
npm run dev        # http://127.0.0.1:5173，/ws 代理到 8000
```

RIME bridge 冒烟测试：

```powershell
python proto/adapters/rime_bridge.py nihao --select 0
```

可选的小模型补全需要 `onnxruntime`、`tokenizers` 和
`models/qwen2.5-0.5b/onnx/model_q4f16.onnx`（约 483 MB，git 忽略）。没有模型时
服务照常启动，只是没有「AI」气泡；`BORCIM_LLM=0` 或 `?llm=0` 可强制关闭。

## 五键操作

| 输入 | 行为 |
| --- | --- |
| ↑ ↓ ← → | 移动焦点 |
| Enter | 确认焦点下的气泡 |
| 点击气泡 | 等价于确认该动作（仅 PC 调试） |
| 数字键 2–9 / 0 / 1 | 九键字母层直输字母组 / 空格 / 符号（有数字键的设备可选） |
| 数字键 0–9 | 数字层直输对应数字 |
| PC 键盘 Backspace / Esc / Space | 调试快捷键，电视上没有 |

打字时焦点通常停在最高概率动作上：可能是候选、字母或功能键。功能键的位置用
软先验和稳定项控制；数字层是唯一的硬布局。方向键移动焦点不会改变文字，也不会
移动气泡——只有 Enter、点击、切层这类真正改变内容的操作才会重新排布。

## 架构

重写后的代码只有一层领域核心，外面接端口与适配器；没有兼容层、双协议或旧
运行时并存。

```
proto/core/        纯领域：文本、状态、层、布局、投影、状态转移
proto/ports/       外部能力接口：composition / suggestion / scoring
proto/adapters/    RIME、短语库、拼音/上下文模型、Qwen、用户目录安装
proto/app/         会话编排、启动装配、线上快照
proto/server.py    FastAPI + WebSocket 入口
proto/frontend/    TypeScript 前端
```

### 一次按键的完整事务

`Session.dispatch(command)` 是唯一会改变状态的入口：

1. 先记住命令开始前的文本；命令结束后只有正文真的变化才递增上下文 token，
   使旧上下文的异步结果过期。纯方向键、展开、全页这类只改视图的命令不会
   丢掉正在等待的补全；
2. 调用纯函数 `reduce(state, facts, projection, command)`，得到新状态和**有序**
   的效果列表；
3. 按顺序执行效果（提交、取消、选择候选、插入文字、删除、翻页、学习）；
4. 从当前模式的后端和补全管线重新收集 `Facts`；
5. 调用一次纯函数 `project(state, facts, config)` 生成 40 格，并记住落点用于
   下一次布局稳定。

中英文各是一组 `ModeServices(backend, scoring, provider)`，在装配时一次注入。
执行效果时使用**命令开始时**那一组服务，所以从中文切到英文时，旧 preedit 仍然
由中文后端提交，不会串到英文后端；下一次收集 Facts 才切到英文服务。

**方向键是唯一的例外**：它只移动光标，不重新布局。`State.anchor` 记住上一次真正
按键时布局锚定的格子；方向键不改 anchor，所以 `project` 的输入不变、40 格原样
输出，气泡不会在光标底下跳走。等用户按 Enter / 点气泡 / 切层时，anchor 才回到
新的焦点，重新按概率排布。

```
State  = TextBuffer + Mode + Layer + Keypad + View + anchor + token + placed
```

领域核心不知道 RIME、不知道文件、不启动线程。`reduce` 也不直接调后端；它只
声明「先提交 preedit，再插入标点」这样的顺序，由 `Session` 执行。这样「用户看到
的」和「Enter 真正执行的」永远是同一版世界。

### 状态与投影

```text
Facts  = composition + letters + suggestions + boosts
Projection = 40 个 Action + focus + placed
```

- `TextBuffer` 是正文的唯一真相；光标前后的切片只从这里取。
- `State` 只保存用户选择：文本、中英、层、键盘布局（`Keypad.FULL` / `Keypad.T9`）、
  大小写、环/全页。40 格不是状态，每次按键都重新投影。
- 布局数据按 `(Layer, Keypad)` 存取；`KeyDef` 分开描述不可解释的输入码 `code`、
  显示标签 `label`、组内成员 `members` 与提示 `hint`。26 键每个键一个字母，
  九键每个组键一组字母；`project` 只把组成员权重相加，核心不判断码的语义。
- `ActionKind.KEY` + `KeyCode(code)` 取代了旧的字母专用载荷；`Press("key", code,
  shifted=...)` 把大小写意图和码分开传给后端。`fn:keypad` 是普通功能动作：
  `reduce` 先排 `Commit()` 再切换布局并把视图重置为对应 keypad 的环。
- `Config.reveal_steps` 和 `ring_k` 按 `Keypad` 分开校验与读取（26 键
  4/10/16/22，九键 10/16/20）；`State.anchor` 是布局中心，`State.focus` 是可见
  光标。两者分开，方向键才能「只移光标不动气泡」；普通按键把 anchor 归零，下一帧
  就以焦点为中心。
- `State.placed` 是投影派生字段。布局稳定需要上一次落点，把它留在状态里，
  `project` 才能保持纯函数。`project` 会反复套用稳定项直到落点收敛，保证用户
  看到的网格已经是自己的不动点，下一次按键不会莫名其妙地抖动。
- `Ring` 有展开步数和焦点；`FullPage` 记住进入前的环，收起时原样返回。
- 句子边界只有一处定义（`core/text.py`）：终止符、逗号/冒号等从句标记、可学习
  句子都从同一组常量推导。

### 效果与命令

命令是封闭集合：

- `Key(name)`：方向键、Enter、Backspace、Space、Esc，以及物理数字键 `0`–`9`
  （按当前层/键盘布局解析为快捷键）；
- `Click(action_id)`：按动作 id 点击，重新布局后不会点到别的气泡；
- `SetContext(text, cursor)`：外部输入法把全文和光标喂进来；
- `AiResult(token, items)`：异步补全结果，token 过期就丢弃。

效果也是封闭集合：`Press / Commit / Cancel / Select / Insert / Delete / Page /
Learn`。只有 `Session` 执行效果，适配器没有机会偷偷修改状态。

### 线上协议

WebSocket 只有两种消息：

```json
{"type": "state", "cells": [...], "focus": 20, "committed": "", "cursor": 0,
 "preedit": "", "mode": "chinese", "layer": "letters", "keypad": "full",
 "shift": false, "reveal": 4, "fullpage": false,
 "counts": {"candidates": 0, "predictions": 0, "completions": 0},
 "event": null}
```

```json
{"type": "error", "message": "unknown message: ..."}
```

客户端发送 `{"type":"key","key":"enter"}`、`{"type":"key","key":"2"}`（物理数字键）、
`{"type":"click","action":"letter:n"}` 或 `{"type":"text","text":"...","cursor":2}`。
数字键不需要独立消息类型：服务端照常送 `Key("2")`，由核心按当前层决定它表示
九键字母组、空格/符号还是数字层直输。快照带 `type`，前端不会把错误当成
状态更新；点击只带动作 id，不带格号。坏帧（非法 JSON、非对象、字段类型不对）
只回一条 `error`，会话和连接继续可用。状态更新在发送队列里只保留最新一份，
错误则按顺序单独保留，慢客户端或连续发送时两者不会互相吞掉。

## 布局规则

`core/layout.py` 把动作分配给 40 个格子，分四阶段：

1. **硬格子**：数字层键和固定功能键先占自己的格；
2. **锚点**：`REQUIRE` 动作优先，否则最高权重且非 `FORBID` 的动作；固定键已经在
   锚点格时保持不动；
3. **环**：锚点四邻域优先给最高权重且允许进环的动作，`REQUIRE` 先排；
4. **其余**：用匈牙利算法（最短路增广）求全局最小成本。

成本函数里用到的 `focus` 是 `State.anchor`（布局中心），不是可见光标；纯方向移动
不改变 anchor，因此不会触发重排。

成本函数：

```text
cost(action, cell) =
    w_prox  * weight * distance(cell, focus)
  + w_stab  * keep * (1 - weight)^3 * distance(cell, old_cell)
  + w_prior * distance(cell, home)
```

- 字母、数字、符号的 `keep = 0`，本来就该按概率重排；
- 功能键、候选、联想、补全的 `keep = 1`，尽量待在原处；
- AI 补全 `focus = FORBID`、`ring = FORBID`；
- 句首补全 `focus = FORBID`，不会在空输入框里抢 Enter；
- 平局用极小的确定性扰动打破，同样输入必得同样布局。

`Placement` 把旧版的 `fixed / pin / near / ring_ok / prior` 五个布尔量收成一个
明确策略：硬格子 `cell`、焦点规则 `focus`、环规则 `ring`、软家 `home`、稳定权重
`keep`。

### 退格气泡位置

`fn:backspace` 始终带 `focus = FORBID`，所以它不会靠高权重抢走 Enter；它只通过
`ring` 规则和 `weight` 争取焦点邻格：

- 有 preedit：权重 `0.16`，`ring = REQUIRE`，删除继续输入或误打的拼音只需一格；
- 字母层光标前有已提交文字（`cursor > 0`）：权重 `0.16`，`ring = REQUIRE`，
  误选候选、联想或补全后退格就在焦点旁边；
- 字母层空输入或光标在句首：权重 `0.04`，`ring = ALLOW`，留在原 home
  `(0, 7)`，不会把无用动作吸到焦点周围；
- 数字层保持硬固定 `(1, 1)`，符号层保留 home `(0, 7)` 和 `ring = REQUIRE`，
  不改变固定语义；`focus = FORBID` 同样保证 Enter 不会落在退格上。

权重只是软先验：如果候选、联想或字母概率更高，焦点仍属于它们；同一输入序列
布局仍是确定性的。

### 三层预算

| 层 | 键 | 功能键 | 合计 |
| --- | --- | --- | --- |
| 字母（26 键） | 26 字母 + 7 个可选标点 | 至多 11 个定义，按上下文出现 | 40 |
| 字母（九键） | 8 个字母组键（2–9）+ 7 个可选标点 | 同上 | 40 |
| 数字 | 26 个固定键（电话键盘 + 算术） | 5 个固定功能键 | 31（余 9 格空） |
| 符号 | 33 个符号 | 5 个固定功能键 | 38（余 2 格空） |

- 九键组键显示组标签（如 `abc`）并用 `hint` 标出电话数字；`fn:space` / `fn:symbols`
  在九键字母层的 `hint` 分别是 `0` / `1`。前端把纯数字 `hint` 渲染成角标，
  并在底栏按当前层提示 `2–9 字母组 · 0 空格 · 1 符号` 或 `0–9 直输数字`；
  `fn:keypad` 显示 `九键` / `26` 和提示 `键盘`，焦点停或不抢位置都由同一套软权重决定。
- 符号层保留 33 个符号 + 5 个功能键 = 38，所有符号都能到达（余 2 格空）；旧版用
  魔数 26 导致 `| \ < > ~ ^ \`` 被静默丢掉的问题不再存在。
- 数字层和符号层只保留当前层真正需要的功能键（退格、空格、换行、返回字母以及
  数字/符号互切）；`中英` 和 `大小写` 只在字母层出现。它们在非字母层不改变当前
  网格行为，还会让数字层同时出现两个 `abc`（`大小写` 与 `字母`）、多了无用的
  焦点候选；切到字母层再切换模式/大小写的按键数不变，因此移除更清爽。
- 数字层 `fix_functions = true`，切过去焦点直接落在 5，按数字整张网格不移动。
- 字母层 26 键 `min_visible = 26`、九键 `min_visible = 8`：环视图一定保留全部
  字母/组键。展开视图允许候选挤掉低权重键，`收起` 恢复。
- 前端状态栏同时显示当前布局（`26键` / `九键`），只做展示，不参与核心决策。

## RIME 与数据

- `adapters/rime.py` 把 ctypes bridge 包成 `CompositionBackend`：领域只问
  「当前 composition 是什么」，不问 keysym 或菜单页。
- `adapters/scoring.py` 提供字母权重和候选上下文加权：拼音内部用音节前缀模型，
  preedit 为空时用上下文模型 + 词首分布。
- `adapters/candidate_context.py` 读取 `proto/data/candidate_context.json.gz`：
  字符 unigram、前 1 字/前 2 字条件分布、句首分布和本地词典词转移表 `lex`，
  在中文上下文可用时对同带候选重排，无上下文（空串、空白、标点/换行结尾）不启用。
  `RimeBackend` 把 `before` 传给 `rank_candidates`，26 键与九键共用同一套排序；
  `CandidateContext.shared()` 进程级缓存模型，支持 `BORCIM_CANDIDATE_CONTEXT=0`
  关闭和 `BORCIM_CANDIDATE_CONTEXT_MODEL` 指定模型路径（`bootstrap.py` 和评测
  工具都走这个入口）。
- `adapters/pinyin_model.py` 同时从 `luna_pinyin.dict.yaml` 和
  `proto/data/vocab.json.gz` 的前 6 万高频词学习字母转移，并把「音节内继续写」
  与「开始下一个音节」分开计数：打 `zhe` 时既保留 `n`（zhen），也给 `g/y/x`
  （这个 / 这样 / 这些）权重（跨音节跟随占 35%，在逐字选候选与整词连续输入之间
  取平衡）；`zhong` 这种不能再延长的音节直接按下一音节首字母排序，`g`（中国）在前列，
  而不是被英文默认频率压到很后面。
- `adapters/suggestions.py` 把短语库和本机历史变成 `SuggestionProvider`；英文模式
  使用返回空结果的 `NullSuggestions`，不显示中文短语/历史补全。
- `adapters/english.py` 实现英文的 `CompositionBackend`、`ScoringModel` 和只读
  `EnglishLexicon`；`app/bootstrap.py` 加载一份共享词库，每个会话只新建一个
  轻量的 `EnglishBackend`。
- `proto/tools/build_english.py` 生成 `proto/data/english.json.gz`：`wordfreq`
  前 3 万词 + TV/设备高频词加分（`wifi` / `hdmi` / `app` / `tv` / `youtube` 等），
  bigram 从 `proto/tools/corpus/english_phrases.txt` 的 TV/日常短语统计。
- `adapters/ai.py` 把 Qwen 的后台结果映射回请求时的 token。
- `proto/adapters/setup_user_proto.py` 启动时把词库展开到
  `rime/user_proto/`；`rime/user` 保持原样。

### 英文输入

英文没有走 RIME，而是复用同一套核心和端口：

- 打字时 `Press("key", ch, shifted=...)` 交给 `EnglishBackend` 形成 preedit，候选来自前缀
  匹配 + 一级 Damerau-Levenshtein 纠错（含相邻字母对调）+ 未收录时保留原样输入；
  精确输入词带一个小加成，所以 `hi` / `tv` 能压过更长的前缀词，而 TV 高频词
  `wifi` / `hdmi` / `app` 仍能在短前缀时排第一。九键时后端看到的是数字
  preedit（如 `9434`），按词库的 T9 数字码索引给出同码候选（`wifi`），按
  wordfreq + TV 权重 + 前一英文词 bigram 排序；无候选时提交丢弃 preedit。
- 没有 preedit 时，`EnglishBackend` 根据光标前最后一个英文单词给出下一词联想；
  联想就是普通的 `Composition.predictions`，经 `project` 变成 `ASSOCIATION`
  气泡，和中文联想共享同一套 40 格布局。句首或句末标点后的联想首字母自动大写。
- 空格键在 preedit 非空时提交单词并补一个空格；Enter / 点击候选提交单词；切层、
  切模式或切键盘布局也会把 preedit 交给当前后端提交。提交时 `EnglishBackend`
  自动在英文单词和英文标点后加空格，在中文、空白或光标位于行首时不加空格。
- 字母概率：有 preedit 时用词库前缀的下一字母分布（词尾概率压低头字母权重）；
  数字 preedit 用 `t9_next_letters` 的近似下一字母分布；空闲时用词库首字母分布，
  并按下一词联想的首字母加权。
- 大小写：Shift 只改变字母的输入大小写，不会把中文输入变成大写；全大写输入保留
  全大写，首字母大写对候选和纠错结果同步生效。九键下 `Press` 带 `shifted`
  时，后端为对应字母位记录大小写意图。

### 中文九键

中文九键不另开 RIME session：`proto/config/luna_pinyin_simp.custom.yaml` 在
`speller/alphabet` 追加 `9876543210`，并在 `speller/algebra` 完整重述 stock
规则后追加九键派生规则（`derive/[abc]/2/` … `derive/[wxyz]/9/`）。同一个
`RimeBackend` / `ModeServices` 同时接受 26 键字母和九键数字，`press("key", code)`
把字母或数字 keysym 直接交给 RIME：

- 26 键与九键共享同一个 RIME session，切布局不需要重建会话；
- 中文九键候选由 RIME 按数字码解歧义（`64426 → 你好`），联想、预编辑格式
  （`64 426`）、退格、取消和翻页都复用同一条 RIME 路径；
- `PinyinScoring` 为九键数字 preedit 做确定性的近似音节解码（`64 426 → migao`
  一类字符串）后查询字母转移模型，只用于字母组键的软位置权重，不改变候选；
- 词库条目本身也通过 RIME 的数字派生规则自动获得数字码（如
  `哔哩哔哩 → 24542454`），不需要单独维护九键词表。

### 候选先验与生僻字

生僻字混入九键/拼音候选有两层原因，必须分开处理：

1. **共享实验 userdb 被测试污染。** 原型保留
   `rime/user_proto/luna_pinyin.userdb` 作为 RIME 学习词典，
   `setup_user_proto(force=False)` 会复用它；旧测试固定选择 `ni` 的第 11 个候选
   （索引 10），每次运行都让 RIME 把当时那个低频候选（`暱`、`伱` 等）往前推，
   形成“越选越前”的循环。评测和早期用户视角尝试也写进了同一个 userdb，所以看到的
   候选顺序会漂移。现在测试、评测和用户视角工具统一用 `isolated_user_proto()`：
   先准备一份 `rime/user_proto`，再复制到临时目录并排除 `*.userdb`，结束后删除；
   `eval_user_view.py` 更是每个场景独立一份隔离目录并使用无持久历史的短语库，共享
   目录和真实用户学习保持干净，RIME 的学习功能也不用关闭。
2. **洁净 RIME 的原始排序本身仍含低频/异体字。** 排除 userdb 后，`ni` 的原始
   候选仍含 `妳`、`暱`、`伱`、`祢`，`nihao` 的原始首位是 `妳好` 而不是
   `你好`。单字条目几乎没有显式权重，`use_preset_vocabulary` 提供的
   `essay.txt` 预设词频只覆盖一部分排序信号（`伱=807`、`暱=842`、`祢=0`），
   仅靠 RIME 权重无法消除低频字混排。

处理放在适配器，不往 `core` 塞语言数据或过滤逻辑：

- `adapters/candidate_ranking.py` 读取构建期数据
  `proto/data/candidate_prior.json.gz`（6763 个 GB2312 一级/二级汉字 + 5 万个
  常用词，约 306 KiB；由 `proto/tools/build_candidate_prior.py` 从 `wordfreq`
  生成；运行时不依赖 `wordfreq` 或 RIME 词典）。
- 重排是**稳定置换而非过滤**，保持原 RIME 候选相对顺序处理平局：分三带——
  一级常用字和已知常用词在前，二级字和含二级字的未知词其次，含 GB2312 外
  汉字（`妳`、`暱`、`伱` 等）的候选置后；带内仍先按 RIME 的词长分组，
  多字词按先验分排序，单字保留 RIME 原始顺序，避免把不常用但同音的常用字
  打乱。
- `adapters/candidate_context.py` 另加载字符级上下文模型
  `proto/data/candidate_context.json.gz`（约 7.1 MiB / 7,312 KiB：5,370 个单字、
  5,325 个前一字行、129,408 个前两字 trigram 行，以及 5,601 行 / 282,904 条
  本地词转移；由 `proto/tools/build_candidate_context.py` 从 LCCC 训练语料的
  200 万行构建）。模型统计 `candidate_prior.json.gz` 中的常用字并额外纳入
  `〇`，按 top-K 裁剪 uni/bi 行。单字按 `log P(字 | 前一/前两字)` 排序，多字词按
  `log P(词 | 前文) + 0.5 × 静态词频先验` 排序；行内未出现的候选按全局字符分布
  平滑回退，避免裁剪行把生僻候选判死。在此基础上叠加三条通用规则，均不读取
  评测语料：
  - 本地词典词转移：构建期从随仓库发布的 `vocab.json.gz`、`candidate_prior.json.gz`
    和 `phrases.json` 汇总相邻字转移表 `lex`；单字候选接上已知词时加
    `1.5 + 0.35 × min(权重, 12)` 的小加成，帮助专名和短语里的低频字。
  - 数字/日期续写先验：前一字是数字、日期单位或「第」时，数字和单位后继加
    1.5；`〇` 接在数字后、`零` 接在「百千万亿」后额外 +8，稳定
    `二〇二六` / `一千零二` 这类写法。
  - 原排序锚定：同带同词长的单字组里，RIME 原始前 2 个候选保留 +0.5 的小锚，
    防止浅层上下文在弱证据下把原始首选压得过低。
  `〇` 也按 CJK 字符纳入上下文统计，避免日期候选被当成未知字符。模型不删候选：
  三带、词长分组、生僻字置后和 RIME 原始索引映射全部保持不变；空上下文、空白或
  句末标点/换行后直接走旧排序。当前 26 键和九键通过
  `RimeBackend.composition(before)` 共用这条路径。
- `RimeBackend` 把显示页的候选项映射回 RIME 全局菜单索引
  （`page_no * page_size + 原页内下标`）存在 `_selection`；`select`、Enter
  提交、空格提交、翻页后的候选选择和预测都以显示气泡为准，显示 `你好` 就
  提交 `你好`。历史联想/记忆联想不走这张映射。展开和全页仍然能看到并选中
  被置后的生僻候选（例如 `伱`）。

RIME 要点：

- 使用 `rime.dll` 的传统导出函数，不碰 60 字段的 `RimeApi` 结构体。
- `RimeTraits` / `RimeContext` / `RimeCommit` 的 `data_size` 是
  `sizeof(struct) - sizeof(int)`。
- `RimeGetContext` / `RimeGetCommit` 的结果必须释放。
- `menu/page_size: 37`，一页候选正好铺满全页视图剩下的 37 格。
- 联想用 `predict.db`，octagram 用 `zh-hans-t-essay-bgw.gram`，都要在
  `rime/user_proto/` 里。
- `predictor/max_iterations: 0` 才允许连续联想；设成 `1` 只会联想一步。
  词库里没有后续的词（比如“一个”后面没有条目）时，联想会自然停止。
- 包装词库 `luna_pinyin.borcim.dict.yaml` 必须带 `use_preset_vocabulary: true`。
  否则 `luna_pinyin` 里的单字权重都是 0，RIME 会按词库文件顺序排列，生僻的
  CJK 扩展字会排到“请 / 李 / 英 / 现”等常用字前面（`qing` 的“请”曾排第 66 位，
  下标 65）。
  打开后按 `essay.txt` 的预设词频定序，`qing` 前三为“情 / 请 / 清”。
- 联想只跟随 RIME 最后提交的那一段：退格已上屏文字、接受短语补全或
  `SetContext` 换文本后，只有正文仍以那段结尾才显示联想，否则收起旧联想，
  避免出现和正文对不上的气泡。后端会记住本次会话里每段已提交文字对应的
  联想：连续提交后按退格删掉最后一个词，前一段的联想会恢复而不是空白。
  误打拼音后按退格清空 preedit 时，后端会让 RIME 为同一段重新预测，联想
  不会就此消失。

## 目录

```
proto/core/
  grid.py       8×5 几何、方向、环、距离
  text.py       TextBuffer + 唯一的句子边界定义
  state.py      Mode / Keypad / Layer / Ring / FullPage / State
  actions.py    Action / 动作载荷 / Placement / Rule
  layers.py     三层数据 + 启动校验 + 标点/数字权重
  config.py     布局权重、展开步数、每层补全数量
  layout.py     四阶段布局 + 匈牙利分配 + Projection
  project.py    State + Facts + Config -> 40 格（唯一投影生产者）
  shortcuts.py  物理数字键 -> 当前投影动作 id 的唯一策略
  reduce.py     命令 -> 新状态 + 有序效果（纯函数）
proto/ports/
  composition.py  CompositionBackend / SuggestionProvider / ScoringModel
proto/adapters/
  rime.py / rime_bridge.py      RIME 后端与 ctypes 桥
  candidate_ranking.py          候选词频/字频先验重排（生僻字降权、稳定置换）
  candidate_context.py          字符级 n-gram + 本地词转移/数字先验上下文模型
  english.py                    英文词库、单词候选/纠错、下一词联想、字母评分
  scoring.py / pinyin_model.py  音节前缀 + 词首字母 + 现代词转移
  context_model.py              上 1–2 字 -> 下一个字的首字母分布
  phrase_store.py / suggestions.py  短语库 + 历史 -> Suggestion
  qwen.py / ai.py               Qwen ONNX 异步补全 + token 映射
  setup_user_proto.py           安装实验 user 目录与词库
proto/app/
  session.py    dispatch 事务、按模式注入的服务、效果执行、Facts 收集
  bootstrap.py  RIME/模型/短语库/英文词库装配 + page_size 校验
  snapshot.py   线上快照
proto/server.py FastAPI + WebSocket
proto/frontend/ 40 格渲染、五键、WebSocket 重连
proto/tests/    纯核心、适配器、真实 RIME 端到端
proto/tools/    评测、语料/词库构建、截图
proto/data/phrases.json            TV 场景短语库
proto/data/english.json.gz         英文词频 + TV 高频词 + 下一词 bigram
proto/data/context_model.json.gz   LCCC 首字母上下文模型（约 300 KB）
proto/data/candidate_context.json.gz  字符级上下文模型 + 本地词转移（约 7.1 MiB）
proto/data/candidate_prior.json.gz  候选排序先验：GB2312 汉字 + 常用词（约 306 KB）
proto/data/vocab.json.gz           搜狗细胞词库 + jieba 频次（约 3.4 MB）
proto/tools/corpus/experience.tsv  混合中英文评测语料
proto/tools/corpus/english_phrases.txt  英文下一词 bigram 语料
proto/config/                      RIME *.custom.yaml
rime/                              本地 RIME 运行时与数据（git 忽略）
models/                            本地 ONNX 模型（git 忽略）
```

## 评测工具

- `proto/tools/eval_sentences.py`：模拟用户知道目标句子，能接上的补全/联想就接受，
  否则逐字母打拼音；统计五键成本（`--baseline` 关掉短语补全）。
- `proto/tools/eval_experience.py`：在混合语料
  `proto/tools/corpus/experience.tsv` 上模拟真实五键体验，统计通过率、每字按键、
  字母/候选/联想/功能方向键分布、候选选择/补全/联想接受次数、联想命中率
  （提交后若出现联想气泡且标签能接上目标余文记命中）及每次 dispatch 延迟。
  语料含 54 条自拟 TV 遥控、聊天、专名、数字标点、中英混合和纯英文句子，以及
  `metasequoiaime/chinese-ime-lm` 的 60 句公开评测集；`--only tv:,chat:,en:` 可按
  标签筛选，`--keypad full|t9|both` 选择 26 键或九键驱动（`both` 默认，两个布局
  各用独立的短语库从相同历史起跑，并打印对比表），`--digits` 在有数字键的设备上
  用物理数字键直输九键字母组/空格/符号和数字层数字，`--json` 输出按布局分组的
  明细。每个布局都在循环内独立创建 `isolated_user_proto()` 干净 userdb 和
  `RimeBridge`，结束后独立 `finalize()` 清理，不跨布局复用 userdb，也不写
  `metrics.jsonl`、不加载 LLM；`test_eval_experience.py::LayoutIsolationTest`
  回归这条约束。设置 `BORCIM_CANDIDATE_CONTEXT=0` 可关闭上下文候选重排做对照，
  `BORCIM_CANDIDATE_CONTEXT_MODEL` 可指定模型文件。当前
  114/114 全通过：默认五键路径 26 键 6274 键（7.22 键/字）、九键 6960 键
  （8.01 键/字，含方向键与 Enter）；九键每条按一次 `fn:keypad` 切换，中英文
  数字码由各自后端解歧义。26 键 / 九键对照：候选选择 661 / 644 次，联想命中
  84/400（21.0%）/ 91/387（23.5%），接受联想 94 / 100 次（九键默认环 10 格会
  露出更多联想气泡），默认路径进程内 dispatch 延迟中位 12.3 / 11.3 ms、p95
  35.0 / 52.0 ms（延迟随机器负载波动）。
  开启 `--digits` 后同样 114/114：26 键 6266 键（7.21 键/字，数字层 5 次物理
  数字直输），九键 3598 键（4.14 键/字，1954 次数字键直输，方向键 816 次：
  候选 540、联想 144、其他 132，字母方向键为 0），比当前默认九键 6960 键少
  3362 键。相对关闭上下文模型的同路径基线（`BORCIM_CANDIDATE_CONTEXT=0`：
  26 键 7191 键、九键 4602 键，方向键 4110 / 1676，候选方向键 812 / 1344），
  上下文重排把 26 键降到 6266 键（-925）、九键降到 3598 键（-1004）；候选
  方向键 812 → 223、1344 → 540，方向键总量 4110 → 3430、1676 → 816；26 键
  候选选择 687 → 661 次、联想命中 61/417 → 84/400（接受 68 → 94 次），九键
  候选选择保持 644 次、联想命中保持 91/387（接受 100 次）。
- `proto/tools/eval_user_view.py`：只读公开快照的用户视角交互回归（只取气泡
  `kind/label/hint`、焦点、层、键盘布局、中英、preedit、committed 等可见字段，
  拿不到动作 id 和投影内部），用方向键 + Enter 和物理数字键驱动；不经过 FastAPI
  全局服务、不加载 LLM、不写 `metrics.jsonl`。当前 11 个断言场景覆盖 T9 中英文、
  误按/误选后退格恢复（误选候选后退格距焦点不超过 1 步方向键）、物理 `0/1` 与
  数字层直输、26 键数字 no-op、长句、关闭联想，以及展开/全页选中被置后的生僻
  候选 `伱`。每个场景使用独立的 `isolated_user_proto()` 干净 userdb 和无持久历史
  的短语库，失败返回非零退出码并打印 trace；支持 `--only`、`--json`、
  `--max-keys` 和 `--corpus TSV`（每行 `目标<TAB>标签`，同时跑 26 键与九键，
  缺符号时自动打开符号层）。当前 11/11 通过。
  `--corpus proto/tools/corpus/titles_2026.tsv` 覆盖 6 部 2026 电影和 6 部 2026
  剧集名称（含 `！` 等全角符号），12 个目标 × 2 布局共 24/24 通过：26 键合计
  532 键 / 321 方向键，九键合计 405 键 / 171 方向键（141 次物理数字键），这组
  标题上九键少 127 键（约 23.9%）和 150 次方向键（约 46.7%）。它仍是脚本模拟前端
  快照视角，不是真人可用性测试。
- `proto/tools/build_english.py`：从 `wordfreq` 和英文短语语料重建
  `proto/data/english.json.gz`。
- `proto/tools/build_candidate_prior.py`：从 `wordfreq` 重建
  `proto/data/candidate_prior.json.gz`（GB2312 汉字层级 + 常用词先验）。
- `proto/tools/build_candidate_context.py`：从 LCCC 训练语料重建
  `proto/data/candidate_context.json.gz`，并默认合并本地 `vocab.json.gz` /
  `candidate_prior.json.gz` / `phrases.json` 的相邻字转移表（`--no-lexicon`
  可省略）；例如
  `python -X utf8 proto/tools/build_candidate_context.py .cache/lccc_base_train.jsonl.gz --limit 2000000`。
- `proto/tools/eval_first_letters.py`：每个词首字母排第几、要几次方向键。
- `proto/tools/eval_layout.py`：每次按键后网格 churn、动作移动、焦点位移。
- `proto/tools/eval_llm.py`：小模型在真实停顿处的命中率/延迟。
- `proto/tools/eval_vocab.py`：常用词/领域词在候选里的排名。
- `proto/tools/build_context_model.py`、`fetch_vocab.py`、`build_vocab.py`：
  数据构建。

重写后的数字会随布局参数和模型版本变化，评测脚本以当前代码为准，README 不再
固定旧版表格。

## 里程碑

- [x] M0 `rime.dll` ctypes bridge + CLI
- [x] M1 predict / octagram / page_size
- [x] M2 FastAPI + WebSocket + 气泡前端
- [x] M3 概率布局 / 环 / 就地展开 / 全页
- [x] M3.5 上下文短语补全 + 可重复功能键 + 成本评测
- [x] M4 异步小模型补全
- [x] M4.5 词级首字母上下文模型
- [x] M4.6 搜狗细胞词库 + jieba 频次
- [x] M4.7 固定数字键盘 + 符号软先验 + 布局评测
- [x] M4.8 纯领域核心 + 端口/适配器重写
- [x] M4.9 英文单词候选、拼写纠错、下一词联想与 TV 英文词库
- [x] M4.10 九键（T9）中英文输入 + 26 键/九键切换 + 对比评测
- [x] M4.11 物理数字键直输（九键字母组/空格/符号/数字）+ 角标与底栏提示 + `--digits` 评测
- [x] M4.12 误选后退格气泡优化 + 候选词频先验与生僻字降权 + 测试/评测 userdb 隔离
- [x] M4.13 用户视角交互回归工具固化（只读公开快照、场景断言、userdb/历史隔离、TSV 标题语料）
- [x] M4.14 非字母层控制气泡精简（数字/符号层移除中英、大小写，仅保留返回字母）
- [x] M4.15 字符级上下文候选重排（前 1–2 字条件概率 + 稀疏回退 + 无上下文门控，26 键/九键共用）
- [x] M4.16 评测每布局独立隔离 userdb + 本地词转移/数字先验/原排序锚定专名与数字增强 + 较大字符上下文模型
- [ ] M5 Android TV 10-foot UI + 真遥控器按键映射
- [ ] M6 个性化：按用户历史调整字母 / 候选 / 联想概率

## 下一步路线

1. **Android TV 输入法壳。** 用 `SetContext(text, cursor)` 接 `InputConnection`，
   把五键事件映射成 `Key`；气泡渲染复用同一份快照。
2. **上下文模型深化。** 扩大多字/专名/影视语料，改进稀疏行回退、词级和更长
   上下文；双拼和九键简拼暂列为低优先级，后续再按需加入。
3. **个性化。** 从 `metrics.jsonl` 和用户历史学习字母/候选偏置，作为
   `ScoringModel` 的另一个实现，不改领域代码。
4. **补全策略。** 短语库、RIME 联想、Qwen 统一成带来源和置信度的建议，由同一个
   投影规则竞争格子；AI 永远不抢焦点。
5. **可访问性与稳定性。** 遥控器长按、连续方向键、断线重连、低端盒子的帧率。
6. **英文体验深化。** 扩大 TV/影视/设备语料改进下一词联想，按用户输入学习词频，
   并增加更多常见拼写错误与专有名词。
7. **九键体验深化。** 上下文候选重排已与 26 键共用；后续继续优化长句数字码
   的候选分页、物理数字键非阻断提示、物理 Backspace 远程键别名和 `fn:reopen`
   一键重选。

## 已知限制

- 补全只覆盖短语库和本机历史里有的句子；库外句子仍要逐字母打。
- 英文下一词联想来自约 500 行 TV/日常短语 bigram，开放域句子命中有限；拼写纠错
  只覆盖一级编辑距离（含相邻字母对调），未收录的人名/缩写会原样上屏。
- 词首上下文只预测下一个字的首字母；同音候选已有基于前 1–2 字的字符 n-gram
  上下文重排，并叠加本地词典词转移、数字/日期先验和原排序小锚，但仍是浅层统计
  模型，本地词表未收录的人名/专名、复杂数字串和语料外新词仍可能被常见搭配抢位；
  且每个 RIME 页独立重排，不跨页全局排序。
- 测试/评测使用隔离 userdb；手动运行服务器仍会在 `rime/user_proto/luna_pinyin.userdb`
  累积正常的学习结果。
- 用户视角工具是脚本模拟前端快照的策略，不是真人测试；目标文本和默认单字拼音由
  脚本提供，不能替代真人可用性/发现性问题验证，多音字和标点仍只覆盖可见气泡。
- 0.5B 模型命中率有限，延迟以秒计；它只是偶尔省一个词的辅助源。
- 联想来自 RIME predict，是静态 n-gram；补全与联想的排序还没学习。
- 词库镜像约 2015 年，新作品/新角色可能缺失，需要补词库或短语库。
- 前端只做了键盘可访问性，触屏/鼠标是调试路径。
- 中文标点、数字层、符号层是固定小集合，还没做频率自适应。
