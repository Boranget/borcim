# Borcim — 遥控器气泡输入法

只用 5 个键（↑ ↓ ← → + Enter）在电视上输入中英文。

核心想法：**把下一次操作当成概率问题**。字母、RIME 候选、联想词、补全短语、
功能键都是「动作」，各有概率；布局把高概率动作放到焦点附近，把低概率动作
留在原地，于是大多数时候按 0～2 次方向键就能完成下一步。

> 目前是 PC 原型：Python 后端直接调 librime，浏览器前端渲染 8×5 气泡网格。
> 下一阶段是 Android TV 端。

## 产品原则

1. **只有五个键。** 任何操作都必须能通过方向键加 Enter 完成，不能出现只有
   鼠标或触屏才能到达的功能。
2. **只有一张 40 格的网格。** 字母、候选、联想、补全、功能键、标点竞争同样的
   40 个格子。没有额外的候选条，也没有第二套焦点系统。
3. **焦点是「最可能的下一步」。** 最高权重动作进焦点格，概率最高的四个动作
   优先占焦点四邻域；其余动作按全局最优分配。
4. **可以连续按的键留在原地。** 退格、展开按一次后停在焦点格，再按 Enter 还是
   同一个动作；按方向键就解除。
5. **固定布局只有一个例外：数字键盘。** 记住 5 的位置比每次重新找更省，所以
   数字和算术符号固定在电话键盘格；其余功能键只用软位置先验。
6. **展开是为了浏览，不是为了藏键。** 环视图保证字母层 26 个字母都在；展开后
   显示更多候选，可以暂时挤掉低权重字母，`收起` 一定回到四格环。

## 现在能做什么

- 五键完成全流程：移动焦点、打拼音、选候选、选联想、接受补全、切层、退格、
  换行、中英切换。
- **英文输入**：打字母时给出单词候选（`wi` → `wifi`、`hd` → `hdmi`、`ap` →
  `app`），空格或 Enter 上屏；上屏后按 TV 语料联想下一词（`turn` → `on` /
  `off`，`hello` → `there` / `everyone`），并自动处理词间空格和句首/全大写。
  常见拼写错误会纠错（`recieve` → `receive`、`teh` → `the`），纠错词与正常
  候选在同一个 40 格网格里竞争。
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
python -X utf8 -m unittest discover -s proto/tests -v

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
State  = TextBuffer + Mode + Layer + Ring | FullPage + anchor + token + placed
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
- `State` 只保存用户选择：文本、中英、层、大小写、环/全页。40 格不是状态，每次
  按键都重新投影。
- `State.anchor` 是布局中心，`State.focus` 是可见光标。两者分开，方向键才能
  「只移光标不动气泡」；普通按键把 anchor 归零，下一帧就以焦点为中心。
- `State.placed` 是投影派生字段。布局稳定需要上一次落点，把它留在状态里，
  `project` 才能保持纯函数。`project` 会反复套用稳定项直到落点收敛，保证用户
  看到的网格已经是自己的不动点，下一次按键不会莫名其妙地抖动。
- `Ring` 有展开步数和焦点；`FullPage` 记住进入前的环，收起时原样返回。
- 句子边界只有一处定义（`core/text.py`）：终止符、逗号/冒号等从句标记、可学习
  句子都从同一组常量推导。

### 效果与命令

命令是封闭集合：

- `Key(name)`：方向键、Enter、Backspace、Space、Esc；
- `Click(action_id)`：按动作 id 点击，重新布局后不会点到别的气泡；
- `SetContext(text, cursor)`：外部输入法把全文和光标喂进来；
- `AiResult(token, items)`：异步补全结果，token 过期就丢弃。

效果也是封闭集合：`Press / Commit / Cancel / Select / Insert / Delete / Page /
Learn`。只有 `Session` 执行效果，适配器没有机会偷偷修改状态。

### 线上协议

WebSocket 只有两种消息：

```json
{"type": "state", "cells": [...], "focus": 20, "committed": "", "cursor": 0,
 "preedit": "", "mode": "chinese", "layer": "letters", "shift": false,
 "reveal": 4, "fullpage": false,
 "counts": {"candidates": 0, "predictions": 0, "completions": 0},
 "event": null}
```

```json
{"type": "error", "message": "unknown message: ..."}
```

客户端发送 `{"type":"key","key":"enter"}`、`{"type":"click","action":"letter:n"}`
或 `{"type":"text","text":"...","cursor":2}`。快照带 `type`，前端不会把错误当成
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

### 三层预算

| 层 | 键 | 功能键 | 合计 |
| --- | --- | --- | --- |
| 字母 | 26 字母 + 7 个可选标点 | 至多 11 个定义，按上下文出现 | 40 |
| 数字 | 26 个固定键（电话键盘 + 算术） | 7 个固定功能键 | 33（余 7 格空） |
| 符号 | 33 个符号 | 7 个固定功能键 | 40 |

- 符号层故意做成 33 + 7 = 40，所有符号都能到达；旧版用魔数 26 导致
  `| \ < > ~ ^ \`` 被静默丢掉的问题不再存在。
- 数字层 `fix_functions = true`，切过去焦点直接落在 5，按数字整张网格不移动。
- 字母层 `min_visible = 26`：环视图一定保留全部字母。展开视图允许候选挤掉低
  权重字母，`收起` 恢复。

## RIME 与数据

- `adapters/rime.py` 把 ctypes bridge 包成 `CompositionBackend`：领域只问
  「当前 composition 是什么」，不问 keysym 或菜单页。
- `adapters/scoring.py` 提供字母权重和候选上下文加权：拼音内部用音节前缀模型，
  preedit 为空时用上下文模型 + 词首分布。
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

- 打字时 `Press("letter", ch)` 交给 `EnglishBackend` 形成 preedit，候选来自前缀
  匹配 + 一级 Damerau-Levenshtein 纠错（含相邻字母对调）+ 未收录时保留原样输入；
  精确输入词带一个小加成，所以 `hi` / `tv` 能压过更长的前缀词，而 TV 高频词
  `wifi` / `hdmi` / `app` 仍能在短前缀时排第一。
- 没有 preedit 时，`EnglishBackend` 根据光标前最后一个英文单词给出下一词联想；
  联想就是普通的 `Composition.predictions`，经 `project` 变成 `ASSOCIATION`
  气泡，和中文联想共享同一套 40 格布局。句首或句末标点后的联想首字母自动大写。
- 空格键在 preedit 非空时提交单词并补一个空格；Enter / 点击候选提交单词；切层或
  切模式也会把 preedit 交给英文后端提交。提交时 `EnglishBackend` 自动在英文单词
  和英文标点后加空格，在中文、空白或光标位于行首时不加空格。
- 字母概率：有 preedit 时用词库前缀的下一字母分布（词尾概率压低头字母权重）；
  空闲时用词库首字母分布，并按下一词联想的首字母加权。
- 大小写：Shift 只改变字母的输入大小写，不会把中文输入变成大写；全大写输入保留
  全大写，首字母大写对候选和纠错结果同步生效。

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
  state.py      Mode / Layer / Ring / FullPage / State
  actions.py    Action / 动作载荷 / Placement / Rule
  layers.py     三层数据 + 启动校验 + 标点/数字权重
  config.py     布局权重、展开步数、每层补全数量
  layout.py     四阶段布局 + 匈牙利分配 + Projection
  project.py    State + Facts + Config -> 40 格（唯一投影生产者）
  reduce.py     命令 -> 新状态 + 有序效果（纯函数）
proto/ports/
  composition.py  CompositionBackend / SuggestionProvider / ScoringModel
proto/adapters/
  rime.py / rime_bridge.py      RIME 后端与 ctypes 桥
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
  字母/候选/联想/功能方向键分布及每次 dispatch 延迟。语料含 54 条自拟 TV 遥控、
  聊天、专名、数字标点、中英混合和纯英文句子，以及
  `metasequoiaime/chinese-ime-lm` 的 60 句公开评测集；`--only tv:,chat:,en:` 可按
  标签筛选，`--json` 输出明细。目前全部 114 句通过（60/60 外部集 + 54/54 自拟集），
  约 7.5 键/字（含方向键与 Enter），进程内 dispatch 中位约 9 ms、p95 约 26 ms。
- `proto/tools/build_english.py`：从 `wordfreq` 和英文短语语料重建
  `proto/data/english.json.gz`。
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
- [ ] M5 Android TV 10-foot UI + 真遥控器按键映射
- [ ] M6 个性化：按用户历史调整字母 / 候选 / 联想概率

## 下一步路线

1. **Android TV 输入法壳。** 用 `SetContext(text, cursor)` 接 `InputConnection`，
   把五键事件映射成 `Key`；气泡渲染复用同一份快照。
2. **词级候选重排。** 现在上下文只预测首字母；下一步给同音候选做词级打分，
   让「今天」后面的候选真正按语义排序。
3. **个性化。** 从 `metrics.jsonl` 和用户历史学习字母/候选偏置，作为
   `ScoringModel` 的另一个实现，不改领域代码。
4. **补全策略。** 短语库、RIME 联想、Qwen 统一成带来源和置信度的建议，由同一个
   投影规则竞争格子；AI 永远不抢焦点。
5. **可访问性与稳定性。** 遥控器长按、连续方向键、断线重连、低端盒子的帧率。
6. **英文体验深化。** 扩大 TV/影视/设备语料改进下一词联想，按用户输入学习词频，
   并增加更多常见拼写错误与专有名词。

## 已知限制

- 补全只覆盖短语库和本机历史里有的句子；库外句子仍要逐字母打。
- 英文下一词联想来自约 500 行 TV/日常短语 bigram，开放域句子命中有限；拼写纠错
  只覆盖一级编辑距离（含相邻字母对调），未收录的人名/缩写会原样上屏。
- 词级上下文只预测下一个字的首字母；同音字候选还没有词级重排。
- 0.5B 模型命中率有限，延迟以秒计；它只是偶尔省一个词的辅助源。
- 联想来自 RIME predict，是静态 n-gram；补全与联想的排序还没学习。
- 词库镜像约 2015 年，新作品/新角色可能缺失，需要补词库或短语库。
- 前端只做了键盘可访问性，触屏/鼠标是调试路径。
- 中文标点、数字层、符号层是固定小集合，还没做频率自适应。
