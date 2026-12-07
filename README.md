# Borcim — 遥控器气泡输入法

只用 5 个键（↑ ↓ ← → + Enter）在电视上输入中英文。

核心想法：**把下一次操作当成概率问题**。字母、RIME 候选、联想词、功能键
都是「动作」，各有概率；布局引擎把高概率动作放到焦点附近，把低概率动作
留在原地，于是大多数时候按 0～2 次方向键就能完成下一步。

> 目前是 PC 原型：Python 后端直接调 librime，浏览器前端渲染 8×5 气泡网格。
> 接下来才做 Android TV 端。

## 现在能做什么

- 五键完成全流程：移动焦点、选字母、选候选、选联想、切层、退格、换行。
- **上下文补全**：根据光标前的整句内容推荐短语尾巴（「我想看」→「电影」），
  绿色气泡；接受后整段插入，并记入本机历史。
- **本地小模型补全**：停顿约 2 秒后，Qwen2.5-0.5B 在后台猜一个接下来的短语
  （标「AI」）；猜错也不会占焦点四格，字母照常打。
- **可重复功能键**：退格、展开按一次后会留在焦点格，连续按 Enter 即可连续删除/
  继续展开，不必每次重新找键。
- RIME 简体拼音（`luna_pinyin_simp`）+ `predict.db` 联想 + octagram 语言模型。
- 候选带真实词频：jieba 常用词 + 搜狗细胞词库（影视/明星/音乐/动漫/网游/
  日常/饮食/城市），`yiyuan`→医院、`bilibili`→哔哩哔哩，不再按 Unicode 排成
  「义园」。
- 8 列 × 5 行 = 40 格；字母 / 数字 / 符号三层，字母层始终保留全部 26 个字母。
- 字号按格子尺寸自动计算：同一个界面在 57px（1280×720、150% 缩放）到
  140px（1080p）的格子里都不截断；长候选/联想自动折成 2～3 行而不是缩成小字。
- 候选渐进展开：焦点周围 4 个 → 10 → 16 → 22 → 全页 37 个 + 上一页/下一页；
  展开后仍可随时「收起」回到 4 个，保证字母都能点到。
- **全页是浏览模式，出口就在焦点**：`收起` 在焦点格（Enter 直接退出），
  `下一页` 在右边、`上一页` 在下边，都是一次方向键。
- 功能键用软位置先验，不硬钉死；低概率动作靠 `(1-p)³` 稳定项留在原处。
- WebSocket 实时协议，鼠标点击也能用（方便 PC 调试）。
- 每次上屏记录方向键次数到 `proto/metrics.jsonl`，用来对比不同策略。

## 快速开始

需要 Python 3.12、Node 18+，以及仓库里的 `rime/` 运行时。

词库已经生成好并随仓库提交（`proto/data/vocab.json.gz`），正常启动不需要
额外依赖；只有重建词库时才要 `pip install jieba pypinyin`。

可选的小模型补全需要 `onnxruntime`、`tokenizers`，以及
`models/qwen2.5-0.5b/onnx/model_q4f16.onnx`（约 483 MB，git 忽略）。没有模型
时服务照常启动，只是没有「AI」气泡；也可以用 `BORCIM_LLM=0` 强制关闭。

```powershell
pip install onnxruntime tokenizers

# 1. 生成一次性 user 目录（不会碰 rime/user）
python proto/backend/setup_user_proto.py

# 2. 跑测试（RIME bridge / 布局 / 引擎 / 纯五键流程）
python -m unittest discover -s proto/tests -v

# 3. 构建前端并启动
cd proto/frontend; npm install; npm run build; cd ../..
python proto/backend/server.py
# 打开 http://127.0.0.1:8000
```

前端开发模式：

```powershell
cd proto/frontend
npm run dev        # http://127.0.0.1:5173，/ws 代理到 8000
```

RIME 的 CLI 冒烟测试：

```powershell
python proto/backend/rime_bridge.py nihao --select 0
```

## 操作方式

| 输入 | 行为 |
| --- | --- |
| ↑ ↓ ← → | 移动焦点 |
| Enter | 确认焦点下的气泡 |
| 点击气泡 | 等价于「移过去 + Enter」（仅 PC 调试） |
| PC 键盘 Backspace / Esc / Space | 调试快捷键，电视上没有 |

焦点下的气泡通常是最可能的下一步：布局时最高概率动作被强制放进焦点格。
例外是刚按过的「退格」「展开」——它们会被钉在焦点格，方便连续操作；按任意
方向键就解除。打字过程中焦点不动，字母排列会整体重排；确认之后才重新计算布局。

焦点周围四格（上/下/左/右）永远留给当前概率最高的四个动作。因此「次优选项」
最多 1 次方向键；不会再出现低概率功能键占着环、候选却被挤到两格之外的情况。

## 布局引擎

`proto/backend/layout.py` 把 40 个动作分配给 40 个格子，最小化：

```
cost(action, cell) =
    w_prox  * p        * distance(cell, focus)       # 高概率动作靠近焦点
  + w_stab  * (1-p)^3  * distance(cell, old_cell)    # 低概率动作保持稳定
  + w_prior *          distance(cell, prior(action)) # 功能键的软位置先验
```

- 最高概率动作直接钉在焦点格（`Enter` 永远最划算）。AI 猜测不参与焦点格
  和环的竞争（`ring_ok=False`），误猜不会改变 `Enter` 的含义。
- 焦点四邻域优先分给概率最高的 4 个动作；其余 35 个再求全局最优。
- 数字层是**固定电话键盘**：1–9 排成 3×3、0 在下面，算术符号和功能键也都有
  固定格子；切到数字层时焦点直接落在 5，按数字时整张网格 0 格移动。这是软
  先验的唯一例外——记住 5 的位置比每次重新找更省。`⌫` 固定在 4 左边，从 5
  两格可达。
- 符号层每个键概率相同，所以给每个符号一个软位置先验（避开功能键的家），
  焦点移动时符号基本待在原处；环上仍然优先放 `⌫`。
- 其余格子用匈牙利算法（Jonker-Volgenant 最短路增广）求全局最优。
- `w_stab` 只作用于功能键、候选、联想、补全：字母/数字/符号本来就该按概率
  重排。之前给零概率字母也加稳定项，字母会占住环，把真正的候选挤到两格外。
- 平局用极小的确定性扰动打破，保证同样的输入得到同样的布局。

### 布局稳定性

`proto/tools/eval_layout.py` 走一遍真实按键序列，统计每次按键后有多少格子换了
内容（churn）：

| 序列 | 每次按键换格 | 其中移动的动作 |
| --- | --- | --- |
| 打 `nihao` | 30 / 40 | 29 |
| 打 `jintiantianqi` | 27 / 40 | 26 |
| 展开候选 4→全页 | 28 / 40 | 14 |
| 数字层内按 1 → 5 → 0 | **0 / 40** | 0 |
| 符号键 | 10～16 / 40 | 8～16 |
| 切换层 | 35～37 / 40 | 1～3 |

字母本来就要按概率重排，这是布局引擎的代价；数字层固定后按数字完全不动，
符号层只剩软先验的少量漂移。切层换掉整张网格是预期行为（内容完全不同）。

字母模型还带一个 **stop 概率**：每个音节边界都记一次「词可以在这里结束」。
打完一个完整词（`zhong hua`、`ni hao`、`bei jing`）后，候选的联合概率压过
「继续打下一个字母」，所以 Enter 直接上屏整词，而不是把 `zhonghua` 补成
`zhonghuan`。想继续打字母时，方向键走过去即可。

上屏后 preedit 为空，此时用的是 **下一个字的首字母分布**：有上下文模型时由
「上一个字 / 句首」查表（见《词级上下文》），没有模型时退回字典的词首字母
分布（`start_probs`）；RIME 的联想词还会把它们的拼音首字母稍微加权。

## 上下文补全

`proto/backend/phrases.py` 维护一个 TV 常用短语库（`proto/data/phrases.json`）
和本机历史。给定光标前的文本，找最长后缀匹配：

```
before = "我想看"
phrase = "我想看电影"
k = 3  ->  remainder = "电影", p = 0.345
```

- 只有光标在句尾时才补全；句中有后文时先不猜。
- 空输入框不猜整句（否则会抢焦点），第一个句号/换行之后才给「句子开头」建议。
- 单字匹配（「好」→「好的谢谢」）视为噪声，至少匹配 2 个字。
- 补全气泡的 `kind = completion`，绿色；用户历史来源标「历史」。
- 光标位置是引擎状态（`committed + cursor`），接受补全时插入到光标处。
  PC 端光标固定在末尾；Android 端可以直接把 `InputConnection` 的全文和光标
  喂给 `InputEngine.set_context()`。

### 五键输入成本实测

`proto/tools/eval_sentences.py` 模拟一个知道自己想打什么、能看格子的用户：
能接上的补全或 RIME 联想就接受，否则按拼音逐字母导航并选候选。只用方向键 + Enter。

| 句子 | 只用 RIME | + 短语补全 |
| --- | --- | --- |
| 我想看电影 | 45 键 / 22 方向 | 19 键 / 9 方向 |
| 帮我打开哔哩哔哩 | 失败（单字「哔」不在候选里） | 23 键 / 11 方向 |
| 今天天气怎么样 | 52 键 / 25 方向 | 17 键 / 7 方向 |
| 你吃饭了吗 | 34 键 / 17 方向 | 16 键 / 8 方向 |
| 这个电影不错 | 52 键 / 28 方向 | 15 键 / 7 方向 |
| 我明天下午去公园散步（库外） | 88 键 / 48 方向 | 85 键 / 45 方向 |

结论：库内句子按键数降到原来的 1/3～1/4；库外句子主要靠词级上下文模型
（见下节）从 97 键 / 57 方向降到 85 键 / 45 方向。RIME 联想偶尔能省一步
（`今天天气` → 联想直出「的」），但联想词偏短，覆盖率有限。

## 词级上下文（M4.5）

「下一个词以哪个字母开头」是五键输入里最贵的一步：音节内部模型很准（通常
0～1 次方向键），但每次上屏后 preedit 清空，只剩一个全局先验。旧先验来自
字典——数的是「有多少个音节以某字母开头」，于是 `w`（我/为/问）排在第 17，
而它是日常输入里最常见的首字母之一。

`proto/backend/context_model.py` 从纯文本语料里数四张表：

| 表 | 回答的问题 |
| --- | --- |
| `global` | 一个汉字的首字母整体分布（基准先验） |
| `start` | 一句话的第一个字以什么开头（光标在句首 / 句号后） |
| `uni` | 上一个字之后，下一个字以什么开头（每字保留 top 8） |
| `bi` | 上两个字之后，下一个字以什么开头（每对保留 top 5） |

查询顺序是 bigram → unigram → global，低于最小计数的上下文直接退让；表中
只存计数，`distribution()` 现场归一化并混入 12% 的全局分布，亚毫秒完成。
语料用 THU LCCC；提交的模型取前 1000 万条（约 9800 万字对，数到 6,702 个
一字上下文、60 万个候选二字对；按最小计数和 top-K 剪枝后保留 5,651 个一字
上下文和 10k 个二字上下文），只取汉字，按 `。！？` 切句，所以空格、表情、
话题标签都不会影响计数：

```
python proto/tools/build_context_model.py .cache/lccc_base_train.jsonl.gz
# -> proto/data/context_model.json.gz（292 KiB，随仓库提交）
```

效果（25 个词首，同一套布局参数、同一批句子）：

| | 关 | 开（uni） | 开（uni + bi） |
| --- | --- | --- | --- |
| 首字母方向键 | 72 | 48 | 43 |
| 平均排名 | 9.96 | 6.04 | 5.84 |
| 首字母进环（≤1 键） | 5 / 25 | 9 / 25 | 11 / 25 |
| 其中句首 12 个 | 24 键 | 13 键 | 13 键 |

`proto/tools/eval_first_letters.py` 可以重现这张表（`BORCIM_CONTEXT=0` 跑关的
一列）。句中仍有约 2.3 次方向键/词，主要花在「想→看」「你→吃」这种真正需要
语言理解的跳转上；句首从 2.0 降到 1.1 次。二字表在默认评测上再省 5 次方向键，
但在另一组 30 句日常句子上基本持平（84 → 86 次方向键，平均排名不变），所以
只保留最常用的 10k 对，避免为边际收益把模型做大。`BORCIM_CONTEXT_MODEL=<path>`
可以换一份模型做 A/B。

上下文还用来重排候选 / 联想气泡：`_context_boost` 给每个气泡按
`P(首字母|前文) / P(首字母)` 加权（0.6–2.0），贴合同一句子的联想被拉向焦点。
同一个拼音下的候选共享首字母，所以这一步主要作用于提交后的联想气泡；同音字
候选的上下文重排需要词级打分，仍列在「已知限制」里。

构建语料时顺带修掉一个老 bug：`pinyin_model` 之前按「第一次出现的读音」建
`initials`，而 luna_pinyin 把 `我 e 0%` 排在 `我 wo 100%` 前面，于是「我」的
首字母被记成 e，RIME 联想词的首字母加权也跟着错。现在按第三列的读音权重取
主导读音：我→w、行→x、长→c、重→z、地→d。

## 词库：搜狗细胞词库（RIME 候选）

候选词原来只来自 luna_pinyin：它没有词频，多字词按 Unicode 排序，于是
`yiyuan` 的第一候选是「义园」、`chaoshi` 是「朝士」，`bilibili` 根本进不了
候选。手写一份影视/游戏/日常词表不现实，所以词库改为「常用词频 + 领域词库」
两层：

| 来源 | 作用 | 规模 |
| --- | --- | --- |
| jieba `dict.txt` 语料频次 | 常用词的真实权重（医院、电影、旅游…） | 取前 45,000 |
| luna_pinyin 自带多字词 | 低权重兜底，保住 jieba 计数很低的词 | 20,659 |
| 搜狗细胞词库镜像 `zispace/ciku-ime-sogou` | 影视 / 明星 / 音乐 / 动漫 / 网游 / 日常 / 饮食 / 城市 | 约 220,000 |

镜像里每个 `.txt` 就是一本词库（`词<TAB>拼音<TAB>权重`），拼音是作者标好的，
不用猜多音字；但大多数文件的第三列只是字母序，所以不能按它挑词。现在的规则：

- 500 行以内的小词库整本收（一本一个电影/游戏/动漫，精确且便宜）；
- 大词库只收 `build_vocab.py` 里点名的几本（影视大全、明星、动漫、日常、
  饮食、景区/医院/高校、原神），避免尾部的大量一次性人名；
- 拼音必须能拆成「字数个」luna_pinyin 单字音节（424 个），否则丢弃；
- 常用词用 pypinyin 读音（银行→yin hang、行业→hang ye），领域词用词库读音；
- 权重分三层：常用词 = jieba 频次；luna_pinyin 自带多字词 = 2；只在词库里
  出现的词 = 1。同一拼音下，精选词永远压过领域词，领域词只在该词缺席时补位；
- 同一个词出现在多处时保留较大的权重。

```
python -X utf8 proto/tools/fetch_vocab.py    # 稀疏 clone 镜像到 .cache/ciku
python -X utf8 proto/tools/build_vocab.py    # -> proto/data/vocab.json.gz
python -X utf8 proto/tools/build_vocab.py --stats
```

`setup_user_proto.py` 启动时把 `vocab.json.gz` 展开成
`rime/user_proto/borcim.extra.dict.yaml`；`proto/config/luna_pinyin.borcim.dict.yaml`
把它和 luna_pinyin 一起 import，`luna_pinyin_simp.custom.yaml` 再把 translator
指到这张合并表。`BORCIM_VOCAB=0` 会写一张空表，用于 A/B。

`proto/tools/eval_vocab.py` 量的是「词在自己的拼音下排第几」：

| | 关（原版 luna_pinyin） | 开 |
| --- | --- | --- |
| 常用词第一候选 | 14 / 54 | 49 / 54 |
| 常用词进环（≤5） | 16 / 54 | 53 / 54 |
| 常用词平均排名 | 703 | 18.6 |
| 领域词第一候选 | 0 / 21 | 15 / 21 |
| 领域词进环 | 0 / 21 | 18 / 21 |

词库是 2015 年前后的快照，所以《庆余年》《流浪地球》《孤勇者》这类新作品
不在里面；这不是管线的 bug，补新词只需往 `FILES` 加一本词库或加一行短语库。
「买菜」则是另一个方向的空洞：jieba 只计数 3 次、镜像里也没有，评测里保留它
就是为了标出词库的边界。

## 本地小模型补全（异步）

`proto/backend/llm.py` 用仓库里的 Qwen2.5-0.5B（ONNX q4f16，CPU）做第二路
补全。它和短语库实现同一个 `suggest(before, after, limit)` 形状，但永远在
后台线程里跑：

- 只在「preedit 为空、光标在句尾、已输入至少 2 个字」时请求；
- 队列只保留最新上下文：打字过程中旧请求直接作废，模型结果回来时如果上下文
  已经变了就丢弃；
- debounce 0.4 秒 + 单样本采样（top-k 30、temperature 0.65），CPU 上约 2 秒；
- 输入路径从不等待模型，字母/候选/联想按键照常毫秒级返回；
- 结果以 `kind=completion`、来源「AI」的气泡出现，最多补足短语库剩下的槽位。
- **AI 气泡不进焦点四格**（`ring_ok=False`）：`Enter` 仍然是最可能的候选/
  字母，误猜不会让用户按错；短语库的高置信补全仍可占环。
- A/B：`http://127.0.0.1:8000/?llm=0` 或环境变量 `BORCIM_LLM=0` 关闭；
  `/api/health` 的 `llm` 字段显示 `off` / `loading` / `ready`，`llm_ms` 是
  最近一次生成耗时。

`proto/tools/eval_llm.py` 在每个字/词边界问一次模型，看它是否猜中用户还要
打的文本：

| 模型样本数 | 命中 | 平均延迟 |
| --- | --- | --- |
| 1（默认） | 2 / 22 个停顿（9%） | ~2.0 s |
| 2 | 2 / 22 | ~4.0 s |
| 3 | 3 / 22（14%） | 5～10 s |

命中示例：`我明天下午去` → 「公园」；`我明天下午去公` → 「园」。
它经常给出语法通顺但和用户意图不同的短语（`周末带孩子去` → 「公园」而
用户想去「动物园」），所以 1 个样本已经够用：多采样只增加延迟，换来的
命中提升很小。结论是 0.5B 适合当「偶尔省一个词」的辅助源，不能替代短语库；
要真正降低库外成本，仍需要词级上下文模型或蒸馏（P3）。

## 气泡排版

气泡里的文字不用固定字号，而是按格子实际尺寸算：

- 先按「汉字 1 em、ASCII 0.56 em」估算一行放得下多大字号；
- 再量一次真实渲染宽度，只把估算偏大的少数格子缩回去（两趟读写，
  避免 40 个格子反复触发重排）；
- 估算后仍小于 11px 的长词（候选、联想）改为 2～3 行折行，最小 10px，
  所以在小窗口里「集团公司」也不会变成「集…」。

窗口尺寸变化时只重算字号，不重排动作。`1280×720 @150%`（CSS 视口
853×480）到 `1920×1080` 都实测无截断。

## 目录

```
proto/backend/
  rime_bridge.py       ctypes 直连 rime.dll：session / key / context / commit
  setup_user_proto.py  复制配置与数据到 rime/user_proto，改 sync_dir
  pinyin_model.py      luna_pinyin.dict.yaml → 下一字母 / 词首字母 / stop 概率
  context_model.py     上一个字（或句首）→ 下一个字的首字母分布
  phrases.py           短语库 + 本机历史 → 光标前的整句补全
  llm.py               Qwen2.5-0.5B ONNX 异步补全 + 去抖/最新上下文
  layout.py            8×5 网格、成本函数、匈牙利分配、环/邻格、焦点四格预留
  engine.py            输入状态机：候选/联想/补全/分层/展开/全页/退格/中英
  server.py            FastAPI + WebSocket，每个连接一个 RIME session
proto/data/phrases.json  TV 场景短语库（可手工扩充）
proto/data/context_model.json.gz  LCCC 训练的首字母上下文模型（126 KiB）
proto/data/vocab.json.gz  搜狗细胞词库 + jieba 频次（约 27.7 万词，3.4 MB）
proto/frontend/
  src/main.ts          渲染 40 格、处理五键、WebSocket 重连
  src/style.css        10-foot 深色 UI，候选/联想/补全/字母/功能键配色
proto/tests/           RIME、布局、引擎、补全、纯五键端到端测试
proto/tools/shot.py    DevTools 截图脚本（等页面真正稳定后再拍）
proto/tools/eval_sentences.py  五键输入成本评测（RIME vs 补全）
proto/tools/eval_first_letters.py  每个词首字母的排名 / 方向键成本
proto/tools/eval_llm.py        小模型在真实句子停顿处的命中率 / 延迟
proto/tools/build_context_model.py  语料 → proto/data/context_model.json.gz
proto/tools/fetch_vocab.py      稀疏 clone 搜狗细胞词库镜像
proto/tools/build_vocab.py      词库镜像 + jieba → proto/data/vocab.json.gz
proto/tools/eval_vocab.py       常用词 / 领域词在候选里的排名
proto/tools/eval_layout.py      每次按键后网格的 churn / 移动 / 焦点位移
proto/config/          RIME 的 *.custom.yaml
rime/                  本地 RIME 运行时 + 数据（git 忽略）
models/                本地 ONNX 模型（git 忽略）
```

## RIME 集成要点

- 用 `rime.dll` 的传统导出函数（`RimeProcessKey`、`RimeGetContext`…），
  不碰 60 字段的 `RimeApi` 结构体。
- `RimeTraits` / `RimeContext` / `RimeCommit` 的 `data_size` 是
  `sizeof(struct) - sizeof(int)`，写错会在几次按键后触发访问冲突。
- `RimeGetContext` / `RimeGetCommit` 的结果必须用
  `RimeFreeContext` / `RimeFreeCommit` 释放。
- `menu/page_size: 37`：一页候选正好铺满全页视图剩下的 37 格（另外 3 格是
  收起/上一页/下一页）。页再大就会在翻页时跳过放不下的候选。
- 联想用 `predict.db`（官方数据），octagram 用
  `zh-hans-t-essay-bgw.gram`，两者都从 user 目录解析，所以必须复制到
  `rime/user_proto/`。
- 实验目录是 `rime/user_proto`，`rime/user` 保持原样；删掉整个
  `user_proto` 就能从零再来。

## 指标

服务端在每次提交候选/联想/接受补全时往 `proto/metrics.jsonl` 追加一行：

```json
{"ts": 1796545375.226, "event": "commit", "text": "你好", "arrows": 10,
 "keys": 16, "commit": 1, "completion": 0, "total_arrows": 10,
 "total_keys": 16, "elapsed_ms": 60}
```

`arrows` / `keys` 是距离上一次上屏的方向键与总按键数；`total_*` 是整个
WebSocket 会话的累计值。`event` 为 `commit`（选候选/联想）或 `complete`
（接受整句补全）。用纯五键输入
`nihao` 再选第一个联想词，实测大约：

- 输入并上屏「你好」：10～15 次方向键 + 5 个字母 + 1 次 Enter；
- 上屏后最高概率联想就在焦点下，直接 Enter：0 次方向键。

这个文件是 git 忽略的，方便反复实验。单次按键到快照的耗时约 4 ms
（含 RIME 调用与匈牙利布局），40 格快照序列化约 0.04 ms。

## 演示 / 截图

页面支持 `?auto=` 参数，按顺序点击字母，`!` 表示按 Enter。用逗号分隔时，
每个 token 可以是动作 id（方便演示展开、全页、翻页）：

```
http://127.0.0.1:8000/?auto=nihao!
http://127.0.0.1:8000/?auto=y,i,fn:expand,fn:expand,fn:expand,fn:fullpage
```

截图（会等 WebSocket 状态真正渲染完）：

```powershell
python proto/tools/shot.py "http://127.0.0.1:8000/?auto=nihao%21" shot.png
```

## 里程碑

- [x] M0 `rime.dll` ctypes bridge + CLI
- [x] M1 page_size 50 / predict / octagram
- [x] M2 FastAPI + WebSocket + 气泡前端
- [x] M3 概率布局 / 环 / 就地展开 / 全页
- [x] M3.5 上下文短语补全 + 焦点四格预留 + 可重复功能键 + 成本评测
- [x] M4 异步小模型补全（Qwen2.5-0.5B ONNX）+ 去抖 / 最新上下文 / 焦点保护
- [x] M4.5 词级首字母上下文模型（LCCC 计数模型：句首 / 上 1–2 字 → 首字母）
- [x] M4.6 词库：搜狗细胞词库 + jieba 频次，候选不再按 Unicode 排序
- [x] M4.7 固定数字键盘 + 符号软先验 + 布局稳定性评测 + 上下文联想加权
- [ ] M5 Android TV 10-foot UI + 真遥控器按键映射
- [ ] M6 个性化：按用户历史调整字母 / 候选 / 联想概率

## 已知限制

- 补全只覆盖 `proto/data/phrases.json` 里有的句子；库外句子仍要逐字母打。
- 词级上下文只预测「下一个字的拼音首字母」；现在用它把首字母贴合的联想拉近
  焦点，但同一个拼音下的同音字候选仍按 RIME 顺序，还没有词级重排。
- 二字上下文只保留最常用的 10k 对；三字以上的上下文还没有建模，罕见二字对
  会退到一字表。
- 0.5B 模型在库外停顿处命中率约 9%（一次评测），延迟约 2 秒；它只能
  偶尔省一个词，且需要本地 ONNX 运行时和 483 MB 模型。
- 联想来自 RIME predict，是静态 n-gram；模型补全与联想的排序还没学习。
- 词库镜像约 2015 年：庆余年 / 流浪地球 / 原神部分角色这类新词可能缺失，
  需要改 `build_vocab.py` 的 `DIRS` / `FILES` 后重建，或往短语库补一行。
- 前端只做了键盘可访问性，触屏/鼠标是调试路径。
- 中文标点、数字层、符号层还是固定小集合，没做频率自适应。
