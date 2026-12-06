# Borcim — 遥控器气泡输入法

只用 5 个键（↑ ↓ ← → + Enter）在电视上输入中英文。

核心想法：**把下一次操作当成概率问题**。字母、RIME 候选、联想词、功能键
都是「动作」，各有概率；布局引擎把高概率动作放到焦点附近，把低概率动作
留在原地，于是大多数时候按 0～2 次方向键就能完成下一步。

> 目前是 PC 原型：Python 后端直接调 librime，浏览器前端渲染 8×5 气泡网格。
> 接下来才做 Android TV 端。

## 现在能做什么

- 五键完成全流程：移动焦点、选字母、选候选、选联想、切层、退格、换行。
- RIME 简体拼音（`luna_pinyin_simp`）+ `predict.db` 联想 + octagram 语言模型。
- 8 列 × 5 行 = 40 格；字母 / 数字 / 符号三层，字母层始终保留全部 26 个字母。
- 字号按格子尺寸自动计算：同一个界面在 57px（1280×720、150% 缩放）到
  140px（1080p）的格子里都不截断；长候选/联想自动折成 2～3 行而不是缩成小字。
- 候选渐进展开：焦点周围 4 个 → 10 → 16 → 22 → 全页 38 个 + 翻页；
  展开后仍可随时「收起」回到 4 个，保证字母都能点到。
- 功能键用软位置先验，不硬钉死；低概率动作靠 `(1-p)³` 稳定项留在原处。
- WebSocket 实时协议，鼠标点击也能用（方便 PC 调试）。
- 每次上屏记录方向键次数到 `proto/metrics.jsonl`，用来对比不同策略。

## 快速开始

需要 Python 3.12、Node 18+，以及仓库里的 `rime/` 运行时。

```powershell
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

焦点下的气泡永远是最可能的下一步：布局时最高概率动作被强制放进焦点格。
打字过程中焦点不动，字母排列会整体重排；确认之后才重新计算布局。

## 布局引擎

`proto/backend/layout.py` 把 40 个动作分配给 40 个格子，最小化：

```
cost(action, cell) =
    w_prox  * p        * distance(cell, focus)       # 高概率动作靠近焦点
  + w_stab  * (1-p)^3  * distance(cell, old_cell)    # 低概率动作保持稳定
  + w_prior *          distance(cell, prior(action)) # 功能键的软位置先验
```

- 最高概率动作直接钉在焦点格（`Enter` 永远最划算）。
- 其余 39 个动作用匈牙利算法（Jonker-Volgenant 最短路增广）求全局最优。
- `w_stab` 被 `(1-p)³` 加权：候选和常用字母可以移动，功能键基本不动。
- 平局用极小的确定性扰动打破，保证同样的输入得到同样的布局。

字母模型还带一个 **stop 概率**：每个音节边界都记一次「词可以在这里结束」。
打完一个完整词（`zhong hua`、`ni hao`、`bei jing`）后，候选的联合概率压过
「继续打下一个字母」，所以 Enter 直接上屏整词，而不是把 `zhonghua` 补成
`zhonghuan`。想继续打字母时，方向键走过去即可。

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
  pinyin_model.py      luna_pinyin.dict.yaml → 前缀后的下一字母概率
  layout.py            8×5 网格、成本函数、匈牙利分配、环/邻格
  engine.py            输入状态机：候选/联想/分层/展开/全页/退格/中英
  server.py            FastAPI + WebSocket，每个连接一个 RIME session
proto/frontend/
  src/main.ts          渲染 40 格、处理五键、WebSocket 重连
  src/style.css        10-foot 深色 UI，候选/联想/字母/功能键配色
proto/tests/           RIME、布局、引擎、纯五键端到端测试
proto/tools/shot.py    DevTools 截图脚本（等页面真正稳定后再拍）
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
- `menu/page_size: 50`：一次 `RimeGetContext` 就拿到足够铺满全页的候选。
- 联想用 `predict.db`（官方数据），octagram 用
  `zh-hans-t-essay-bgw.gram`，两者都从 user 目录解析，所以必须复制到
  `rime/user_proto/`。
- 实验目录是 `rime/user_proto`，`rime/user` 保持原样；删掉整个
  `user_proto` 就能从零再来。

## 指标

服务端在每次提交候选/联想时往 `proto/metrics.jsonl` 追加一行：

```json
{"ts": 1796545375.226, "text": "你好", "arrows": 10, "keys": 16, "commit": 1, "elapsed_ms": 60}
```

`arrows` / `keys` 是**距离上一次提交**的方向键与总按键数。用纯五键输入
`nihao` 再选第一个联想词，实测大约：

- 输入并上屏「你好」：10～15 次方向键 + 5 个字母 + 1 次 Enter；
- 上屏后最高概率联想就在焦点下，直接 Enter：0 次方向键。

这个文件是 git 忽略的，方便反复实验。单次按键到快照的耗时约 4 ms
（含 RIME 调用与匈牙利布局），40 格快照序列化约 0.04 ms。

## 演示 / 截图

页面支持 `?auto=` 参数，按顺序点击字母，`!` 表示按 Enter：

```
http://127.0.0.1:8000/?auto=nihao!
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
- [ ] M4 LLM 异步联想（Qwen2.5-0.5B ONNX）+ 指标
- [ ] M5 Android TV 10-foot UI + 真遥控器按键映射
- [ ] M6 个性化：按用户历史调整字母 / 候选 / 联想概率

## 已知限制

- 全页模式目前只有「下一页」，还没有「上一页」气泡。
- 联想来自 RIME predict，是静态 n-gram；LLM 异步改写还没接。
- 前端只做了键盘可访问性，触屏/鼠标是调试路径。
- 中文标点、数字层、符号层还是固定小集合，没做频率自适应。
