# 卡通 / 类比插图 Prompts — for GPT-Image-1 (DALL-E 3)

> **用法**：你（用户）通过 OpenAI Python SDK 调用 `gpt-image-1` 或 `dall-e-3`，把下面每条 prompt 复制进 API 调用，生成的 PNG 命名为 `cartoon_X_Y.png` 保存到 `figures/png/cartoon/`，然后由我（或你）在后续 session 插入 docx。
>
> **API 调用样例（Python）**:
>
> ```python
> from openai import OpenAI
> client = OpenAI(api_key="sk-...")
> resp = client.images.generate(
>     model="gpt-image-1",          # 或 "dall-e-3"
>     prompt=PROMPT_STRING,
>     size="1536x1024",             # 1.5:1，适合双栏排版
>     quality="high",
>     n=1,
> )
> # gpt-image-1 returns base64 in resp.data[0].b64_json
> # dall-e-3 returns URL in resp.data[0].url
> ```
>
> **风格基调**（每条 prompt 末尾都自动追加，**勿在 prompt 内重复**）：
> *Clean educational illustration style, soft pastel palette consistent with #E8F0F8 / #F4ECE0 / #E6F4EA / #FFF8E1. Flat 2D vector look, no photo-realism. White background. Friendly but professional, suitable for a university textbook. No text in image (text will be overlaid in docx).*
>
> **如何使用以下 prompts**：直接复制每条 prompt 的英文部分给 GPT-Image-1。中文部分仅供你理解用途。

---

## 第 1 章 配套卡通图（12 张，与已生成的概念图配合使用）

### Cartoon 1.1 — AI 寒冬"地下根系"
**用途**：放在 §1.1.1 末尾，强调"寒冬期看似 AI 死亡，实际地下根系仍在生长"。
```
A cross-section illustration of a snowy ground. Above ground: a wilted, bare tree
labeled with abstract symbols suggesting AI (no actual text, just gears, circuits).
Below ground in warm earth tones: vibrant intertwining roots showing continued
growth, with small budding sprouts about to emerge. Symbolizes how AI winters
look like death above ground but research continues underground. Cross-section
view, side perspective, soft pastel colors.
```

### Cartoon 1.2 — 符号主义"规则册子永远写不完"
**用途**：§1.1.1 主线类比"教外星人下棋"。
```
A small green friendly alien sitting at a chess board, looking confused.
Beside the alien is a tall stack of thick rule books being added to by a frustrated
scientist with a quill. The stack reaches the ceiling and a new book is being
written. The chess board has one slightly broken square, and the alien is pointing
at it questioningly. Conveys "rules can never cover every edge case".
Side view, warm muted palette.
```

### Cartoon 1.3 — 统计学习"看 10 万局棋谱学统计直觉"
**用途**：§1.1.2 主线类比"丢棋谱让外星人自学"。
```
The same green alien now sitting cross-legged on a hill of chess game records
(visualized as stacks of paper sheets with chess board patterns). The alien has
glowing brain visualization showing pattern recognition. Books are replaced by
data piles. One chess board floats above with a brain-cloud showing it's
"learning patterns" instead of "applying rules". Bright but soft palette.
```

### Cartoon 1.4 — 深度学习"层次化特征自动涌现"
**用途**：§1.1.3，可视化 CNN 的层级特征。
```
A vertical pipeline visualization. At the bottom: raw pixel grid (small colored
squares). Moving up through layers: edges, then textures, then object parts
(eye-like shapes, ear-like shapes), then complete object (a cat face). Each
layer represented as a horizontal band with abstract neural connections between.
Like a building of abstraction. Soft pastel colors, vertical orientation.
```

### Cartoon 1.5 — 基础模型"通用大脑 + 多个 adapter"
**用途**：§1.1.4 解释 Foundation Model 适配多任务。
```
A large soft glowing brain in the center labeled as "Foundation Model" abstractly
(use gear icon, not text). Around it: multiple small modules connecting via
plug-shaped connectors, each module visualized with a tiny icon suggesting a
different task domain (medical cross, legal scales, code brackets, music notes,
camera). Conveys "one big brain, many small task adapters". Hub-and-spoke layout.
```

### Cartoon 1.6 — LLM 的"涌现"如同水加热到 100 度
**用途**：§1.1.4 + §7.5 涌现能力。
```
Split panel: Left shows a thermometer at 99°C with calm flat water. Right shows
the same thermometer at 100°C with vigorous bubbling and steam. Below: a curve
chart shows discrete jump at 100°C. Conveys "phase transition" / emergence as
function of scale. Educational, clean. Soft warm-cool palette transition.
```

### Cartoon 1.7 — 概念套娃 (AI > ML > NN > DL > FM > LLM)
**用途**：§1.2，作为 Fig 1.2 的卡通辅助。
```
Six russian nesting dolls of decreasing size, lined up from largest to smallest.
Each doll has an abstract icon representing its concept (no text):
- Largest: a generic robot face (AI)
- Next: a magnifying glass over data (ML)
- Next: interconnected dots (NN)
- Next: stacked layers (DL)
- Next: a glowing crown (FM, signifying foundation)
- Smallest: speech bubble (LLM)
Soft pastel palette, neat horizontal alignment.
```

### Cartoon 1.8 — 学习知识树"建房子从地基开始"
**用途**：§1.3 知识依赖。
```
A multi-story building under construction, cross-section view. Foundation
underground labeled abstractly with math symbols (∑, ∫). First floor: simple
ML icons (decision tree). Second floor: neural network icons. Third floor:
Transformer-like multi-head visualization. Fourth floor: glowing brain
(LLM/Agent). A small worker icon stands on the foundation, looking up.
Conveys "can't start construction from the 5th floor". Clean architectural style.
```

### Cartoon 1.9 — 数据飞轮
**用途**：§1.4 历史 box 中的"特斯拉数据飞轮"。
```
A large turbine/flywheel rotating, surrounded by four arrow segments forming a
continuous loop: a small car icon (data collection), a brain icon (training),
a rocket icon (deployment), a microscope icon (monitoring). The flywheel
visibly speeds up the more cycles complete. Background hints at scale: small
icons at start, large icons after rotations. Conveys "compound moat".
```

### Cartoon 1.10 — AI 系统的"汽车类比"
**用途**：§1.4 主线类比"模型只是发动机，需要整车"。
```
Cross-section of a stylized car. Engine block labeled with neural network
texture (the "model"). Other labeled components abstractly: dashboard (monitoring),
fuel tank (data), brakes (safety/governance), GPS (evaluation), wheels (deployment).
Side view, technical-illustration style with subtle pastel coloring.
```

### Cartoon 1.11 — 论文三遍法"图书管理员筛选"
**用途**：§1.5.1 主线类比。
```
A friendly librarian at a desk. In front: a tall incoming stack of 100 papers.
The librarian sorts them into three trays labeled abstractly:
- A large tray (most papers, quick scan symbol)
- A medium tray (selected papers, magnifying glass symbol)
- A small tray (deep study, brain + lightbulb symbol)
Conveys "10% read deeply, 1% truly mastered". Cozy library palette.
```

### Cartoon 1.12 — 历史循环 = "换皮怪"
**用途**：§1.5.3 + Fig 1.8 配合。
```
Five cartoon "monsters" in a row, each with a clearly different outer skin/costume
but with the SAME core inside (shown via cross-section bubble). The skins
represent: 1) old expert system (gears), 2) statistical learning (charts),
3) shallow deep nets (boxes), 4) modern LLM (chat bubble), 5) agent
(robot arm). The shared core is a small flame labeled abstractly as "brittleness".
Conveys "old failure modes in new costumes".
```

---

## 第 2-16 章卡通图（建议清单，每章 2 张）

> 后续 session 完成深做时按需绘制。这里列出每章最需要"intuition pump"的两个场景。

### 第 2 章 数学基础
- **C2.1**: 张量像"数据房间"——3D 立方体被切片，每片是矩阵；
- **C2.2**: 梯度像"指南针"——人站在山坡上，指南针指向最陡上坡方向。

### 第 3 章 优化
- **C3.1**: SGD 像"醉酒的下山者"——蒙眼的人在山上随机迈步，最终也能下到谷底；
- **C3.2**: Adam 像"带记忆的下山者"——同一个人但带着记忆球（动量）和地图（自适应学习率）。

### 第 4 章 经典 ML
- **C4.1**: SVM 间隔像"两边都贴着栏杆的最宽通道"；
- **C4.2**: 随机森林像"投票委员会"——5 个不同的小法官投票决定一个案子。

### 第 5 章 神经网络
- **C5.1**: 神经元像"加权投票机"——多个输入按权重投票决定是否激活；
- **C5.2**: 反向传播像"流水线倒查责任"——产品出错时，从终端往源头追责。

### 第 6 章 深度学习架构
- **C6.1**: CNN 卷积像"滑动放大镜"——一个特征探测器在图像上滑动找匹配；
- **C6.2**: LSTM 门像"水管阀门"——遗忘门关掉历史水流，输入门放新水进入。

### 第 7 章 Transformer
- **C7.1**: 自注意力像"班级讨论"——每个学生（token）同时倾听所有人发言，决定听谁的权重；
- **C7.2**: 多头注意力像"多组小组讨论后汇总"——一群学生分成多个小组各自讨论，最后合并意见。

### 第 8 章 训练对齐
- **C8.1**: SFT 像"师徒制"——师傅示范，徒弟模仿；
- **C8.2**: RLHF 像"人类评委打分的烹饪比赛"——厨师做菜，人类品尝打分，厨师据此改进。

### 第 9 章 前沿效率
- **C9.1**: MoE 像"医院分诊"——每个病人（输入）被路由到合适的专科医生（专家）；
- **C9.2**: 量化像"用 RGB 8 位代替 24 位"——降低精度换速度和容量。

### 第 10 章 RAG / Agent
- **C10.1**: RAG 像"开卷考试"——LLM 不再凭记忆答题，先查资料再回答；
- **C10.2**: 智能体闭环像"侦探破案"——观察现场（感知）、推理（规划）、收集证据（行动）、复盘（反思）。

### 第 11 章 多模态
- **C11.1**: CLIP 像"图文配对游戏"——把对的图文卡片配在一起；
- **C11.2**: Diffusion 像"雕塑家从大理石中找出形状"——从噪声中逐步去噪显现出图像。

### 第 12 章 生成模型
- **C12.1**: VAE 像"压缩-解压"——先把图像压成小数字，再从小数字恢复；
- **C12.2**: GAN 像"造假者 vs 鉴定师对抗"——造假者越造越真，鉴定师越练越敏锐。

### 第 13 章 RL / 具身
- **C13.1**: Bellman 方程像"递归思考"——当前价值 = 即时奖励 + 折现未来价值；
- **C13.2**: Sim-to-real 像"游戏练习 vs 实战"——在游戏里练熟的招在真实战场不一定管用。

### 第 14 章 MLOps
- **C14.1**: 数据并行 vs 张量并行像"工厂流水线 vs 流水线工位再分工"；
- **C14.2**: KV Cache 像"考试时把已算过的中间结果写在草稿纸上"。

### 第 15 章 评测安全
- **C15.1**: 对抗样本像"伪装色"——一只熊猫加了极细噪声就被分类成长臂猿；
- **C15.2**: SAE 字典学习像"显微镜"——把神经元里的复合特征拆成单概念。

### 第 16 章 应用未来
- **C16.1**: AI for Science 像"自动化实验室"——AI 当 PI，自动设计-跑实验-收数据-改假设；
- **C16.2**: 未来 10 年开放问题像"7 座未登顶的山"。

---

## 生成完成后的命名约定

把生成的 PNG 按以下规范放置：

```
figures/png/cartoon/
├── cartoon_1_1_winter_roots.png
├── cartoon_1_2_alien_chess_rules.png
├── ...
├── cartoon_2_1_tensor_room.png
├── cartoon_2_2_gradient_compass.png
└── ...
```

下一个 session 你只需告诉我 "已生成 cartoon 1.1-1.12"，我就能把它们插入到 docx 对应位置。
