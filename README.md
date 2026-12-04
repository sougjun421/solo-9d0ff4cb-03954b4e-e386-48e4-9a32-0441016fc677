# 长短文档拼接组批试验台（Flask + NumPy 单头因果注意力）

针对“长短文档混在一批训练，短文补齐后多算不少位置”的问题，本项目提供一个可在网页上
操作的**拼接组批（packing）对照实验台**：

- 在网页填入**多篇整数词元序列**和**每个微批的词元上限 `cap`**；
- 按输入顺序把多篇短文**贪心拼进同一输入行**，每行总词元 ≤ `cap`；
- 任何**单篇长度超过 `cap` 都会明确提示“请调大上限”**（不截断）；
- 每篇位置**从 0 重新起算**，用“同篇 + 篇内因果”块掩码保证**注意力不跨篇、
  下一词元预测不跨篇**；
- 整组只做**一次**参数更新；损失按**实际参与预测的词元**全局平均，尾批更短也同口径；
- 用**同一初始权重逐篇计算**作参照，拼接跑法的单步更新与参照在浮点误差内一致；
- 网页对照三种跑法（补齐基线 / 拼接组批 / 逐篇参照）**各算了多少个注意力分数**，
  并给出**更新后参数的最大绝对差**与边界泄漏自测；
- 提供 `Dockerfile` + `docker-compose.yml`，`docker compose up --build` 即可启动。

技术栈：Python 3.11、Flask 3、NumPy 2（float64 实跑）、gunicorn；前端为原生
HTML/CSS/JS（无外部 CDN，离线可用）。

---

## 1. 快速启动

### 方式 A：Docker Compose（任务指定方式）

```bash
cd /workspace
docker compose up --build
# 浏览器打开 http://localhost:8000/
```

`docker-compose.yml` 会构建镜像 `packlab-experiment:1.0.0`，把容器 8000 端口
映射到宿主 8000，并带 `/api/health` 健康检查。打开页面后会自动载入内置的
混合长短示例并运行一次完整对照。

如需改宿主端口：把 `ports` 改成 `"8080:8000"`，访问 `http://localhost:8080/`。

### 方式 B：本地虚拟环境（无 Docker 时用于自测）

```bash
cd /workspace
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m packlab.web          # 监听 0.0.0.0:8000
# 或：.venv/bin/gunicorn -w 1 -b 0.0.0.0:8000 packlab.web:app
```

### 自测与命令行复现

```bash
.venv/bin/python -m pytest tests/ -q     # 40 项自测（边界 / 不等长微批 / 接口）
.venv/bin/python scripts/demo.py         # 命令行打印同一份对照报告
node --check packlab/static/app.js       # 前端脚本语法检查
```

---

## 2. 网页怎么用

1. 文本框中**每行一篇**整数词元序列，词元用空格、逗号、中文逗号或方括号分隔均可，
   例如：

   ```text
   1 2 3 4 5 6 7 8
   10 11 12
   20 21 22 23 24
   28 29
   31
   ```

2. 设置 **每个微批的词元上限**（默认 12）、词表大小 `V`（默认 32，词元 id 必须
   `0 ≤ id < V`）、学习率（默认 0.1）、随机种子（默认固定值，保证可复现）。
3. 点 **▶ 运行对照实验**（或 `Ctrl/Cmd+Enter`）。也可点 **填入混合长短示例** /
   **填入单篇超限示例**（后者会自动运行并展示“请调大上限”错误）。
4. 结果区包含：
   - 通过/失败横幅与**更新后参数最大绝对差**；
   - 统计卡片：篇数、实际预测词元数、拼接行数与尾批长度；
   - **组批计划图**：每行一个虚线框，不同颜色色块代表不同文档，斜纹带是跨篇边界，
     最后一行标注“尾批较短”与利用率；
   - **注意力分数对照表 + 条形图**：三种跑法的实算 QK 元素数、掩码后保留对数、
     被掩码元素数、相对补齐的节省比例；
   - **单步更新一致性表**：`max|ΔW_out|`、`max|Δb_out|`、合并 `max|Δ参数|`、
     梯度/隐藏态/logits 差异、损失差，以及三种跑法的损失；
   - **拼接边界自测**：每个拼接行的跨篇注意力权重最大值（严格为 0）与目标顺序核对。

### HTTP API

`POST /api/run`，支持 JSON 或表单：

```json
{
  "text": "1 2 3\n4 5 6 7\n",
  "cap": 8,
  "vocab_size": 32,
  "lr": 0.1,
  "seed": 20261204
}
```

也支持结构化输入 `"sequences": [[1,2,3], [4,5,6,7]]`（或字符串行数组
`["1 2 3", "4, 5"]`）。成功返回 `200` 与完整对照 JSON；单篇超限时返回
`400 {"ok": false, "error_type": "packing", "error": "…单篇放不下，请调大上限（将 cap 调到至少 N）…"}`。
另有 `GET /`（页面）、`GET /api/health`、`GET /api/example`。

核心 JSON 字段：`comparison.packed_vs_per_doc.max_abs_diff_params`（任务要求的
最大绝对差）、`comparison.headline_max_abs_diff`、
`comparison.within_tolerance`（容差 `1e-8`）、
`comparison.score_counts.{padded,packed,per_doc}`、
`boundary_checks`、`packing.rows`、`methods.*.updated_head`（三套更新后参数）。

---

## 3. 实现内容

### 3.1 数值模型（`packlab/core.py`，纯 NumPy float64 实跑）

- 固定小模型：`d_model = 8` 单头注意力；词嵌入 `E (V×d)`（种子随机，`σ=0.1`，
  **冻结**）+ 标准正弦位置编码（**按篇内局部位置**查表，每篇位置 0 起算）；
  `Wq/Wk/Wv/Wo (d×d)` 由固定种子初始化并**冻结**；注意力缩放 `1/√d`，
  行稳定 softmax。
- **唯一训练对象是词元预测层** `W_out (d×V)` 与偏置 `b_out (V)`，初始值由同一
  种子生成；三条跑法共享同一份初始权重，运行中不原地修改。
- 下一词元预测口径：长度 `L` 的一篇在位置 `0..L-2` 的隐藏态预测
  `tokens[1..L-1]`，共 `L-1` 个有效预测位置；每篇末位不预测下一篇首词。
- 损失 = 全部有效预测位置交叉熵的**全局算术平均**；解析梯度
  `dZ = (softmax(logits) − onehot(y)) / M`，`∂L/∂W_out = Hᵀ dZ`，
  `∂L/∂b = Σ dZ`；随后整组执行**一次** SGD：`W ← W − lr·∇W`。

### 3.2 组批（`packlab/packing.py`）

- 确定性 **next-fit 贪心**：按输入顺序，当前行能放下就拼入（`当前长度 + L ≤ cap`），
  否则封存当前行、用该篇开新行；行内记录每篇的 `doc_index/start/length`。
- `L > cap` 立即抛 `PackingError`，消息包含篇号、实际长度、上限和“请调大上限
  （cap 至少调到 L）”，绝不截断。
- 尾批即最后一个拼接行，长度可小于 `cap`；损失分母是所有行/篇的有效预测位置
  总数，尾批按真实词元数贡献。

### 3.3 三种跑法与分数计数口径

| 跑法 | 执行结构 | 实算 QK 分数元素（`computed_qk_entries`） |
|---|---|---|
| `per_doc` 逐篇参照 | 每篇独立 `L×L`，上三角因果掩码 | `Σ Lᵢ²` |
| `packed` 拼接组批 | 每个拼接行稠密 `R×R`，掩码 = `同段 ∧ 局部因果` | `Σ Rⱼ²` |
| `padded` 补齐基线 | 每篇独立成行、右侧补 0 到 `cap`，屏蔽未来与补位键 | `N·cap²` |

另给 `surviving_pairs`（掩码后 softmax 实际加权的分数对数）：逐篇与拼接均为
`Σ Lᵢ(Lᵢ+1)/2`——这正是“拼接不改变有效注意力、只消除补齐浪费”的数学体现；
稠密拼接行会把**跨篇 QK 元素也先算出来再用块掩码置零**（本实验如实计入
`ΣRⱼ²`），若改成段内稀疏注意力则拼接的实算量与逐篇完全相同。页面表格与说明
同时展示两个口径，避免把“掩码掉的计算”误当成“没算”。

### 3.4 等价性与边界保证

拼接行前向中：位置索引取篇内局部位置；掩码矩阵 `allowed = (seg_id[:,None] ==
seg_id[None,:]) & (local_pos[:,None] >= local_pos[None,:])`。因此：

- 跨篇 query-key 分数被置 `-inf`，softmax 后注意力权重**严格为 0**（测试直接断言）；
- 预测目标按段切片 `row_tokens[start+1 : end]`，不可能读到下一篇；
- 三条路径收集的预测行按“篇序 + 篇内位置”同序拼接，损失/梯度归约顺序一致；
- 对照指标包含更新后 `W/b`、梯度、预测隐藏态、初始 logits、损失的最大绝对差，
  判定容差 `1e-8`。

### 3.5 Web 与工程

- `packlab/web.py`：Flask 应用工厂 + `/`、`/api/health`、`/api/example`、
  `/api/run`；`LabError` 系列转 400 中文 JSON，其余异常转 500；请求体限 2 MiB；
  JSON 直出 UTF-8 中文。
- 前端 `packlab/templates/index.html` + `packlab/static/{app.js,styles.css}`：
  原生实现，首屏自动跑示例，含组批色块图、CSS 条形图、对照表与边界卡片。
- `Dockerfile`（python:3.11-slim-bookworm，固定依赖版本，gunicorn 单 worker
  4 线程，HEALTHCHECK）、`docker-compose.yml`（端口映射、健康检查、重启策略）、
  `.dockerignore`、`.gitignore`、`requirements.txt`。
- `tests/test_packlab.py`（40 项 pytest）与 `scripts/demo.py`（命令行报告）。

---

## 4. 实测结果（本环境真实运行记录）

环境：Debian 12 容器、Python 3.11.2、NumPy 2.2.6、Flask 3.1.1、gunicorn 23.0.0、
Node v22.23.4（仅用于 DOM 冒烟）；16 CPU / 32 GB。

### 4.1 自动化自测：40 项全部通过

```text
$ .venv/bin/python -m pytest tests/ -q
........................................
40 passed in 0.7x s
```

覆盖：文本/JSON 解析与越界提示；拼接的合并、next-fit 拆分、恰好放满、
短尾批、不等长微批 `[3,5,2,4]@cap8 → 行长 [8,6]`、单篇超限报错；
拼接注意力跨篇块严格为 0 与篇内因果；预测目标不跨篇；**8 组随机长短/维度
用例（含 d=16/32、cap 很小、长度 1 的篇）拼接 vs 逐篇更新差 < 1e-8**；
全局 token 平均损失公式；单次 SGD 更新公式与初始权重不被改写；三套分数计数
公式；确定性；Flask 页面/健康/示例/API 正常与 400 路径。

### 4.2 内置示例（长度 `[8,3,5,2,1]`，`cap=12`，种子固定）

组批计划：

- 微批 1：行长度 **11/12**（篇1 L=8 + 篇2 L=3），利用率 92%；
- 微批 2（尾批）：行长度 **8/12**（篇3 L=5 + 篇4 L=2 + 篇5 L=1），利用率 67%。

注意力分数计数（`scripts/demo.py` 实跑输出）：

| 跑法 | 实算 QK 元素 | 掩码后保留对 | 被掩码 |
|---|---:|---:|---:|
| 补齐组批（每篇补齐到 12） | **720** | 186 | 534 |
| 拼接组批 | **185**（11²+8²） | **61** | 124 |
| 逐篇参照 | **103**（ΣL²） | **61** | 42 |

拼接相对补齐**少实算 535 个 QK 元素，节省 74.31%**；拼接与逐篇的有效分数对
都是 61。

单步更新核对（lr=0.1，14 个有效预测词元，损失均为 `3.458646`）：

```text
拼接 vs 逐篇: max|ΔW| = 0.000e+00   max|Δb| = 0.000e+00
              max|Δ参数| = 0.000e+00   max|ΔH| = 0   max|Δlogits| = 0
补齐 vs 逐篇: max|Δ参数| = 0.000e+00
跨篇注意力权重全局最大值 = 0（严格为 0: True）
预测目标均为篇内下一词元 = True
```

默认小矩阵下三条路径在 NumPy/OpenBLAS 上甚至得到**逐位相同**的更新。

### 4.3 更大规模探查（随机用例，float64）

| 用例 (n, cap, V, d) | 行结构 | 实算分数 补齐/拼接/逐篇 | 拼接-逐篇 max\|Δ参数\| |
|---|---|---|---:|
| (4,16,32,8)，长度 [6,10,11,12] | 3 行 | 1,024 / 521 / 401 | `1.7e-18` |
| (6,24,64,16) | 5 行 | 3,456 / 1,929 / 1,689 | `1.7e-18` |
| (8,32,64,32) | 6 行 | 8,192 / 3,232 / 2,944 | `6.9e-18` |
| (10,48,128,16) | 8 行 | 23,040 / 8,474 / 7,522 | `2.7e-20` |
| (3,64,128,32) | 2 行 | 12,288 / 2,650 / 1,662 | `6.9e-18` |

隐藏态差异约 `1e-16`（机器 epsilon 量级），更新参数差异稳定在 **`1e-17` 以下**，
远严于 `1e-8` 容差。

### 4.4 HTTP 与页面实测

- 以与容器相同的命令
  `.venv/bin/gunicorn -w 1 --threads 4 -b 0.0.0.0:8000 packlab.web:app`
  启动：`GET /api/health → 200`；`GET / → 200`（含中文标题与脚本引用）；
  `/static/app.js → 200`（15,947 B）、`/static/styles.css → 200`；
  Dockerfile 里的 HEALTHCHECK 单行命令实测退出码 0。
- `POST /api/run` 示例返回 `200`，JSON 中计数 `{padded:720, packed:185, per_doc:103}`、
  `within_tolerance=true`、`headline_max_abs_diff=0.0`、尾批 `tail_row_length=8`。
- 超限请求（10 词元 / cap=8）返回 `400`，响应为**未转义 UTF-8 中文**：
  `第 1 篇序列有 10 个词元，超过每个微批的词元上限 8；单篇放不下，请调大上限（将 cap 调到至少 10）…`。
- 用 jsdom 加载真实页面并执行 `app.js`、对接运行中的服务做 DOM 冒烟：
  **23 项检查全部 PASS**（首屏自动渲染判定横幅/统计卡/2 个计划行/5 个色块/
  3 条边界带/3 行分数表/8 行等价表/边界卡片；点“单篇超限示例”出现含“调大上限”
  的错误且隐藏结果区；示例按钮回填正确）。`node --check app.js` 通过。
- `docker-compose.yml` 通过 YAML 解析与结构检查（service/build/ports/healthcheck
  齐备）；`requirements.txt` 三个固定版本已在 Python 3.11 虚拟环境实际安装并运行。

### 4.5 改动核对

本次为全新增项目（初始 `main` 提交为空树），工作区新增（均未提交，按约定不主动
commit）：

```text
.dockerignore  .gitignore  Dockerfile  docker-compose.yml  requirements.txt  conftest.py
packlab/__init__.py  config.py  tokens.py  packing.py  core.py  web.py
packlab/templates/index.html
packlab/static/app.js  packlab/static/styles.css
tests/test_packlab.py  scripts/demo.py  README.md
```

已核对：`.venv/`、`__pycache__/`、`.pytest_cache/` 均被 `.gitignore` 忽略，
`git status` 只显示上述源码与配置；`python -m compileall` 全部通过。

---

## 5. 余项与已知限制

1. **本沙箱无法实际执行 `docker compose up`**：当前环境本身是一个无 Docker CLI、
   无守护进程、无 `/var/run/docker.sock`、且当前用户无 root/sudo 的容器
   （已全盘查找 `dockerd/docker.sock/docker-compose` 均不存在）。因此 Compose
   的真实镜像构建与启动未在本机跑过；已用等价手段验证：固定依赖版本在
   Python 3.11 实装成功、Dockerfile 的 gunicorn 启动命令与 HEALTHCHECK 命令
   均在本地实跑通过、Compose 文件通过 YAML/结构校验。在带 Docker 的目标环境中
   执行 `docker compose up --build` 即可；若构建时拉取 `python:3.11-slim-bookworm`
   或 PyPI 网络受限，需配置镜像加速。
2. **稠密拼接的分数计数口径**：`packed` 路径按真实 NumPy 稠密 `R×R` 计算，
   跨篇 QK 元素会被计算后掩码（示例中拼接实算 185 > 逐篇 103）；页面同时给出
   “掩码后保留对”（二者均为 61）。这是为了让块掩码与边界产物可直接被测试断言；
   若要把拼接的实算量也压到 `ΣL²`，可把 `packed_row_forward` 改成按段循环调用
   同一注意力原语（数学结果等价，更新差只会更小）。
3. **模型为教学级小模型**：`d=8` 单头、无 LayerNorm/FFN/残差，注意力参数与
   嵌入全部冻结，只做**一次**预测层 SGD；网页不开放多步训练与模型导出。
   这些是题目“只训练词元预测层、单步更新核对”的刻意范围。
4. **规模保护**：单方法 QK 实算元素超过 2500 万、篇数超过 64、请求体超过 2 MiB
   时返回友好 400/413；超大输入请减小 `cap` 或拆分批次。
5. 服务为单 worker 的实验页，无鉴权、无持久化、无多用户隔离，不适合直接公网
   部署；`restart: unless-stopped` 仅为本地试验便利。
6. 前端 DOM 冒烟使用 jsdom + Node fetch（非真实浏览器），未做截图/视觉回归；
   页面使用系统字体与原生 CSS，无外部资源依赖。
