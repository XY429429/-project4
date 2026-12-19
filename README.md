# 项目 4：NumPy 图文编码与检索（OpenCLIP ViT-B/32 双塔）

本项目在**只使用 NumPy、Pillow 与 Python 标准库**（不导入 PyTorch / OpenCLIP，无需 GPU、无需联网）的条件下，完成微调后 OpenCLIP ViT-B/32 图文双塔的完整前向推理、相似度计算与对称对比损失：

```
图像 [B, 3, 224, 224] ── 图像塔（ViT-B/32, 12 层, 宽 768, 12 头）──▶ 单位向量 I [B, 512]
文本 tokens [B, 77]  ── 文本塔（因果 Transformer, 12 层, 宽 512, 8 头）──▶ 单位向量 T [B, 512]
                                       │
        S = I·Tᵀ [N, M]  ──▶  rank() 稳定排序 ──▶ Top-K 图文检索
        logits = S·exp(logit_scale)  ──▶  对称 InfoNCE 损失（图像→文本 + 文本→图像）
```

课程初始包在 `image_encoder.py`、`text_encoder.py`、`clip.py` 中留下 **9 组 TODO（TODO-01 至 TODO-09，共 45 处）**，本人已全部实现；预处理、LayerNorm/GELU/因果掩码、权重加载与 `test.py` 检查框架保持课程原样。

**报告：** [`report/项目4_实验报告_谢宇_2025681026.pdf`](report/项目4_实验报告_谢宇_2025681026.pdf) · **LaTeX 源码：** [`report/main.tex`](report/main.tex) · **Overleaf 压缩包：** [`report/overleaf_project.zip`](report/overleaf_project.zip)

---

## 我的实现（报告与插图中的红色部分）

| TODO | 位置 | 内容 | 输出形状 |
| --- | --- | --- | --- |
| **TODO-01** | `ImageEncoder.patchify` | `reshape(B,3,7,32,7,32)` → `transpose(0,2,4,1,3,5)` → 行优先展平 49 个 patch，每个按 `(C,32,32)` 排列 | `[B, 49, 3072]` |
| **TODO-02** | `MultiHeadAttention.split_heads` | `reshape(B,L,H,64)` → `transpose(0,2,1,3)`，把头轴移到 token 轴之前 | `[B, H, L, 64]` |
| **TODO-03** | `MultiHeadAttention.__call__` | 合并 QKV 投影 `x @ W_qkv.T + b`；切分 Q/K/V；`QKᵀ/√64`；因果掩码（给定）；减行最大值、`exp`、归一化；`P @ V`；合并多头；输出投影 | `[B, H, L, L] → [B, L, D]` |
| **TODO-04** | `TransformerBlock.__call__` | Pre-LN：`x + Attn(LN1(x))`；`x + GELU(LN2(x) W1ᵀ + b1) W2ᵀ + b2`（两条残差） | `[B, L, D]` |
| **TODO-05** | `ImageEncoder.embed` | 无偏置 patch 投影 `patches @ patch_weight.T`（3072→768）；前拼 CLS；广播加 `position[50,768]` | `[B, 50, 768]` |
| **TODO-06** | `ImageEncoder.__call__` | `pre_norm` → 12 层（`causal=False`）→ 取 CLS `x[:,0]` → `post_norm` → `@ visual.proj[768,512]` → L2 单位化（下限 1e-12） | `[B, 512]` |
| **TODO-07** | `TextEncoder.__call__` | 12 层因果编码（`causal=True`）→ `ln_final`（给定）→ 循环找每行第一个 EOT=49407 → 取出并堆叠 → `@ text_projection[512,512]` → L2 单位化（给定） | `[B, 512]` |
| **TODO-08** | `CLIP.similarity` | `images @ texts.T`：单位向量点积即余弦相似度 | `[N, M]` |
| **TODO-09** | `CLIP.contrastive_loss` | `logits = S * exp(logit_scale)`（scale=100）；对 `logits` 与 `logits.T` 两个方向：减行最大值 → exp → 行求和 → `math.log(sum) - shifted[i,i]` → 行平均；两方向取平均并返回 Python `float` | 标量 |

每一步都保留了原英文 Step 注释，并补充了说明性注释（形状变化、权重布局、数值稳定性等）。仅三处 TODO 权重布局需要特别小心：

- `in_proj_weight` / `mlp.c_fc.weight` / `mlp.c_proj.weight` / `out_proj.weight` 为 PyTorch 线性层的 `[out, in]`，前向时用 `W.T`；
- `visual.proj` `[768,512]` 与 `text_projection` `[512,512]` 已经是 `[in, out]`，**不要转置**；
- 该检查点**没有 padding-key mask**，文本塔靠因果掩码让 EOT 位置只看到 `0..i`，从而不受右侧 PAD=0 影响；池化取**第一个 EOT=49407** 位置。

报告中的插图（`report/figures/architecture.pdf`、`results.pdf`，由 `make_figure.py` 生成）用**红色**标出了以上本人实现的部分。

---

## 检查结果

环境：Python 3.14.6，NumPy 2.4.6，Pillow 12.3.0，CPU，全程 float32；无网络。完整检查约 11 秒（加载权重 0.48 s、每张图片约 0.50 s、每条文本约 0.51 s）。

```bash
python -B test.py --check
```

```
PASS: image/text embeddings agree with teacher FP32 reference
PASS: symmetric CLIP loss = 1.2921942248535493e-05
T2I-01 PASS For Naomi Watts, Art Is Like a Tattoo. She Explains How.
T2I-02 PASS Celebrating America, Scoop by Frosty Scoop
T2I-03 PASS Was Mary Todd Lincoln Driven 'Mad' by a Vitamin Deficiency?
T2I-04 PASS Millennial Moms-to-Be Don't Hide the Bump
T2I-05 PASS Using the Airbnb Model to Protect the Environment
I2T-01 PASS The Athletic Lays Off 8 Percent of Staff
I2T-02 PASS Weekend Auto Calendar: Pebble, Pebble Everywhere
I2T-03 PASS In Chengdu, Finding Peace in Parks and Heat in Cuisine
I2T-04 PASS Met Museum Plans Michelangelo Exhibition
I2T-05 PASS Preserving the Past for Museum Visitors of the Future
Passed 10/10 curated examples; 10 candidates; this is not dataset accuracy.
```

| 检查项 | 形状 | 实测 | 容差/条件 | 结果 |
| --- | --- | --- | --- | --- |
| BPE tokens 对教师参考 | `[10,77]` | 完全相等 | `array_equal` | PASS |
| 图像嵌入对参考 | `[10,512]` | max abs 3.58e-7，mean abs 6.0e-8，cos ≥ 0.9999999 | atol 5e-5，rtol 5e-4 | PASS |
| 文本嵌入对参考 | `[10,512]` | max abs 2.63e-7，mean abs 4.4e-8，cos ≥ 0.9999999 | atol 5e-5，rtol 5e-4 | PASS |
| 对称对比损失 | 标量 | 1.2921942248535493e-05 | 有限且 ≥ 0 | PASS |
| 文搜图 Top-1 | 5 个查询 | 5/5 | 正确文章排第一 | PASS |
| 图搜文 Top-1 | 5 个查询 | 5/5 | 正确文章排第一 | PASS |

补充数据（`results/demo_metrics.json`、`results/demo_similarity.npy`）：10×10 相似度矩阵对角线 0.7432–0.8119（均值 0.7822），非对角线 0.4216–0.6789（均值 0.5475），最小对角余量 +0.096（第 10 对）。这 10 个案例是精选演示，不代表完整数据集的准确率。

完整日志见 [`results/check.log`](results/check.log)。

---

## 快速开始与复现

```bash
git clone https://github.com/XY429429/-project4.git
cd ./-project4                 # 目录名以 - 开头，需要加 ./ 前缀
python -m pip install -r requirements.txt      # numpy>=1.24, Pillow>=10
# 把课程附件提供的 openclip.npz（613 MB）复制到仓库根目录
python -B test.py --check                      # 与教师 FP32 参考比对 + 十个精选案例
```

> 如果 `python` 不可用或缺少依赖，请改用已安装 NumPy/Pillow 的解释器（如 Anaconda 或新建的虚拟环境）。

其它命令行用法（在仓库根目录执行）：

```bash
python -B test.py --text "a person riding a bicycle"               # 文搜图：打印最佳图片路径
python -B test.py --image "demo_data/images/n24_017ea726-ccc3-5ace-840d-11dac408bbea.jpg"  # 图搜文
python -B test.py --text "a basketball player" --output results    # 同时导出 01.jpg / 01.txt / results.json
python -B test.py --interactive                                    # 交互模式（直接运行 test.py 等同于此模式）
python -B demo_data/rebuild.py                                     # 离线核对并恢复十条演示数据
```

模型与演示数据按脚本所在目录定位（`Path(__file__).resolve().parent`），因此可以从其他目录用脚本路径启动；`--image` 与 `--output` 的相对路径按当前工作目录解释。

### 大文件说明（为什么需要手动复制 `openclip.npz`）

- `openclip.npz`（613 MB，151,277,313 个 float32 参数 + 48,894 条 BPE merges）与根目录 `data.csv`（20,000 条原始数据记录，约 24 MB，仅保留数据来源、运行不需要）属于课程附件，**不放入 GitHub 仓库**（GitHub 拒绝超过 100 MB 的文件），已由 `.gitignore` 排除。请从课程发放包 `project4-学生版/project4-multimodal-student/` 复制到本仓库根目录。
- 运行与检查所需的全部小文件均已随仓库提交：`demo_data/`（10 张演示图片、`cases.json`、`reference.npz`、`data.csv`、`restore_sources/`、`rebuild.py`）以及全部 Python 模块。

---

## 仓库结构

```text
.
├── README.md                  # 本文件：布局、复现步骤与预期输出
├── README.course.md           # 课程原始说明（保留不动）
├── requirements.txt           # numpy>=1.24, Pillow>=10
├── image_encoder.py           # ★ 图像塔（TODO-01 ~ TODO-06，已补全并加注释）
├── text_encoder.py            # ★ 文本塔（TODO-07，已补全并加注释）
├── clip.py                    # ★ CLIP 相似度、对比损失（TODO-08、09）与 rank
├── preprocess_image.py        # 课程给定：resize / center crop / normalize
├── preprocess_text.py         # 课程给定：clean / tokenize / byte-level BPE → [B,77]
├── helpers.py                 # 课程给定：LayerNorm / GELU / attention_weights / unit_vector
├── test.py                    # 课程给定：命令行入口、参考比对、十案例检查
├── demo_data/                 # 课程给定：十条演示数据与教师 FP32 参考
│   ├── images/                #   10 张演示图片
│   ├── cases.json             #   5 个文搜图 + 5 个图搜文案例
│   ├── reference.npz          #   tokens[10,77]、image_embeddings[10,512]、text_embeddings[10,512]
│   ├── data.csv, rebuild.py, restore_sources/, README.md
├── results/
│   ├── check.log              # test.py --check 的完整输出
│   ├── demo_metrics.json      # 误差、损失、余量、耗时等实测指标
│   └── demo_similarity.npy    # 10×10 余弦相似度矩阵 float32
└── report/
    ├── main.tex               # 深圳大学实验报告模板（XeLaTeX），正文 4 页
    ├── main.pdf               # 本地编译结果（封面 + 正文 4 页 + 批阅页）
    ├── 项目4_实验报告_谢宇_2025681026.pdf
    ├── overleaf_project.zip   # 上传 Overleaf 即可编译
    └── figures/
        ├── architecture.pdf/.png   # 图 1：双塔 + Transformer 块 + 共享空间（红色=本人实现）
        ├── results.pdf/.png        # 图 2：10×10 相似度热图与 Top-1 余量
        └── make_figure.py          # 两张图均由代码生成，可复现
```

带 ★ 的三个文件是本人补全的模块；其余为课程提供、保持原样。

---

## 报告与 Overleaf

报告使用 [SZU Experiment Report Template](https://github.com/ChaoFan996/Experiment-Report-Template-SZU)（官方封面、Objectives / Overview / Implementations / Results / Discussion 结构与批阅页），使用 **XeLaTeX** 编译，中文宏包为 `xeCJK`（模板字体 `Noto Serif CJK SC`，本地缺失时自动回退到 `SimSun`）。

- 正文 **4 页**（不含封面与批阅页，满足“报告少于 5 页”的要求）；
- 图 1 为完整双塔结构插图，**本人实现的部分（TODO-01 至 TODO-09）以红色标出**；正文各小节另有红色中文说明，表 1 结果列为红色；
- 在 Overleaf 中使用方法：上传 `report/overleaf_project.zip`（或整个 `report/` 目录）→ 在 Menu 中把 Compiler 设为 **XeLaTeX** → 编译 `main.tex`。

---

## 提交检查清单

- [x] 代码：`image_encoder.py`、`text_encoder.py`、`clip.py` 完成 TODO-01 至 TODO-09（45 处）
- [x] 充分注释：每个 TODO 步骤均有英文说明注释，未改动课程给定代码
- [x] README：本文件（环境、复现命令、预期输出、目录结构）
- [x] 结果：`results/check.log`、`demo_metrics.json`、`demo_similarity.npy`
- [x] 报告：`report/main.pdf`（正文 4 页），含红色标注与结构插图
- [x] Overleaf 源码：`report/main.tex`、`report/figures/`、`report/overleaf_project.zip`
- [x] GitHub 仓库：<https://github.com/XY429429/-project4>

## GitHub

仓库地址：<https://github.com/XY429429/-project4>

```bash
git add .
git commit -m "Describe the change"
git push
```

`.gitignore` 排除了 `.venv/`、`__pycache__/`、`.idea/`、LaTeX 编译中间产物，以及课程大文件 `openclip.npz` 与根目录 `data.csv`（`demo_data/data.csv` 仍然保留在仓库中）。
