# 基于 NumPy 的图文多模态检索实验

作者：董家豪  
课程：Python 程序设计  

## 1. 实验目的

本项目依据课程提供的 Step 说明，使用 NumPy 完成 CLIP（OpenCLIP ViT-B/32）图像编码、文本编码、图文相似度计算和对比损失。实验保留了课程原有的九组 TODO，完成后用教师 FP32 参考结果和十个精选案例进行检查。

## 2. 环境与文件准备

- Python 3.9 或更新版本
- NumPy、Pillow（见 `requirements.txt`）
- 无需 GPU
- 运行模型前，需要把课程提供的 `openclip.npz` 放在项目根目录，与 `clip.py` 同级。本 GitHub 代码包没有包含该约 613 MB 的权重文件。
- 默认检查与示例检索使用 `demo_data/` 中的十个精选案例、图片和参考文件。完整图库模式还需要课程原始 `data.csv` 及其对应图片；这些完整数据未放入公开代码包。

项目主要文件：

```text
project4-multimodal-student/
├── clip.py                 # CLIP 相似度、双向对比损失
├── image_encoder.py        # 图像编码器与 Transformer
├── text_encoder.py         # 文本编码器与 EOT 池化
├── preprocess_image.py     # 图像预处理
├── preprocess_text.py      # 文本分词与 BPE 预处理
├── helpers.py              # NumPy 基础辅助运算
├── test.py                 # 检查、检索与交互入口
├── requirements.txt
└── demo_data/              # 十个精选案例、图片与 FP32 参考结果
```

## 3. 安装与运行

在 Windows PowerShell 中进入项目根目录，然后执行：

```powershell
py -m pip install -r requirements.txt
py -B test.py --check
```

检查图片检索文本：

```powershell
py -B test.py --text "a panda"
```

检查指定图片对应的文本：

```powershell
py -B test.py --image "demo_data/images/n24_017ea726-ccc3-5ace-840d-11dac408bbea.jpg"
```

启动交互模式：

```powershell
py -B test.py --interactive
```

交互模式中可以输入文字，例如 `a panda`；也可以输入 `image: demo_data/images/n24_017ea726-ccc3-5ace-840d-11dac408bbea.jpg`。输入 `q` 退出。

## 4. 九组 TODO 与主要维度变化

| TODO | 实现内容 | 主要维度变化 |
|---|---|---|
| 01 | 图像切分为 patch | `[B,3,224,224] → [B,49,3072]` |
| 02 | 多头拆分 | `[B,L,D] → [B,H,L,D/H]` |
| 03 | Q/K/V 投影、多头注意力、因果遮罩与 Softmax | 注意力分数 `[B,H,L,L]`，输出 `[B,L,D]` |
| 04 | Pre-Norm Transformer Block、MLP 与残差 | `D → 4D → D` |
| 05 | Patch 投影、CLS 拼接与位置编码 | `[B,49,3072] → [B,50,768]` |
| 06 | 图像 Transformer、CLS 池化、投影与归一化 | `[B,50,768] → [B,512]` |
| 07 | 文本 Transformer、EOT 池化、投影与归一化 | `[B,77] → [B,512]` |
| 08 | 图像与文本向量点积 | `[N,512] × [512,M] → [N,M]` |
| 09 | 图文双向 CLIP 对比损失 | `[B,B] → 标量` |

## 5. 检查结果

运行 `py -B test.py --check` 后，预期看到：

- 图像/文本 embedding 与教师 FP32 参考一致。
- 对称 CLIP loss 约为 `1.2921942248535493e-05`。
- T2I 五例与 I2T 五例全部通过，即 `Passed 10/10 curated examples`。

这十个精选案例用于检查实现与参考结果，不代表模型在完整数据集上的准确率。

图片检索文本的示例：

```text
caption: A panda relaxing at the Chengdu Research Base of Giant Panda Breeding.
headline: In Chengdu, Finding Peace in Parks and Heat in Cuisine
```

## 6. 调试记录

曾使用不存在的占位路径 `demo_data/images/某张图片.jpg` 测试，程序因此报 `FileNotFoundError`。这是输入图片路径不存在导致的；改为项目中真实存在的图片路径后即可继续检索。相对路径以项目根目录为起点。

## 7. 复现注意事项

- 请保留 `demo_data/` 的目录结构，不要移动十个案例图片或参考文件。
- `openclip.npz` 是运行模型所需的课程权重，需从课程原始文件中单独取得并放在项目根目录。
- 公开代码包未包含完整图库数据。没有完整数据时，请运行默认十案例检查，不要使用完整图库模式。
- 项目使用 `py -B` 运行，避免 Python 写入 `.pyc` 缓存文件。