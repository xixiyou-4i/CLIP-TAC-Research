# CLIP 与 TAC 图像聚类实验

这个项目复现 Li 等人在 ICML 2024 发表的 [Image Clustering with External Guidance](https://proceedings.mlr.press/v235/li24aa.html) 中的文本辅助聚类方法。主实验使用 CIFAR-10，扩展实验使用 Tiny ImageNet-200。两组都冻结 CLIP ViT-B/32，训练阶段只更新两个聚类头。

## 结果

表中是随机种子 42、123、2026 的三次均值，单位为 %。ACC 用匈牙利算法匹配簇和类别，NMI、ARI 用原始簇号计算。

| 数据集 | 方法 | ACC | NMI | ARI |
|---|---|---:|---:|---:|
| CIFAR-10 | 纯图像 K-means | 75.21 | 71.33 | 62.67 |
| CIFAR-10 | 单模板图文拼接 | 88.28 | 79.25 | 75.85 |
| CIFAR-10 | 双分支训练，批量 512，第 20 轮 | 91.91 | 83.24 | 83.12 |
| Tiny ImageNet-200 | 纯图像 K-means | 38.11 | 62.58 | 23.26 |
| Tiny ImageNet-200 | 单模板图文拼接 | 44.28 | 66.15 | 27.88 |
| Tiny ImageNet-200 | 七模板图文拼接 | 45.35 | 66.97 | 29.32 |
| Tiny ImageNet-200 | 双分支训练，批量 8192，第 100 轮 | 48.27 | 67.72 | 33.12 |

Tiny ImageNet-200 是新增对照，未复现 ImageNet-1K。无训练组对整批评估特征做聚类。双分支组先用训练集学习，再用图像头逐张预测。上游特征与词表中心在种子间共享。七模板相对单模板的 ACC 变化分别为 +0.08、+3.27 和 −0.14 个百分点。

[metrics](metrics/) 内的 CSV 使用 0 到 1 的比例。无需安装第三方库即可运行 `python check_metrics.py`，从逐次分数复算扩展实验的均值和样本标准差，并检查上表的取值。仓库不含逐张预测、训练日志、原始图像、词表或模型权重。汇总检查不能替代重新训练。

## 环境与小测试

从仓库根目录运行。推荐 Windows 64 位、Python 3.11 或 3.12。下面使用 PowerShell，CPU 与 CUDA 安装命令二选一。CUDA 实验环境使用 RTX 5060 Laptop GPU、Python 3.11.9 和 PyTorch 2.7.1+cu128。

~~~powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# CPU
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cpu

# 或使用 NVIDIA GPU
# python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128

python -m pip install -r requirements.txt
python test_tac.py
python test_heads.py
~~~

两项测试均不下载数据。前者检查球面聚类、名词筛选、检索与融合，后者核对完整蒸馏损失及梯度。

## CIFAR-10 主实验

1. 执行 `python prepare_inputs.py --download` 获取 [CIFAR-10 Python 版](https://www.cs.toronto.edu/~kriz/cifar.html) 和 OpenAI CLIP ViT-B/32。已有官方压缩包时，可将 cifar-10-python.tar.gz 放入 data，ViT-B-32.pt 放入 models，然后执行 `python prepare_inputs.py` 校验与转换。
2. 从 [TAC 作者仓库](https://github.com/XLearning-SCU/2024-ICML-TAC) 的 data 目录取得 WordNetNouns.csv，按原字节保存为 `data/WordNetNouns.csv`，保留重复词和原行序。
3. 依次执行以下命令。small 模式使用全部 10,000 张测试图，debug 模式仅使用 1,000 张。训练集有 50,000 张图片。生成的特征存入 cache，实验记录存入 results。

~~~powershell
python run.py --mode small --device cpu
python encode_train.py --device cpu
python encode_words.py --device cpu
python tac_no_train.py --sweep --device cpu
python neighbors.py
python verify_graph.py
python train_heads.py --device cpu
python check_heads.py
python matched_steps.py
python summarize_heads.py
~~~

完成主流程后运行 `python pairing_check.py` 和 `python verify_pairing.py` 检查复制、正确配对及打乱配对三种条件。主实验默认读取最近一次成功运行的目录，重做实验时请区分不同时间的缓存和结果。

### 批量变化与逐图预测

完成四组批量训练后运行 `python batch_changes.py`。也可用 `--run results/heads_...` 指定训练目录。脚本按测试图编号比较批量 64 和 512 在第 20 轮的匹配标签，使用相同种子，不需要重新训练。公开仓库仅提供[汇总计数](metrics/batch_changes.csv)，逐图分析需要本地训练产生的预测文件。

三个种子下，批量 512 分别多分对 30、26、30 张。预测类别发生变化的图像分别有 431、413、371 张，包括两次都分错但错分到不同类别的图像。每次都改变预测类别的有 122 张。固定轮数时两组更新次数不同，无法把差异单独归因于批量。

## Tiny ImageNet-200 扩展实验

新建 `TAC-GPU200/inputs`，放入如下文件。程序启动时会检查三个文件的 SHA256。

- [tiny-imagenet-200.zip](https://scidata.sjtu.edu.cn/records/b2ft9-xh152)，保留压缩格式。使用 100,000 张训练图和 10,000 张验证图。
- ViT-B-32.pt，与主实验的 models 目录相同。
- WordNetNouns.csv，与主实验的 data 目录相同。

~~~powershell
python TAC-GPU200/experiment.py --check
python TAC-GPU200/experiment.py --pilot
python TAC-GPU200/experiment.py
~~~

正式运行要求 CUDA，可用 `--smoke` 在 CPU 上做小样本流程测试。小样本测试使用单独目录，不能作为正式结果。正式运行的四种方法各有三组预测。用 `python TAC-GPU200/evaluate.py TAC-GPU200/runs/实际结果目录名` 从新生成的预测重算指标。

## 代码与引用

- [src/tac.py](src/tac.py) 实现筛词、检索、拼接、聚类与评价。[src/heads.py](src/heads.py) 包含聚类头和训练损失。
- [TAC-GPU200/experiment.py](TAC-GPU200/experiment.py) 实现扩展实验。两个数据集共用同一份 CLIP 代码。
- Li et al. [Image Clustering with External Guidance](https://proceedings.mlr.press/v235/li24aa.html). ICML 2024. 方法参考作者提供的 TAC 实现。
- Radford et al. [Learning Transferable Visual Models From Natural Language Supervision](https://proceedings.mlr.press/v139/radford21a.html). ICML 2021. [OpenAI CLIP](https://github.com/openai/CLIP) 的模块和分词文件保存在 vendor/clip，许可见 [vendor/CLIP-LICENSE](vendor/CLIP-LICENSE)。
- 按各数据集与预训练模型的发布条件获取、使用相关文件。
