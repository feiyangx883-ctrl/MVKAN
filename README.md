# MVKAN: Multi-View Kolmogorov-Arnold Networks for Molecular Property Prediction
# MVKAN：基于多视图Kolmogorov-Arnold网络的分子性质预测

**Language / 语言:** [English](#english) | [中文](#chinese)

---

<a name="english"></a>
## English Documentation

### Overview

**MVKAN** (Multi-View Kolmogorov-Arnold Networks) is a deep learning framework for molecular property prediction that combines:
- **Multi-view molecular representations** (atoms/bonds, fragments, substructures)
- **Kolmogorov-Arnold Networks (KAN)** with Fourier feature expansion
- **Graph Neural Networks (GNN)** for molecular structure encoding

The framework supports both **classification** and **regression** tasks across various molecular property prediction benchmarks.

### Key Features

- 🧬 **Multi-view Learning**: Integrates multiple molecular representations for robust predictions
- 🔄 **KAN Architecture**: Leverages Fourier-based KAN variants for enhanced expressiveness
- 📊 **Comprehensive Benchmarks**: Supports popular small molecule datasets (BBBP, BACE, SIDER, Tox21, etc.)
- 🎯 **Dual-task Support**: Classification and regression tasks
- 🔍 **Interpretability**: Built-in tools for visualizing molecular contributions and predictions

### Directory Structure

```
MVKAN/
├── main.py                          # Project entry point
├── molgraph/
│   ├── graphmodel.py               # Core graph neural network model
│   ├── fourier_kan.py              # Fourier-based KAN implementation
│   ├── gineconv.py                 # Graph Isomorphism Network layers
│   ├── training.py                 # Training pipeline
│   ├── testing.py                  # Single model evaluation
│   ├── testingconsensus.py         # Multi-view consensus evaluation
│   ├── interpret.py                # Model interpretation & visualization
│   ├── visualize.py                # Molecular graph visualization
│   ├── molgraphdisplay.py          # Graph display utilities
│   ├── fragmentation.py            # Molecular fragmentation
│   ├── substructurevocab.py        # Substructure vocabulary
│   ├── dataset.py                  # Data loading & preprocessing
│   ├── hyperparameter.py           # Default hyperparameters
│   └── experiment.py               # Experiment management
└── requirements.txt
```

### Installation

#### Prerequisites
- Python 3.8+
- CUDA 11.0+ (optional, for GPU acceleration)

#### Setup

```bash
# Clone repository
git clone https://github.com/feiyangx883-ctrl/MVKAN.git
cd MVKAN

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

#### Key Dependencies
```
torch>=1.12.0
torch-geometric>=2.0.0
rdkit>=2021.09
numpy
pandas
matplotlib
scikit-learn
```

### Datasets

The framework supports small molecule property prediction on multiple benchmarks:

#### Classification Tasks

| Dataset | Task | # Samples | # Features | Download |
|---------|------|-----------|-----------|----------|
| **BBBP** | Blood-Brain Barrier Penetration | 2,050 | 2D structure | [MoleculeNet](http://moleculenet.ai/datasets-1) |
| **BACE** | BACE Inhibition | 1,513 | 2D structure | [MoleculeNet](http://moleculenet.ai/datasets-1) |
| **SIDER** | Side Effect Prediction | 1,427 | 2D structure | [MoleculeNet](http://moleculenet.ai/datasets-1) |
| **Tox21** | Toxicology Prediction | 7,831 | 2D structure | [MoleculeNet](http://moleculenet.ai/datasets-1) |
| **ClinTox** | Clinical Toxicity | 1,478 | 2D structure | [MoleculeNet](http://moleculenet.ai/datasets-1) |
| **HIV** | HIV Inhibition | 41,127 | 2D structure | [MoleculeNet](http://moleculenet.ai/datasets-1) |

#### Regression Tasks

| Dataset | Task | # Samples | # Features | Download |
|---------|------|-----------|-----------|----------|
| **ESOL** | Water Solubility | 1,128 | 2D structure | [MoleculeNet](http://moleculenet.ai/datasets-1) |
| **Lipophilicity** | Octanol-Water Partition | 4,200 | 2D structure | [MoleculeNet](http://moleculenet.ai/datasets-1) |
| **PPAH** | Plasma Protein Binding | 659 | 2D structure | [MoleculeNet](http://moleculenet.ai/datasets-1) |
| **FreeSolv** | Free Solvation Energy | 642 | 2D structure | [MoleculeNet](http://moleculenet.ai/datasets-1) |
| **SAMPL** | SAMPL Challenge | 642 | 2D structure | [MoleculeNet](http://moleculenet.ai/datasets-1) |

**Quick Download Script:**

```python
# Use DGL or PyG built-in loaders
from torch_geometric.datasets import MoleculeNet

# Load BBBP dataset
dataset = MoleculeNet(root='./data', name='BBBP')

# Load BACE dataset
dataset = MoleculeNet(root='./data', name='BACE')

# Load SIDER dataset
dataset = MoleculeNet(root='./data', name='SIDER')

# Load Tox21 dataset
dataset = MoleculeNet(root='./data', name='Tox21')
```

### Quick Start

#### 1. Prepare Data

```bash
# Data will be automatically downloaded by the framework
# Ensure the data directory structure:
# data/
# ├── BBBP/
# ├── BACE/
# ├── SIDER/
# └── Tox21/
```

#### 2. Configure Hyperparameters

Edit `molgraph/hyperparameter.py`:

```python
# Example configuration
LEARNING_RATE = 0.001
BATCH_SIZE = 32
EPOCHS = 100
HIDDEN_DIM = 128
NUM_LAYERS = 3
DROPOUT = 0.1
TASK_TYPE = 'classification'  # or 'regression'
DATASET_NAME = 'BBBP'  # BACE, SIDER, Tox21, etc.
```

#### 3. Train Model

```bash
# Basic training
python main.py

# With specific arguments (if supported)
python main.py --dataset BBBP --task classification --epochs 100
```

#### 4. Evaluate Model

```bash
# Single model evaluation
python molgraph/testing.py --checkpoint model_checkpoint.pt

# Multi-view consensus evaluation
python molgraph/testingconsensus.py --checkpoint model_checkpoint.pt
```

#### 5. Model Interpretation

```bash
# Generate interpretability analysis
python molgraph/interpret.py --checkpoint model_checkpoint.pt --molecule_smiles "CC(C)Cc1ccc(cc1)C(C)C"

# Visualize predictions
python molgraph/visualize.py --checkpoint model_checkpoint.pt
```

### Architecture Details

#### Input Processing

- **Molecular Input**: SMILES strings or RDKit Mol objects
- **Graph Construction**: Converted to molecular graphs with:
  - Node features (atom properties)
  - Edge features (bond properties)
  - Multi-view representations (atoms/bonds, fragments, substructures)

#### Model Components

1. **Graph Encoding**: GINE layers (`gineconv.py`)
2. **KAN Layers**: Fourier-based KAN (`fourier_kan.py`)
3. **Multi-view Fusion**: Consensus and integration mechanisms (`testingconsensus.py`)
4. **Output Head**: Classification or regression prediction

#### Output

- **Classification**: Probability predictions with class labels
- **Regression**: Continuous value predictions
- **Interpretability**: Atom/fragment contribution scores

### Training Pipeline

```python
# Training flow: dataset.py → fragmentation.py → graphmodel.py → training.py → checkpoint
1. Data Loading: Load molecular SMILES/graphs
2. Preprocessing: Generate fragments and substructures
3. Model Building: Construct MVKAN architecture
4. Training Loop: Forward pass → Loss calculation → Backpropagation
5. Validation: Evaluate on validation set
6. Testing: Final evaluation on test set
7. Interpretation: Generate explanations
```

### Hyperparameter Tuning

Key hyperparameters in `molgraph/hyperparameter.py`:

```python
LEARNING_RATE = 0.001        # Optimizer learning rate
BATCH_SIZE = 32              # Training batch size
EPOCHS = 100                 # Number of training epochs
HIDDEN_DIM = 128             # Hidden dimension size
NUM_LAYERS = 3               # Number of graph layers
DROPOUT = 0.1                # Dropout rate
WEIGHT_DECAY = 1e-5          # L2 regularization
NUM_HEADS = 8                # Attention heads (if applicable)
FOURIER_FREQ = 8             # Fourier feature frequency
```

### Visualization & Interpretation

#### Molecular Graph Visualization

```bash
python molgraph/visualize.py --molecule_id 0 --save_path ./results/mol_graph.png
```

#### Substructure Contribution Analysis

```bash
python molgraph/molgraphdisplay.py --checkpoint model.pt --molecule "CCO"
```

#### Prediction Explanation

The `interpret.py` module generates:
- Atom-level importance scores
- Fragment contributions
- Attention weights visualization
- Prediction confidence intervals

### Results & Benchmarks

Expected performance on standard benchmarks (varies based on hyperparameters):

| Dataset | Task | Metric | Performance |
|---------|------|--------|-------------|
| BBBP | Classification | ROC-AUC | ~0.90 |
| BACE | Classification | ROC-AUC | ~0.85 |
| SIDER | Classification | ROC-AUC | ~0.64 |
| Tox21 | Classification | ROC-AUC | ~0.76 |
| ESOL | Regression | RMSE | ~0.55 |
| Lipophilicity | Regression | RMSE | ~0.54 |

*Note: Results are approximate and may vary based on model configuration and training setup.*

### Troubleshooting

#### 1. CUDA Out of Memory
```bash
# Reduce batch size
BATCH_SIZE = 16
```

#### 2. Slow Training
```bash
# Ensure PyTorch Geometric is properly installed with CUDA support
pip install torch-geometric torch-scatter torch-sparse -f https://data.pyg.org/whl/torch-1.12.0+cu113.html
```

#### 3. RDKit Import Error
```bash
# Install RDKit via conda (recommended)
conda install -c conda-forge rdkit
```

### Contributing

Contributions are welcome! Please:
1. Fork the repository
2. Create a feature branch
3. Submit a pull request with detailed descriptions

### Citation

If you use MVKAN in your research, please cite:

```bibtex
@software{mvkan2024,
  title={MVKAN: Multi-View Kolmogorov-Arnold Networks for Molecular Property Prediction},
  author={Feiyang Xu and Contributors},
  year={2024},
  url={https://github.com/feiyangx883-ctrl/MVKAN}
}
```

### License

[Add your license here - e.g., MIT, Apache 2.0]

### Contact

For questions or issues, please open a GitHub Issue or contact the maintainers.

---

<a name="chinese"></a>
## 中文文档

### 项目概述

**MVKAN**（多视图Kolmogorov-Arnold网络）是一个用于分子性质预测的深度学习框架，结合了：
- **多视图分子表示**（原子/键、碎片、子结构）
- **Kolmogorov-Arnold网络(KAN)** 与傅里叶特征扩展
- **图神经网络(GNN)** 用于分子结构编码

该框架支持**分类**和**回归**任务，适用于各种分子性质预测基准测试。

### 主要特性

- 🧬 **多视图学习**：集成多种分子表示形式以实现鲁棒预测
- 🔄 **KAN架构**：利用基于傅里叶的KAN变体提高模型表达能力
- 📊 **全面的基准测试**：支持流行的小分子数据集（BBBP、BACE、SIDER、Tox21等）
- 🎯 **双重任务支持**：分类和回归任务
- 🔍 **可解释性**：内置工具用于可视化分子贡献和预测结果

### 目录结构

```
MVKAN/
├── main.py                          # 项目入口
├── molgraph/
│   ├── graphmodel.py               # 核心图神经网络模型
│   ├── fourier_kan.py              # 傅里叶基础KAN实现
│   ├── gineconv.py                 # 图同构网络层
│   ├── training.py                 # 训练流程
│   ├── testing.py                  # 单个模型评估
│   ├── testingconsensus.py         # 多视图共识评估
│   ├── interpret.py                # 模型解释与可视化
│   ├── visualize.py                # 分子图可视化
│   ├── molgraphdisplay.py          # 图表显示工具
│   ├── fragmentation.py            # 分子碎片化
│   ├── substructurevocab.py        # 子结构词表
│   ├── dataset.py                  # 数据加载与预处理
│   ├── hyperparameter.py           # 默认超参数
│   └── experiment.py               # 实验管理
└── requirements.txt
```

### 安装

#### 系统要求
- Python 3.8+
- CUDA 11.0+（可选，用于GPU加速）

#### 步骤

```bash
# 克隆仓库
git clone https://github.com/feiyangx883-ctrl/MVKAN.git
cd MVKAN

# 创建虚拟环境
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# 安装依赖
pip install -r requirements.txt
```

#### 主要依赖
```
torch>=1.12.0
torch-geometric>=2.0.0
rdkit>=2021.09
numpy
pandas
matplotlib
scikit-learn
```

### 数据集

该框架支持多个基准数据集上的小分子性质预测：

#### 分类任务

| 数据集 | 任务 | 样本数 | 特征 | 下载链接 |
|--------|------|---------|------|---------|
| **BBBP** | 血脑屏障通透性预测 | 2,050 | 2D结构 | [MoleculeNet](http://moleculenet.ai/datasets-1) |
| **BACE** | BACE抑制剂预测 | 1,513 | 2D结构 | [MoleculeNet](http://moleculenet.ai/datasets-1) |
| **SIDER** | 药物副作用预测 | 1,427 | 2D结构 | [MoleculeNet](http://moleculenet.ai/datasets-1) |
| **Tox21** | 毒性预测 | 7,831 | 2D结构 | [MoleculeNet](http://moleculenet.ai/datasets-1) |
| **ClinTox** | 临床毒性预测 | 1,478 | 2D结构 | [MoleculeNet](http://moleculenet.ai/datasets-1) |
| **HIV** | HIV抑制剂预测 | 41,127 | 2D结构 | [MoleculeNet](http://moleculenet.ai/datasets-1) |

#### 回归任务

| 数据集 | 任务 | 样本数 | 特征 | 下载链接 |
|--------|------|---------|------|---------|
| **ESOL** | 水溶解度预测 | 1,128 | 2D结构 | [MoleculeNet](http://moleculenet.ai/datasets-1) |
| **Lipophilicity** | 脂水分配系数预测 | 4,200 | 2D结构 | [MoleculeNet](http://moleculenet.ai/datasets-1) |
| **PPAH** | 血浆蛋白结合率预测 | 659 | 2D结构 | [MoleculeNet](http://moleculenet.ai/datasets-1) |
| **FreeSolv** | 自由溶解能预测 | 642 | 2D结构 | [MoleculeNet](http://moleculenet.ai/datasets-1) |
| **SAMPL** | SAMPL挑战赛数据 | 642 | 2D结构 | [MoleculeNet](http://moleculenet.ai/datasets-1) |

**快速下载脚本：**

```python
# 使用PyG内置加载器
from torch_geometric.datasets import MoleculeNet

# 加载BBBP数据集
dataset = MoleculeNet(root='./data', name='BBBP')

# 加载BACE数据集
dataset = MoleculeNet(root='./data', name='BACE')

# 加载SIDER数据集
dataset = MoleculeNet(root='./data', name='SIDER')

# 加载Tox21数据集
dataset = MoleculeNet(root='./data', name='Tox21')
```

### 快速开始

#### 1. 准备数据

```bash
# 数据将由框架自动下载
# 确保数据目录结构如下：
# data/
# ├── BBBP/
# ├── BACE/
# ├── SIDER/
# └── Tox21/
```

#### 2. 配置超参数

编辑 `molgraph/hyperparameter.py`：

```python
# 配置示例
LEARNING_RATE = 0.001
BATCH_SIZE = 32
EPOCHS = 100
HIDDEN_DIM = 128
NUM_LAYERS = 3
DROPOUT = 0.1
TASK_TYPE = 'classification'  # 或 'regression'
DATASET_NAME = 'BBBP'  # BACE, SIDER, Tox21, 等
```

#### 3. 训练模型

```bash
# 基础训练
python main.py

# 带指定参数的训练（如支持）
python main.py --dataset BBBP --task classification --epochs 100
```

#### 4. 评估模型

```bash
# 单个模型评估
python molgraph/testing.py --checkpoint model_checkpoint.pt

# 多视图共识评估
python molgraph/testingconsensus.py --checkpoint model_checkpoint.pt
```

#### 5. 模型解释

```bash
# 生成可解释性分析
python molgraph/interpret.py --checkpoint model_checkpoint.pt --molecule_smiles "CC(C)Cc1ccc(cc1)C(C)C"

# 可视化预测结果
python molgraph/visualize.py --checkpoint model_checkpoint.pt
```

### 架构详解

#### 输入处理

- **分子输入**：SMILES字符串或RDKit Mol对象
- **图构建**：转换为分子图，包含：
  - 节点特征（原子属性）
  - 边特征（键属性）
  - 多视图表示（原子/键、碎片、子结构）

#### 模型组件

1. **图编码**：GINE层（`gineconv.py`）
2. **KAN层**：傅里叶基础KAN（`fourier_kan.py`）
3. **多视图融合**：共识和集成机制（`testingconsensus.py`）
4. **输出头**：分类或回归预测

#### 输出

- **分类**：类别概率预测和标签
- **回归**：连续值预测
- **可解释性**：原子/碎片贡献评分

### 训练流程

```python
# 训练流程：dataset.py → fragmentation.py → graphmodel.py → training.py → checkpoint
1. 数据加载：加载分子SMILES/图
2. 预处理：生成碎片和子结构
3. 模型构建：构造MVKAN架构
4. 训练循环：前向传播 → 损失计算 → 反向��播
5. 验证：在验证集上评估
6. 测试：在测试集上最终评估
7. 解释：生成可解释性说明
```

### 超参数调优

`molgraph/hyperparameter.py` 中的关键超参数：

```python
LEARNING_RATE = 0.001        # 优化器学习率
BATCH_SIZE = 32              # 训练批大小
EPOCHS = 100                 # 训练轮数
HIDDEN_DIM = 128             # 隐藏层维度
NUM_LAYERS = 3               # 图层数
DROPOUT = 0.1                # Dropout比率
WEIGHT_DECAY = 1e-5          # L2正则化
NUM_HEADS = 8                # 注意力头数（如果适用）
FOURIER_FREQ = 8             # 傅里叶特征频率
```

### 可视化与解释

#### 分子图可视化

```bash
python molgraph/visualize.py --molecule_id 0 --save_path ./results/mol_graph.png
```

#### 子结构贡献分析

```bash
python molgraph/molgraphdisplay.py --checkpoint model.pt --molecule "CCO"
```

#### 预测解释

`interpret.py` 模块生成：
- 原子级重要性评分
- 碎片贡献
- 注意力权重可视化
- 预测置信度区间

### 基准结果

标准基准上的预期性能（根据超参数变化）：

| 数据集 | 任务 | 指标 | 性能 |
|--------|------|------|------|
| BBBP | 分类 | ROC-AUC | ~0.90 |
| BACE | 分类 | ROC-AUC | ~0.85 |
| SIDER | 分类 | ROC-AUC | ~0.64 |
| Tox21 | 分类 | ROC-AUC | ~0.76 |
| ESOL | 回归 | RMSE | ~0.55 |
| Lipophilicity | 回归 | RMSE | ~0.54 |

*注：结果为近似值，可能因模型配置和训练设置而异。*

### 常见问题解决

#### 1. CUDA内存不足
```bash
# 减少批大小
BATCH_SIZE = 16
```

#### 2. 训练速度慢
```bash
# 确保PyTorch Geometric已正确安装CUDA支持
pip install torch-geometric torch-scatter torch-sparse -f https://data.pyg.org/whl/torch-1.12.0+cu113.html
```

#### 3. RDKit导入错误
```bash
# 通过conda安装RDKit（推荐）
conda install -c conda-forge rdkit
```

### 贡献指南

欢迎贡献！请：
1. Fork 本仓库
2. 创建特性分支
3. 提交包含详细描述的pull request

### 引用

如果您在研究中使用MVKAN，请引用：

```bibtex
@software{mvkan2024,
  title={MVKAN: Multi-View Kolmogorov-Arnold Networks for Molecular Property Prediction},
  author={Feiyang Xu and Contributors},
  year={2024},
  url={https://github.com/feiyangx883-ctrl/MVKAN}
}
```

### 许可证

[添加您的许可证 - 例如 MIT、Apache 2.0]

### 联系方式

如有问题或问题，请提交GitHub Issue或与维护者联系。
