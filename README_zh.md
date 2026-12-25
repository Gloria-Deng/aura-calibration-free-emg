<p align="right">
  <a href="README.md">
    <img src="https://img.shields.io/badge/Language-English-blue?style=for-the-badge" alt="Switch to English">
  </a>
</p>

# Aura 免校准肌电（EMG）与惯性（IMU）手势识别

**Kaggle Aura: Calibration-Free EMG Challenge** 的独立工程实现，面向跨被试、跨佩戴会话（无需每次穿戴重新采集校准数据）的 6 类手势识别（`rest`、`fist`、`open`、`point`、`pinch`、`thumb-up`），以 **Macro-F1** 作为核心评测指标。

---

## 竞赛结果与关键指标

| 指标类别 | 验证 / 榜单结果 | 说明 |
|---|---|---|
| **公开榜（Public LB）** | **0.85257** | 最高单次提交 `58974747`（原始与去工频邻域融合 + 捏合二元修正 + 15% 中位数参考） |
| **私有榜（Private LB）** | **0.72736** | 复测跨被试真实泛化成绩，最终排名 **80 / 458** |
| **独立单窗实时推理基线** | **0.67654** | 严格单窗无会话统计推理（Sub `58916365`），全量动作逐窗回放零差异校验通过 |

---

## 原创技术架构

1. **多分支信号表征与工频抑制（`aura_io.py`、`dehum.py`、`batch_solution.py`、`prepare.py`）**：
   - 统一重采样 1.4 秒滑动窗至 **256 采样点（8 通道 EMG）** 与 **64 采样点（6 轴 IMU）**；
   - 设计零相位 50 Hz / 60 Hz 及其谐波工频陷波分支（`dehum.py`）与跨电极中位数参考分支（`median_reference.py`）；
   - 提取分频段（12–27 Hz / 27–45 Hz / 45–82 Hz）Hudgins 时域统计、对数欧氏黎曼切空间协方差（`R`）、一对多正则化共空间模式（`CSP`）以及 IMU 加速度/角速度积分与抖动特征。
2. **分布对齐核学习与录音内互近邻平滑（`fit.py`、`local_consensus.py`、`recording_diffusion.py`）**：
   - 采用基于分块马氏/欧氏加权距离的 RBF 核岭回归，并结合群组级分布差异自适应样本权重；
   - 在单次无标签录音内部利用传感器特征互近邻构建转移扩散算子，抑制跨电极接触波动噪声。
3. **捏合/静息易混边界定向校准（`pinch_focus.py`、`pinch_pairwise.py`）**：
   - 识别手势边际置信度最高的 `rest` 与 `pinch` 竞争窗口，利用独立单窗多模态设备核融合预测重新分配边缘概率。
4. **严格单窗部署验证回路（`bundle_inference.py`、`dehum_live.py`、`device_blend_live.py`）**：
   - 将训练所得单窗多模态核模型序列化为无会话依赖推理包，通过测试集逐窗回放校验以确保与离线评测完全一致。

---

## 仓库结构

```text
aura-calibration-free-emg/
├── src/
│   ├── aura_io.py                # 数据读取、时间重采样与滑动窗构建
│   ├── dehum.py                  # 零相位 50/60 Hz 工频及谐波抑制
│   ├── batch_solution.py         # 多频带空间协方差、CSP 投影与分组秩归一化
│   ├── prepare.py                # 训练与测试特征视角缓存构建
│   ├── fit.py                    # 分块加权核分类器、CSP/Boost 融合及 7 折被试留出验证
│   ├── median_reference.py       # 跨电极中位数差分参考管线
│   ├── noise_reference.py        # 噪声与活跃度辅助推理分支
│   ├── local_consensus.py        # 录音内互近邻图平滑
│   ├── pinch_focus.py            # rest/pinch 易混样本概率校准
│   ├── bundle_inference.py       # 严格单窗实时推理 API
│   └── aura_deep_v1.py           # PyTorch 双分支 1D 卷积神经网络基线
├── requirements.txt
└── LICENSE
```

---

## 快速开始

```bash
pip install -r requirements.txt

# 1. 预处理并生成多视角特征
python src/prepare.py data

# 2. 按录音分组 7 折交叉验证与提交生成
python src/fit.py validate data --draws 3 --methods base spatial hybrid
python src/fit.py predict data --draws 6

# 3. 加入跨电极中位数参考分支与逐窗回放校验
python src/median_reference.py data --output outputs/median_ref
```
