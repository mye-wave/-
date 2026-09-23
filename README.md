# 高精度小脑小叶分割的深度学习优化方法

本仓库公开本科生科研实践与大学生创新训练项目中的**自编研究脚本**，覆盖 T1 影像与 DeepCERES 标签的空间核查、`common22` 标签映射、FastSurfer 定位的 ROI 构建，以及 3D SwinUNETR 和三视图 2.5D 模型的训练与评价。代码是研究流程记录，尚不是经完整外部验证的临床软件。

## 当前结果边界

- 项目整理了 154 例配对影像，固定划分为训练 123、验证 16、测试 15 例。
- 后续几何复核发现旧版训练数据中原始 T1 与 DeepCERES 标签的 NIfTI 坐标约定存在系统性不一致。旧版模型的测试数值只保留为探索性记录，**不能作为修复数据后的最终性能或全自动推理性能**。
- 已完成一例原始 T1、DeepCERES 参考范围与 FastSurfer 粗定位的三视图叠加核查；固定测试集批量核查、修复数据全量重建与重新训练评价仍需完成。
- 本仓库没有可与 CerebNet 直接排名的同病例、同标签映射评估结果。

## 目录

| 路径 | 内容 |
| --- | --- |
| `scripts/` | 本项目的数据准备、空间审计、ROI 构建、训练和评价脚本 |
| `labels/dc27_label_map.json` | DeepCERES 27 类到工作标签的映射说明 |
| `docs/REPRODUCIBILITY.md` | 输入约定、执行顺序与核查门槛 |
| `requirements.txt` | 主要 Python 依赖；PyTorch 安装需与 CUDA 环境匹配 |

## 主要流程

1. 从原始 OASIS T1 和 DeepCERES 输出整理受试者对应关系，并固定训练、验证、测试划分。
2. 用 `prepare_deepceres_native_bridge.py` 提取 native mask 与结构标签；用 `inspect_fastsurfer_deepceres_bridge.py` 生成单例三视图叠加图。
3. 用 `audit_fastsurfer_cerebnet_roi.py` 在固定病例列表上核查空间方向、ROI 覆盖和失败病例。方向选择仅使用 whole-brain mask，不使用小脑小叶标签拟合变换。
4. 审计通过后，用 `prepare_fastsurfer_common22_roi_dataset.py` 构建由 FastSurfer 粗分割定位的 `128³` ROI。
5. 对修复后的同一数据划分，分别运行 `train_swinunetr_common22_v2.py` 或 `train_cerebnet_common22_plane.py`，随后用相应评价脚本统计结果。

详细参数与输入格式见 [复现说明](docs/REPRODUCIBILITY.md)。研究脚本提供 `--help` 查看参数。**不要直接将旧 `dc27_subjects/`、旧 `atlas192` 数据或需要测试标签定位的 ROI 用于最终性能报告。**

## 数据、权重与第三方代码

仓库不上传 MRI、自动参考标签、受试者级预测、模型权重、个人报告或第三方 FastSurfer 源码。运行三视图分支需要另行获取 [FastSurfer](https://github.com/Deep-MI/FastSurfer) 及适用权重；OASIS 与 DeepCERES 数据须由使用者自行按各自条件取得。本仓库的 `scripts/` 为本项目适配与实验代码，不代表 FastSurfer 或 DeepCERES 的官方实现。

目前未记录一套可验证所有脚本的精确依赖版本和修复后模型权重，因此本仓库提供代码与方法追溯，暂不承诺开箱即复现报告中的旧版数值。
