# 复现说明与评价边界

## 环境

脚本使用 Python 3.10 语法。先安装与设备和 CUDA 匹配的 PyTorch，再安装 `requirements.txt` 中其余依赖。3D 分支依赖 MONAI；三视图分支通过 `--fastsurfer-root` 读取另行获取的 FastSurfer 代码。`scripts/deepceres27_common.py` 默认以仓库根目录为项目根目录，也可设置 `CEREBELLAR_PROJECT_ROOT`。

依赖列表未固定为经过统一验证的版本组合。云端训练前应记录实际 Python、PyTorch、MONAI、CUDA 版本和随机种子。

## 输入约定

- `--input-dir`：`<subject_id>_T1w.nii.gz`，原始 T1 文件。
- `--deepceres-native-dir`：每例包含 `native_mask.nii.gz` 与 `native_structures.nii.gz`。
- `--fastsurfer-output-dir`：每例按 FastSurfer 目录组织，包含 `mri/orig.mgz` 与 `mri/aparc.DKTatlas+aseg.deep.mgz`。
- `--splits-dir`：`train.txt`、`val.txt`、`test.txt`，每行一个受试者 ID。划分在全部实验中保持固定。

原始影像、参考标签、划分文件及输出文件不随本仓库发布。使用者须自行核对其来源、使用条件和受试者对应关系。

## 建议执行顺序

1. `prepare_deepceres_native_bridge.py`：从 DeepCERES 输出提取用于几何桥接的 native mask 与标签。
2. `inspect_fastsurfer_deepceres_bridge.py`：逐例检查三视图叠加，确认左右方向及小脑范围。
3. `audit_fastsurfer_cerebnet_roi.py`：对固定病例列表输出审计 CSV 与汇总 JSON。若出现方向不一致、ROI 漏覆盖或失败病例，先停止数据重建并排查。
4. `prepare_fastsurfer_common22_roi_dataset.py`：在审计通过后构建 `128×128×128` ROI 数据和划分。
5. `train_swinunetr_common22_v2.py` / `evaluate_swinunetr_common22_v2.py`：3D 候选分支。
6. `train_cerebnet_common22_plane.py` / `evaluate_cerebnet_common22_triview.py`：2.5D 三视图候选分支。三个方向分别训练，并在概率空间融合。

具体命令行参数以各脚本的 `--help` 为准。3D 训练脚本保留历史默认数据路径；运行时必须显式传入**经过几何审计的** `--subjects-dir` 和 `--splits-dir`，不能沿用旧默认目录。

## 评价规则

- validation/test 标签只用于最终指标计算，不用于 ROI 定位、方向选择、atlas 拟合或阈值调整。
- `common22` 与 CerebNet 27 区域不直接等同；方法比较须先定义共同映射，使用同一批病例和同一聚合方法。
- 基于参考标签得到的 variable ROI 仅用于分割器上限分析，不能作为全自动部署结果。
- 最终评价应记录空预测、ROI fallback、逐病例和逐区域 Dice、整体小脑 Dice/HD95、推理时间与失败案例。
