# 复现实验前需要核对的文件

这份说明对应仓库当前的研究脚本。项目正在修复旧数据中的空间问题，因此运行顺序从影像与标签核查开始。先确认输入，再训练模型；旧版指标不作为修复流程的验收值。

## 运行环境

脚本使用 Python 3.10 语法。先安装与本机 CUDA 匹配的 PyTorch，再安装 `requirements.txt` 中的其他依赖。3D 模型使用 MONAI；三视图模型通过 `--fastsurfer-root` 读取另行获取的 FastSurfer 代码。`scripts/deepceres27_common.py` 默认从脚本位置推断项目根目录，也可以用 `CEREBELLAR_PROJECT_ROOT` 指定。

目前没有一份同时验证了所有脚本的精确依赖锁定文件。记录自己的 Python、PyTorch、MONAI、CUDA 版本和随机种子，后续才容易排查环境差异。

## 输入文件

| 参数 | 目录内容 |
| --- | --- |
| `--input-dir` | 原始 T1，文件名为 `<subject_id>_T1w.nii.gz` |
| `--deepceres-native-dir` | 每例的 `native_mask.nii.gz` 和 `native_structures.nii.gz` |
| `--fastsurfer-output-dir` | 每例 `mri/orig.mgz` 与 `mri/aparc.DKTatlas+aseg.deep.mgz` |
| `--splits-dir` | `train.txt`、`val.txt`、`test.txt`，每行一个受试者 ID |

影像、参考标签、划分文件和模型输出没有上传。准备数据后，先检查受试者 ID 是否能一一对应，并在后续实验中沿用同一划分清单。

## 运行顺序

1. `prepare_deepceres_native_bridge.py` 提取用于空间桥接的 native mask 和结构标签。
2. `inspect_fastsurfer_deepceres_bridge.py` 生成三视图叠加图，检查左右方向及小脑范围。
3. `audit_fastsurfer_cerebnet_roi.py` 对固定病例清单输出审计 CSV 和汇总 JSON。若方向、覆盖率或个别病例有异常，先查清原因，再构建训练数据。
4. `prepare_fastsurfer_common22_roi_dataset.py` 构建由 FastSurfer 粗定位确定的 `128×128×128` ROI。
5. 训练与评价可选择 3D 分支 `train_swinunetr_common22_v2.py`、`evaluate_swinunetr_common22_v2.py`，或三视图分支 `train_cerebnet_common22_plane.py`、`evaluate_cerebnet_common22_triview.py`。三视图需要分别训练三个方向，再在概率空间融合。

各脚本的具体路径和参数以 `--help` 为准。3D 训练脚本仍保留旧实验的默认数据目录，运行时请显式指定已经通过几何审计的 `--subjects-dir` 和 `--splits-dir`。

## 评价口径

验证和测试标签用于计算指标，不参与 ROI 定位、方向选择、atlas 拟合或阈值调整。基于参考标签裁出的 variable ROI 只能用于观察细分割器在理想定位下的表现。

`common22` 与 CerebNet 的 27 区域定义不同。比较两种方法前，要先确定共同的区域映射，并使用同一批病例和同一种 Dice 汇总方式。正式测试还应保存逐病例、逐区域结果，以及空预测、ROI 失败、推理时间和失败案例。
