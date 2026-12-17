# 全量融合模型的给药前预测

从解压后的根目录运行。环境已用 Python、NumPy 和 PyTorch 2.3.1 验证，支持 CPU 推理。

```bash
python3 predict.py models/example.npz example_result.npz
```

输入 NPZ 含三个等长数组。ccle 为 [N,978] 的细胞给药前 log₂(TPM+1)，基因次序见 genes.txt。chem 为 [N,3284] 的原始结构向量，按项目工作三 chem_raw_3284.npy 的列顺序提供两段指纹与描述符。dose_uM 为 [N] 的正数浓度，单位 μM。请勿提前标准化。输出为 expression24 [N,978] 和 ctrp_pv72 [N,1]，对应 LINCS 24 h 表达 MODZ 和 CTRPv2 72 h 整孔 ATP 相对活力。模型输出未经裁切。示例输入来自训练条件，用于检查调用和形状。参考输出见 masked_example_output.npz。

默认模型 masked_pure.ts 将用全部 664,863 条记录重训的三个种子的预测取平均，推理时不需要历史实测。它在未见细胞上的单模型平均表现弱于原直接预测基线。请按留出场景评估适用性。此包不包含原始库、特征计算管线或需要历史先验的模型。
