# Bulk 扩展版给药前推理

解压后在包根目录运行。依赖 NumPy 和 PyTorch，可在 CPU 上使用。

```bash
python3 kpredict.py models_bulk/example.npz result.npz --model models_bulk/joint_pure.ts
python3 kpredict.py models_bulk/example.npz extended.npz --model models_bulk/all_pure.ts
python3 kpredict.py models_bulk/example.npz paired.npz --model models_bulk/pairs_pure.ts
python3 kpredict.py models_bulk/example.npz control.npz --model models_bulk/bulk_pure.ts
```

四个模型均完成了 13 个数据池的预训练和原 K4 双终点微调，全量重训使用种子 42。pairs 另外在 JEPA 教师中接入新增 PRISM 二筛剂量配对。all 在 pairs 基础上增加了低重复数和其他时点的表达监督。joint 在 all 基础上再使用单次测量表达的剂量配对。包内默认加载 joint，项目根目录运行时请显式指定 --model。四个模型都只需要以下给药前输入。

- ccle 为 [N,978] 的 CCLE log₂(TPM+1)，基因顺序见 genes.txt。
- chem 为 [N,3284] 的原始结构特征，依次为项目 V3 的两段指纹和 212 个描述符。模型内部归一化。特征生成依赖项目工作一的 dataset_v3.py，包内不含原始化学库和生成程序。
- dose_uM 为 [N] 的正浓度，单位 μM。

输出 expression24 为 [N,978] 的 LINCS 24 h MODZ。function 为 [N,4]，依次是 CTRP 72 h ATP 相对活力、PRISM 二筛 120 h 条码丰度对数变化、HMS 72 h 相对细胞数与相对净生长。四列分别保留原量纲，不裁切。读取 function_names 查看列名。

示例取自扩展训练数据，只用于接口检查。外折评估覆盖原 K4 的 84 株细胞范围，HMS 实测仅有 5 株。权重没有在全部 1,160 株上做独立验证。
