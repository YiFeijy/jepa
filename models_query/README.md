# 特征查询版推理

解压后在目录中运行以下命令，依赖 NumPy 和 PyTorch，CPU 即可。命令分别对应共同训练、教师预训练、全库查询和第一阶段基线。

```bash
python3 kpredict.py models_query/example.npz result.npz --model models_query/soft.ts
python3 kpredict.py models_query/example.npz warm.npz --model models_query/warm.ts
python3 kpredict.py models_query/example.npz sweep.npz --model models_query/sweep.ts
python3 kpredict.py models_query/example.npz reference.npz --model models_query/joint.ts
```

输入 ccle 是 [N,978] 的 CCLE log₂(TPM+1)，按 genes.txt 中的 Entrez ID 排列。chem 为 [N,3284] 的 V3 原始结构特征，两个指纹块分别占 2048 和 1024 列，随后是 212 个描述符。dose_uM 为 [N] 正浓度。包内不含原始化学库或原项目的结构特征生成器。

expression24 是 [N,978] 的 24 h LINCS 表达响应。function 为 [N,4]，依次是 CTRP 72 h ATP 相对活力、PRISM 二筛 120 h LFC、HMS 72 h 相对核计数、相对净生长。不裁切，不需要实测响应或查询库。示例来自训练条件，只能用于接口验证。soft、warm、sweep 都是研究版本，未观察到对基线的全面改进。
