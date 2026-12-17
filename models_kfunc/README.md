# 双终点 K=4 给药前预测

解压后在包根目录运行，已在 Python 3.10、NumPy、PyTorch 2.3.1 的 CPU 环境测试。

```bash
python3 kpredict.py models_kfunc/example.npz result.npz
```

输入 NPZ 的三个数组按行一一对应。ccle 为 [N,978] 的给药前 log₂(TPM+1)，基因顺序见 genes.txt。chem 为 [N,3284] 的项目原始结构特征，两段指纹与 212 个描述符的次序需匹配工作三 chem_raw_3284.npy，模型内做归一化。dose_uM 是 [N] 的正浓度，单位 μM。结构特征生成和原始库未打包。示例来自训练条件，用于核对接口和数值。

输出 expression24 为 [N,978] 的 LINCS 24 h 表达 MODZ。function 为 [N,4]，列名见 function_names。依次为 CTRP 72 h ATP 相对活力、PRISM 120 h 条码丰度对数变化、HMS 72 h 相对细胞数与相对净生长。各列也单独输出，不裁切、不求平均。

默认 k4_pure.ts 只需上述三项输入。k4_prior.ts 为可选历史路径，需额外输入按项目规则构建的先验，无法直接作为 kpredict.py 的 --model 参数。两种模型均在同一 84 株细胞范围内全量重训，使用种子 42。HMS 只有 5 株实测细胞，向其他细胞外推时需谨慎。
