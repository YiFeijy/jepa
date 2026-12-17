# 2026-12-17 工作区核查

核查的是 YiFeijy/jepa。23:28 抓取时远端 main 和 v1-baseline 同为 bc8c552。原目录是同一提交，未提交内容与 Git 历史分开核对。新工作区使用独立分支 feature/query-jepa，原目录仍保留。

- 20:34 的 [本地复核](../工作四_K维功能终点代码复核_20261217/REVIEW.md) 记录了 src/config.py、src/data_splits.py、src/metrics.py 当时相对 v1 的改动。在 21:26 的工作区中，前两个已恢复，metrics.py 尚有扩展。23:28 三者均与 v1 字节一致。audit.py、prepare.py、src/metrics.py 的文件时间为 23:20，前两者内容也等于 v1。时间变化本身不证明内容变化或操作者。
- 原目录新增 kopt_prepare.py、kopt_audit.py、kopt_fusion.py，文件时间 23:23 至 23:25。[原始 SHA-256](out_kopt/original.sha256) 可用于比对。没有当时的训练入口、拟合日志或权重提交。agy 工作目录存在早期 K4 数据核查脚本，但没有提交者信息将这三份未跟踪文件归属给特定作者。不能由此认定是谁写入的。
- kopt 对每个功能查询构建三个平台的训练历史，逐输出门控，用同一细胞、同一完整结构的多平台剂量重叠做留一平台预测。全量有 49,261 条功能查询重叠。其 interp_e 和 interp_f 使用固定对数剂量比例，不在未配对细胞和药物间检索。kopt_fusion.py 中的 active_assays.sum() 条件分支还需要在 CUDA Graph 捕获前改成静态条件。本轮仅复核该候选，不把它并入新模型。
- 原始缓存未通过 kopt_audit.py 的同平台元数据检查。以原容差逐折统计，超差元素分别为 1,992、888、2,130、2,091、2,033、2,795。全部是 HMS 的元数据列 3（从 0 起）。K4 在两列上取均方离散度后按联合尺度归一化，原 kopt 只按核计数一列。分支副本改为两列共同计算这个统计量，维持原逐列响应尺度。另将留出细胞从两端取并集。重建在独立 cache_kopt_checked 中进行，未覆盖原缓存。六套划分均通过[原审计](out_kopt/audit_kopt.json)，未调宽容差。
- K4、bulk、pairs、all、joint 的训练签名逐个核对一致。签名没有覆盖所有评估文件，另用原 K4 汇总表校验指标。新模型只读取已完成的 joint 训练快照，独立保存新结果。运行 python3 -B kopt_prepare.py 和 python3 -B kopt_audit.py 可复核先验结果。
