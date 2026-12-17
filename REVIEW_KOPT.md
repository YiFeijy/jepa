# 2026-12-17 工作区核查

核查的是 YiFeijy/jepa。23:28 抓取时远端 main 和 v1-baseline 同为 bc8c552。原目录是同一提交，未提交内容与 Git 历史分开核对。新工作区使用独立分支 feature/query-jepa，原目录仍保留。

**确认 agy 写过代码，也恢复过三个文件。** Git 没有记录这些未提交操作。随后只读核对了该项目对应 agy 会话中的文件写入与 Git 操作记录，按文件内容和 SHA-256 验证。这里列出可复算的代码事实。会话数据库、私人记录和本机路径没有随代码上传。

| 操作序号 | 操作 | 复核 |
|---|---|---|
| 123、124、126 | 写入 src/config.py、src/metrics.py、src/data_splits.py | 三份内容分别与 20:34 的[项目核查摘要](../工作四_K维功能终点代码复核_20261217/check.log)一致 |
| 130、131 | 写入 prepare.py、audit.py | 原目录当前内容均与 v1 一致，已另存当时写入的代码 |
| 146 | 执行 `git checkout HEAD -- prepare.py audit.py src/metrics.py` | 三个文件在 23:20 恢复为 v1。包含此前未提交的功能维度指标扩展 |
| 157、158、162 | 写入 kopt_prepare.py、kopt_audit.py、kopt_fusion.py | 三份写入内容与原工作区现存文件逐字节一致，[原文件摘要](out_kopt/original.sha256) |
| 160 | 运行 kopt_prepare.py | 生成原始先验缓存，原目录当时未见 kopt 的正式训练记录及训练入口 |

恢复的 metrics.py 已按原内容保存在本分支 src/kmetrics.py，SHA-256 为 28eebba0f8dd71cdcdb35b1dc1c57d096c081a8545d28c03698989f5322b4b9c。旧版 src/metrics.py 不动。K4 的配置和数据加载实现已单独保存在 src/kconfig.py 和 src/kdata.py，与 agy 当时版本分别只差平台到维度映射修正和配置导入路径。八份写入的代码快照保存在本地 cache_query/recovered/，不参与训练。没有根据时间戳推断其他未记录操作。

- kopt 对每个功能查询构建三个平台的训练历史，逐输出门控，用同一细胞、同一完整结构的多平台剂量重叠做留一平台预测。全量有 49,261 条功能查询重叠。其 interp_e 和 interp_f 使用固定对数剂量比例，不在未配对细胞和药物间检索。kopt_fusion.py 中的 active_assays.sum() 条件分支还需要在 CUDA Graph 捕获前改成静态条件。本轮仅复核该候选，不把它并入新模型。
- 原始缓存未通过 kopt_audit.py 的同平台元数据检查。以原容差逐折统计，超差元素分别为 1,992、888、2,130、2,091、2,033、2,795。全部是 HMS 的元数据列 3（从 0 起）。K4 在两列上取均方离散度后按联合尺度归一化，原 kopt 只按核计数一列。分支副本改为两列共同计算这个统计量，维持原逐列响应尺度。另将留出细胞从两端取并集。重建在独立 cache_kopt_checked 中进行，未覆盖原缓存。六套划分均通过[原审计](out_kopt/audit_kopt.json)，未调宽容差。
- K4、bulk、pairs、all、joint 的训练签名逐个核对一致。签名没有覆盖所有评估文件，另用原 K4 汇总表校验指标。新模型只读取已完成的 joint 训练快照，独立保存新结果。运行 python3 -B kopt_prepare.py 和 python3 -B kopt_audit.py 可复核先验结果。
