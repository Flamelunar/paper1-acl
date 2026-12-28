# CToMPersu 划分 · seed 101

| 用途 | 目录 | 记录 | 独立背景 |
|---|---|---:|---:|
| 训练 | CToMPersu_Train | 5300 | 5300 |
| 验证 | CToMPersu_Dev | 566 | 566 |
| 测试 | CToMPersu_Eval | 525 | 391 |

原始 Full 共 6257 条。以完整背景排除 Eval 中的全部场景，再按规范化 tag 分组，用种子 101 随机分配整组至 Dev，其余归 Train。每个子集保留 Full 原顺序。Eval 保留官方顺序和重复记录。测试与训练允许同主题。带对话和 MentalStateOnly 版本顺序一致。split101.json 记录从零开始的 Full 索引及文件 SHA-256。

附加检查对角色名替换后的背景和目标使用词级一元和二元 TF-IDF。Full 中未发现余弦相似度达到 0.80 的不同记录。该检查不能排除所有语义改写。

正式实验从 test.jsonl 读取 300 个不同背景，索引与分层见 ../../exp-plan/test-index.csv。原始 Eval 用于溯源与历史复现。sft3000.json 是原始 Train 的零基行号，供三个劝说者共用。
