# MNIST 对比学习实验记录

随机种子 42，训练池 2048，验证集 5000，测试集 10000。semi 与 limited 使用相同的 204 张有标签训练图，semi 还使用 1844 张无标签图。Adam 学习率 0.001，批量 128，温度 0.2，两项对比权重均为 0.1。仅在训练集内划分验证集，按验证准确率保存最优分类模型。

|实验|3 轮测试准确率|10 轮测试准确率|10 轮相对 baseline（百分点）|
|---|---:|---:|---:|
|baseline|83.73%|92.43%|+0.00|
|unsup|43.68%|81.56%|-10.87|
|sup|82.28%|94.12%|+1.69|
|semi|78.59%|89.48%|-2.95|
|joint|82.05%|92.84%|+0.41|
|limited|13.65%|69.93%|-22.50|

unsup 的 3 轮与 10 轮指预训练轮数，分别另做 3 轮与 20 轮线性评估。各组的训练计算量不同。半监督组每轮 15 步，少标签基线每轮 2 步，二者差值不能单独归因于无标签数据。

## 延长训练后的损失变化

|阶段|交叉熵（首轮 → 末轮）|SupCon|NT-Xent|
|---|---:|---:|---:|
|baseline|2.125 → 0.210|—|—|
|unsup|—|—|4.131 → 2.110|
|probe|2.292 → 1.264|—|—|
|sup|2.194 → 0.334|5.215 → 3.883|—|
|semi|2.174 → 0.199|5.257 → 3.833|4.368 → 2.631|
|joint|2.202 → 0.365|—|4.444 → 2.398|
|limited|2.302 → 1.450|—|—|

达到或超过同轮数全标签基线的对比方案为 sup、joint。本次仅为单种子子集实验，不能推出完整训练集上的结果。

## 训练曲线与嵌入

下图采用同一批测试样本，颜色对应数字。PCA 只显示方差最大的两个方向，簇的重叠程度不能直接换算为分类准确率。

### baseline

![训练曲线](extended/baseline/curves.png)

![嵌入](extended/baseline/embedding.png)

### unsup

![训练曲线](extended/unsup/curves.png)

![嵌入](extended/unsup/embedding.png)

### sup

![训练曲线](extended/sup/curves.png)

![嵌入](extended/sup/embedding.png)

### semi

![训练曲线](extended/semi/curves.png)

![嵌入](extended/semi/embedding.png)

### joint

![训练曲线](extended/joint/curves.png)

![嵌入](extended/joint/embedding.png)

### limited

![训练曲线](extended/limited/curves.png)

![嵌入](extended/limited/embedding.png)
