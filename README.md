# MNIST · 从 CNN 到对比学习

## 1. 在你的服务器运行

将压缩包解压到 /opt/data/private/mqf/ 后执行以下命令。建议先用已有 mqf 环境，已有配套的 GPU 版 torch 和 torchvision 时无需重装。

```bash
conda activate mqf
cd /opt/data/private/mqf/MNIST_CNN
python -m pip install -r requirements.txt
python -m unittest -v
python main.py --root /opt/data/private/mqf/dataset --mode all --out results
```

root 指向 MNIST 的上一级，即 root/MNIST/raw/ 下有四个解压后的 IDX 文件。缺失时 torchvision 将尝试联网下载。自动选择 CUDA 或 CPU。后台运行可用

```bash
CUDA_VISIBLE_DEVICES=0 nohup python -u main.py --root /opt/data/private/mqf/dataset --mode all --epochs 20 --probe_epochs 10 --batch_size 128 --lr 0.001 --ratio 0.1 --seed 42 --out full_run > full_run.log 2>&1 &
tail -f full_run.log
```

只跑一组时将 all 换成下表的模式，并用不同的 --out 避免覆盖已有结果。显存不足可减小 --batch_size，但批量也会改变对比学习的候选数量。运行 python main.py -h 查看参数。

## 2. 作业对应关系

|模式|目标与标签使用|对应内容|
|---|---|---|
|baseline|原图 CE，使用全部训练标签|第 4–5 页|
|unsup|仅 NT-Xent 预训练，随后冻结 backbone，用全部训练标签训练线性分类器|第 7–8、12 页必做|
|sup|两视图 CE + λsup SupCon，同类均为正对|第 9–10、12–14 页必做|
|semi|有标签 CE + λsup SupCon，无标签 λunsup NT-Xent，三项一起反传|第 11–12 页选做|
|joint|两视图 CE + λunsup NT-Xent，只有对比项不读标签|第 13–14 页联合训练|
|limited|仅使用与 semi 相同的少量标签做原图 CE|补充对照|

model.py 保留 1×28×28 → 16×14×14 → 32×7×7 → 1568 → 128 的骨干。分类头输出 10 个原始 logits，交叉熵内部处理 softmax。投影头 128 → ReLU → 64（首层输入输出均为 128），末端 L2 归一化。baseline 和 limited 跳过投影头。

main.py 的 views 对每张图独立随机旋转约 ±10.3°、平移约 ±2 像素，输入像素缩放到 [0,1]。losses.py 将两批视图拼成 2B 行，计算余弦相似度除以温度，屏蔽自身后计算 log_softmax。NT-Xent 的正例是另一视图中同位置的图。SupCon 对除自身外全部同类正例的负对数概率取均值，再平均所有锚点。默认 --tau 0.2，--lam_sup 和 --lam_unsup 均为 0.1。

固定种子打乱 60000 张训练图，前 5000 张作验证，其余 55000 张用于训练。--limit 仅截取训练池，0 代表全部。默认 semi 使用 5500 张有标签图和 49500 张无标签图，每步从有标签池重新抽取一批，与一批无标签图共同训练。两池独立计算对比损失，末批仅一张时跳过。验证集标签用于选模，不计入训练标签预算。limited 每轮遍历一次有标签池，与 semi 的更新次数不相等。各方案数据增强、更新次数及标签用量有差别，比较时需说明这些因素。

## 3. 验收与推理

- history.csv 按轮记录阶段、总损失、CE、SupCon、NT-Xent 和验证准确率。各损失是批次均值的平均，未使用项为零。unsup 预训练阶段没有分类评估，后续 probe 的轮数重新计数。
- curves.png 展示损失和验证准确率。按阶段分别看趋势，不能直接比较两个阶段的总损失量级。
- best.pt 是验证准确率最高的模型参数，unsup 另存 pretrain.pt。测试只在选模后进行。metrics.json 和 config.json 记录指标与设置。
- embedding.png 对同一批前 1500 张测试样本进行 PCA，按真实数字着色。横纵轴为前两个主成分，分别展示 h 和已训练的 z。二维投影会损失信息。
- comparison.csv 与 comparison.png 汇总本次命令的实验。delta_baseline_pp 为相对基线的准确率差，非负才达到 PPT 的准确率要求。semi 还应看 delta_limited_pp。若未达标，可根据验证集调整温度、损失权重或训练轮数，保留原结果，避免按测试集调参。

```bash
python predict.py results/sup/best.pt --root /opt/data/private/mqf/dataset --index 7
python predict.py results/sup/best.pt --image digit.png --invert
```

自备图请居中裁成正方形，白底黑字使用 --invert，黑底白字省略。预测使用 best.pt，预训练权重的分类器尚未训练。

## 4. 复现随包小实验

```bash
python main.py --root /opt/data/private/mqf/dataset --limit 2048 --epochs 3 --probe_epochs 3 --out check_run
```

demo 使用 CPU、Python 3.12、torch 2.15.0、torchvision 0.29.2、NumPy 2.3.5、scikit-learn 1.8.0、Matplotlib 3.10.8。不同平台可能存在数值差异。完整训练请去掉 --limit。数据集不随包分发。

第二轮实验 extended 采用同样的划分，主训练延长到 10 轮，线性评估延长到 20 轮。两轮都保留完整曲线与指标。为缩小压缩包，只保留 extended 权重。

```bash
python main.py --root /opt/data/private/mqf/dataset --limit 2048 --epochs 10 --probe_epochs 20 --out repeat
python predict.py extended/sup/best.pt --root /opt/data/private/mqf/dataset --index 7
```
