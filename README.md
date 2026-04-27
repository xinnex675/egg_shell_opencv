<<<<<<< HEAD
# egg
=======
# EggShell Counter Volume Density

当前版本只保留一条流程：

- 从 `top/` 读取顶视图
- 从 `side_a/` 读取第一张侧视图
- 从 `side_b/` 读取第二张侧视图
- 用三视图估算碎蛋壳堆体体积
- 通过体积密度法反推原鸡蛋数量
- 可选地用标注数据训练回归模型，让程序学习“这些体积特征对应多少个鸡蛋”

推荐目录结构（更适合多组数据批处理）：

```text
data/
├─ sample_001/
│  ├─ top/
│  │  └─ IMG_1823.jpg
│  ├─ side_a/
│  │  └─ DSC_9001.jpg
│  └─ side_b/
│     └─ view_right.png
├─ sample_002/
│  ├─ top/
│  │  └─ a.jpg
│  ├─ side_a/
│  │  └─ b.jpg
│  └─ side_b/
│     └─ c.jpg
└─ sample_003/
   ├─ top/
   │  └─ top_view_01.bmp
   ├─ side_a/
   │  └─ left_view_07.jpg
   └─ side_b/
      └─ right_view_03.jpg
```

运行方式：

```bash
python main.py --dir data/
```

训练方式：

推荐把训练集和测试集分开，例如：

```text
train_data/
├─ 8/
│  ├─ sample_001/
│  │  ├─ top/
│  │  ├─ side_a/
│  │  └─ side_b/
├─ 12/
│  ├─ sample_014/
│  │  ├─ top/
│  │  ├─ side_a/
│  │  └─ side_b/

test_data/
├─ sample_x01/
│  ├─ top/
│  ├─ side_a/
│  └─ side_b/
```

自动生成标签并训练：

```bash
python main.py --train --train-dir train_data/
```

如果你已经有标签文件，也可以：

```csv
group_id,count
12/sample_001,12
9/sample_002,9
15/sample_003,15
```

然后运行：

```bash
python main.py --train --train-dir train_data/ --labels generate_labels.csv
```

训练完成后会生成：

```text
models/count_regressor.json
```

之后再跑预测时，如果这个模型文件存在，程序会优先使用训练回归结果，而不是只靠手工体积密度公式。

预测时单独使用测试目录：

```bash
python main.py --dir test_data/
```

输入规则：

- 优先使用“每组一个子目录”的结构，程序会在每个子目录里自动找 `top/`、`side_a/`、`side_b/` 三个子文件夹
- 每个视图子文件夹里放 1 张图片即可，图片名不用改，保持原始文件名就行
- 文件扩展名可以不同，例如 `IMG_1.png`、`DSC_2.jpg`、`view3.bmp`
- 也兼容旧结构：根目录下放 `top/`、`side_a/`、`side_b/` 三个总文件夹，再按同名文件配对
- 旧结构下仍然兼容 `_side_a`、`_left`、`_side_b`、`_right` 这类常见命名变体

主要参数：

- `config/config.yaml` 中的 `estimator.reference_egg_volume_ratio`
- `config/config.yaml` 中的 `estimator.shell_volume_density`
- `config/config.yaml` 中的 `estimator.side_balance_tolerance`
- `config/config.yaml` 中的 `estimator.regression_model`

说明：

- 三视图相比双视图，能补上第二个侧向轮廓，体积估计会更稳
- 当前结果仍然依赖拍摄视角尽量稳定，尤其是两个侧视图的尺度一致性
- 当前训练方案是“CV 分割 + 三视图体积特征 + 监督回归”，不是端到端深度学习分割
- 这一步最适合你现在的阶段，因为识别已经比较准，主要缺的是“体积特征到真实数量”的映射
>>>>>>> 53082f3 (initial commit)
