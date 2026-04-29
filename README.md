<<<<<<< HEAD
# egg
=======
# EggShell Counter Volume Density

推荐目录结构：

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

>>>>>>> 53082f3 (initial commit)
