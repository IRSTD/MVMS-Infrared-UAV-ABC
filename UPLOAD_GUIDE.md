# 发布清单与操作步骤（代码+权重进 GitHub，数据进网盘）

## 一、放进 GitHub 仓库的东西（git 跟踪）

| 路径 | 内容 |
|---|---|
| `README.md` | 仓库首页说明（含网盘数据链接占位） |
| `README_zh.md` | 中文说明 |
| `LICENSE` | AGPL-3.0 许可 |
| `.gitignore` | 忽略缓存、运行产物 |
| `requirements.txt` | 依赖与版本锁定 |
| `runtime.py` | 版本注册 + 严格权重加载器 |
| `train.py` / `predict.py` / `validate.py` | 训练 / 推理 / 验证入口 |
| `models/yolov8n-abc.yaml` | A+B 推理网络定义（P2–P5 四级检测） |
| `modules/scale_route.py` | A 模块 SR-C2f |
| `modules/phase_p2_warm.py` | B 模块 PG-P2F |
| `modules/ssa_assigner.py` | C 模块 SSA 分配器 |
| `modules/ssa_callbacks.py` | C 模块训练回调 |
| `modules/__init__.py` | 包标识（空文件） |
| `weights/best.pt` | 最终训练权重（state-dict，5.4 MB） |
| `records/training_settings.json` | 历史训练超参与 SSA 调度记录 |
| `records/training_results.csv` | 150 轮训练曲线 |
| `records/verification.json` | 本地权重/前向/SSA 核对记录 |
| `SHA256SUMS.json` | 发布文件完整性哈希 |
| `data/dataset.yaml` | 数据配置（单类 aircraft，train/val/test 路径） |
| `data/images/{train,val,test}/.gitkeep` | 空目录占位 |
| `data/labels/{train,val,test}/.gitkeep` | 空目录占位 |

> `UPLOAD_GUIDE.md` 是内部操作指南，正式发布时可从仓库删除。

## 二、放进网盘的东西（不进 GitHub）

把本机划分好的数据集打包成一个压缩包，保持目录结构：

```
MVMS_dataset.zip
├── images/
│   ├── train/  (3093 张)
│   ├── val/    (527 张)
│   └── test/   (1075 张)
└── labels/
    ├── train/  (同名 .txt)
    ├── val/
    └── test/
```

- 网盘链接：https://pan.baidu.com/s/1jB1rbEyaLPAWPjA0uc-oxg?pwd=svxh ，提取码：`svxh`。
- 解压后放到仓库 `data/` 下，结构与 `data/dataset.yaml` 对应。

## 三、坚决不进仓库的东西

- 数据集图片、标签、压缩包本体；
- 原始修改版 Ultralytics 工程、旧训练分支、其他版本模型；
- 旧训练日志、临时脚本、标注工程文件、缓存文件；
- 含本机路径、地点、人员、设备编号、敏感设施背景的内容；
- 私人邮箱、账号信息。

## 四、具体操作步骤

1. 解压下载的骨架压缩包，得到 `MVMS-Infrared-UAV-ABC/` 文件夹。
2. 数据集已打包上传网盘：链接 https://pan.baidu.com/s/1jB1rbEyaLPAWPjA0uc-oxg?pwd=svxh ，提取码 `svxh`。
3. `README.md` 的 Dataset 段已填入上述链接和提取码。
4. GitHub 右上角 **New** 新建仓库：
   - 仓库名：`MVMS-Infrared-UAV-ABC`（或按论文命名）；
   - 可见性选 **Public**；
   - **不要勾选** Add a README file、.gitignore、license（仓库里已带）；
   - Create repository。
5. 在骨架文件夹内打开 Git Bash，执行：

```bash
git init
git add .
git commit -m "ABC infrared UAV detector: code, weights, MVMS dataset"
git branch -M main
git remote add origin https://github.com/IRSTD/<仓库名>.git
git push -u origin main
```

6. 推送完成后打开仓库主页，逐项确认：
   - README 正常渲染；
   - `weights/best.pt` 在；
   - `data/dataset.yaml` 在；
   - 目录结构与上表一致，没有混入数据集图片或临时文件。
7. 把 GitHub 仓库链接、网盘链接和提取码填入论文 Data Availability；论文引用待接收后补 DOI。

## 五、上传前自检

- [ ] 每张图片都有同名 `.txt`，标签 class id 全为 `0`；
- [ ] 文件名无中文、空格、特殊字符；
- [ ] 划分数量 train 3093 / val 527 / test 1075（共 4695 张）与论文一致；
- [ ] 元数据无本机路径、地点、人员、设备编号；
- [ ] 无其他数据集样本、旧日志、临时文件；
- [ ] 网盘链接长期有效，本地留有备份。

## 六、论文 Data Availability 示例（可粘贴）

> The source code and trained weights are available at `<GitHub 链接>`. The MVMS infrared UAV dataset is available via Baidu Netdisk (https://pan.baidu.com/s/1jB1rbEyaLPAWPjA0uc-oxg?pwd=svxh, access code `svxh`) or from the corresponding author on reasonable request.
