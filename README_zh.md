# 最终A+B+C模型发布包

这里只包含最终YOLOv8n+A+B+C，不包含任何其他模型或消融版本。

## 怎么使用

1. 新建Python 3.11环境，按显卡安装相互匹配的PyTorch、Torchvision，再执行 `python -m pip install -r requirements.txt`。
2. 检测图片/视频：`python predict.py --source 你的图片或视频路径 --device 0`；没有GPU可以将0改成cpu。
3. 测试数据集：`python validate.py --data 你的dataset.yaml路径 --split test --device 0`。
4. 可选重新训练：`python train.py --data 你的dataset.yaml路径 --device 0`，只训练完整A+B+C，随机初始化，不是断点续训。

## 数据集下载

数据集不包含在本仓库中，通过百度网盘获取：

- 链接：https://pan.baidu.com/s/1jB1rbEyaLPAWPjA0uc-oxg?pwd=svxh
- 提取码：`svxh`
- 下载后解压到 `data/` 目录，保持 `images/` 与 `labels/` 结构，与 `data/dataset.yaml` 对应。
- 数据集也可向通讯作者合理索取。

## 权重说明

`weights/best.pt`从最终AB_SSA实验的best.pt提取，保留权重数值和类别名，去掉原始序列化对象和私人路径。它是state_dict格式，必须通过 `runtime.load_model()` 加载，不能直接执行 `YOLO('weights/best.pt')`。

推理结构中有A和B；C作用于训练分配，不是推理层，因此YAML中没有单独的C层。提供C的代码是为了说明和支持完整配置的重新训练。

## 实际核对范围

- 原始权重与发布权重逐项比较，并比较相同输入下的FP32输出。
- 检查640输入、四级检测特征、预处理及NMS、SSA损失与反向传播。
- 本机没有重跑完整数据集指标或150轮训练；具体结果见 `records/verification.json`。
- README中的85.462/66.118/80.395/45.685来自历史训练CSV的验证记录，不应标成此次重新测试的test结果。
- 原训练项目是经过修改的Ultralytics分支；当前包采用官方8.3.9加必要的组件接入。能运行不等于重新训练的曲线和指标会逐位一致。

## 上传GitHub

将本文件夹的代码与权重上传到新仓库根目录即可；保留LICENSE和上游署名。权重约5.4 MiB，可直接上传。数据集本体不进仓库，按上面的网盘链接获取；不要把本机的来源核对文件、原训练日志和整份旧工程一起上传。

英文README作为仓库首页；投稿时在论文中按实际情况写代码/权重与数据集可用性声明。
