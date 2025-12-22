# 标注工具 (labeling-tools)

该目录包含各种标注工具及相关资源，用于创建和编辑训练数据的标注。

## 工具列表

### 1. **LabelImg** - 用于创建YOLO格式的边界框标注

用于创建目标检测边界框标注，常见输出格式包括 YOLO、Pascal VOC 等。
* 支持格式：YOLO / VOC
#### 下载与安装
* GitHub 仓库：
https://github.com/heartexlabs/labelImg
* 推荐安装方式（Python）：
```bash
pip install labelImg
labelImg
```
* 启动后可在界面中选择保存格式为 YOLO
### 2. **LabelMe** - 用于创建多边形标注，可用于SAM训练数据
用于创建多边形标注，常用于实例分割或作为 SAM（Segment Anything） 的训练数据。
* 支持格式：JSON（多边形）
#### 下载与安装：
* GitHub 仓库：
https://github.com/wkentaro/labelme

* 推荐安装方式：
```bash
pip install labelme
labelme
```
* 标注结果为 JSON，可后续转换为 COCO / mask 格式

### 3. **CVAT** - 在线协作标注平台
基于 Web 的在线协作标注平台，支持多人协作和多种任务类型。

* 支持格式：YOLO / COCO / VOC / masks 等

#### 下载与部署：

* 官方网站：
https://www.cvat.ai/

* GitHub 仓库（本地部署）：
https://github.com/opencv/cvat

* Docker 部署（推荐）：
```bash
git clone https://github.com/opencv/cvat.git
cd cvat
docker compose up -d
```

* 浏览器访问 http://localhost:8080
## 使用说明

请参考各自工具的官方文档进行安装和使用。

## 自定义工具

该目录还包含一些自定义脚本：
- 格式转换工具（如YOLO到COCO格式）
- 数据集验证脚本
- 标注质量检查工具

## 格式转换

特别提供了YOLO到COCO格式的转换脚本，方便在不同框架间迁移数据。
