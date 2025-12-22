# 目录说明

存放用于“预处理→转为 SAM2 适配格式”之前的原始帧和标注。
每张图像对应一个 json 标注文件（与图像同目录）。

## 文件结构

* 图像：.jpg/.jpeg/.png 等
* 标注：与图像对应的 .json

## 标注格式（每图一 JSON）

- 顶层字段（至少包含以下其一）:
    - image：可选，图像元信息（例如 date_captured）
    - annotations：标注列表
- annotations 列表中每个对象包含:
    - segmentation：可为 RLE 字典或 polygon 列表
    - bbox：[x, y, w, h]，原图坐标系下的像素值
    - 其余字段可选（会被转换时忽略或重组）
