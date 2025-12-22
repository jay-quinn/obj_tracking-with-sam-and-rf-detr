# 目录说明

- 存放已转换为 SAM2 训练适配格式的数据。
- 图像均经过 letterbox 缩放到 1024×1024，灰色填充；标注同步变换。

# 结构

- images/ — 训练用图像（1024×1024，BGR/JPEG 等）
- annotations/ — 每张图像对应一个 JSON（同名基名）
- train_list.txt — 行表，列出参与训练的基名（不含扩展名）


- 每图一个 JSON，字段示例：
- image:
    - image_id: 数字索引
    - file_name: 对应图像文件名
    - height: 1024
    - width: 1024
    - date_captured: 可选
- annotations: 列表
    - id: 标注索引
    - bbox: [x, y, w, h]（已在新坐标系中缩放和平移）
    - area: w*h
    - segmentation: RLE 掩码（polygon 会被转换为 RLE）
- 说明：此处不包含 categories，符合 SAM2 训练所需的 per-image JSON 设计。
