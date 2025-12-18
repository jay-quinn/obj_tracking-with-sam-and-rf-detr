#!/usr/bin/env python3
"""
YOLO目标检测模块
"""

from ultralytics import YOLO
import supervision as sv


class YoloDetector:
    """
    YOLO目标检测类
    """

    def __init__(self, model_path=None, conf_threshold=0.25):
        """
        初始化YOLO检测器

        Args:
            model_path (str): YOLO模型文件路径
            conf_threshold (float): 置信度阈值
        """
        self.model_path = model_path or "yolo11n.pt"
        self.conf_threshold = conf_threshold
        self.model = YOLO(self.model_path)
        print(f"YOLO模型已加载: {self.model_path}")

    def detect(self, frame, conf=None):
        """
        在视频帧中检测目标

        Args:
            frame: 输入的视频帧
            conf (float): 置信度阈值，如果为None则使用初始化时的阈值

        Returns:
            detections: supervision.Detections 对象
        """
        conf_threshold = conf if conf is not None else self.conf_threshold

        # 运行YOLO检测
        results = self.model(frame, conf=conf_threshold, verbose=False)[0]

        # 转换为supervision格式
        detections = sv.Detections.from_ultralytics(results)

        return detections


def main():
    print("YOLO目标检测模块")
    # 示例用法
    detector = YoloDetector()
    print("YOLO检测器已初始化")
    print(f"模型路径: {detector.model_path}")
    print(f"置信度阈值: {detector.conf_threshold}")


if __name__ == "__main__":
    main()
