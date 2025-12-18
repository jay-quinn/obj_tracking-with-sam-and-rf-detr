#!/usr/bin/env python3
"""
SAM图像分割模块
"""

import sys
import torch
import numpy as np

sys.path.append('/home/nosudo/qianyj/rfdetr_ningde/sam2')
from sam2.build_sam import build_sam2_camera_predictor


class SamSegmenter:
    """
    SAM2图像分割和追踪类
    """

    def __init__(self, model_config="configs/sam2.1/sam2.1_hiera_s.yaml",
                 checkpoint_path=None, use_bf16=False):
        """
        初始化SAM分割器

        Args:
            model_config (str): SAM2模型配置文件路径
            checkpoint_path (str): SAM2检查点文件路径
            use_bf16 (bool): 是否使用BF16混合精度
        """
        self.model_config = model_config
        self.checkpoint_path = checkpoint_path
        self.use_bf16 = use_bf16

        # 构建SAM2模型
        self.predictor = build_sam2_camera_predictor(
            model_config,
            checkpoint_path,
            device="cuda" if torch.cuda.is_available() else "cpu"
        )

        self.initialized = False
        print(f"SAM2模型已加载")
        print(f"  配置: {model_config}")
        print(f"  检查点: {checkpoint_path}")
        print(f"  BF16: {use_bf16}")

    def initialize_with_detections(self, first_frame, detections):
        """
        使用检测结果初始化SAM2追踪

        Args:
            first_frame: 第一帧图像
            detections: supervision.Detections 对象

        Returns:
            bool: 是否成功初始化
        """
        if self.use_bf16:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                self.predictor.load_first_frame(first_frame)
        else:
            self.predictor.load_first_frame(first_frame)

        # 为每个检测添加提示
        for idx, bbox in enumerate(detections.xyxy):
            obj_id = idx + 1
            box = np.array(bbox, dtype=np.float32)

            if self.use_bf16:
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    self.predictor.add_new_prompt(frame_idx=0, obj_id=obj_id, bbox=box)
            else:
                self.predictor.add_new_prompt(frame_idx=0, obj_id=obj_id, bbox=box)

        self.initialized = True
        return True

    def track_frame(self, frame):
        """
        追踪当前帧

        Args:
            frame: 输入的视频帧

        Returns:
            tuple: (obj_ids, masks) 对象ID列表和掩码
        """
        if not self.initialized:
            return [], []

        if self.use_bf16:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out_obj_ids, out_mask_logits = self.predictor.track(frame)
        else:
            out_obj_ids, out_mask_logits = self.predictor.track(frame)

        # 转换掩码
        masks = (out_mask_logits > 0.0).cpu().numpy()
        if masks.ndim == 4:
            masks = masks.squeeze(1)

        return out_obj_ids, masks

    def reset(self):
        """重置追踪器状态"""
        self.predictor.reset_state()
        self.initialized = False


def main():
    print("SAM图像分割模块")
    # 示例用法
    segmenter = SamSegmenter()
    print("SAM分割器已初始化")


if __name__ == "__main__":
    main()
