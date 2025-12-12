"""
COCO Raw Dataset for SAM2 training.

This module provides a dataset loader for COCO-format annotations,
following the SA1BRawDataset pattern where each image is treated
as a single-frame "video" for compatibility with SAM2's training pipeline.
"""

import os
from iopath.common.file_io import g_pathmgr

from .vos_raw_dataset import VOSRawDataset, VOSVideo, VOSFrame
from .coco_segment_loader import COCOSegmentLoader


class COCORawDataset(VOSRawDataset):
    """
    Dataset loader for COCO-format instance segmentation annotations.

    Each image is treated as a single-frame video to match SAM2's
    video-centric training architecture. Follows the pattern of
    SA1BRawDataset for single-image datasets.

    Args:
        img_folder: Path to directory containing images
        gt_folder: Path to directory containing COCO JSON annotations
        file_list_txt: Optional path to text file listing image basenames
                       (one per line, without extension)
        excluded_videos_list_txt: Optional path to text file listing
                                  basenames to exclude
        num_frames: Number of frames (should be 1 for image dataset)
    """

    def __init__(
        self,
        img_folder,
        gt_folder,
        file_list_txt=None,
        excluded_videos_list_txt=None,
        num_frames=1,
    ):
        self.img_folder = img_folder
        self.gt_folder = gt_folder
        self.num_frames = num_frames

        # Read the subset defined in file_list_txt
        if file_list_txt is not None:
            with g_pathmgr.open(file_list_txt, "r") as f:
                subset = [os.path.splitext(line.strip())[0] for line in f]
        else:
            # Auto-discover from img_folder
            subset = os.listdir(self.img_folder)
            subset = [
                os.path.splitext(path)[0]
                for path in subset
                if path.lower().endswith(('.jpg', '.jpeg', '.png'))
            ]

        # Read and process excluded files if provided
        if excluded_videos_list_txt is not None:
            with g_pathmgr.open(excluded_videos_list_txt, "r") as f:
                excluded_files = [os.path.splitext(line.strip())[0] for line in f]
        else:
            excluded_files = []

        # Filter out excluded files
        self.image_names = [
            name for name in subset if name not in excluded_files
        ]

        # Sort for reproducibility
        self.image_names.sort()

    def get_video(self, idx):
        """
        Get a "video" (single image) and its annotation loader.

        Args:
            idx: Index into self.image_names

        Returns:
            video: VOSVideo object representing the image as a 1-frame video
            segment_loader: COCOSegmentLoader for loading annotations
        """
        image_name = self.image_names[idx]

        # Find image file (try common extensions)
        image_path = None
        for ext in ['.jpg', '.jpeg', '.png', '.JPG', '.JPEG', '.PNG']:
            candidate = os.path.join(self.img_folder, image_name + ext)
            if g_pathmgr.exists(candidate):
                image_path = candidate
                break

        if image_path is None:
            raise FileNotFoundError(
                f"Could not find image file for {image_name} "
                f"in {self.img_folder}"
            )

        # Find annotation JSON
        annotation_path = os.path.join(self.gt_folder, image_name + '.json')
        if not g_pathmgr.exists(annotation_path):
            raise FileNotFoundError(
                f"Could not find annotation file {annotation_path}"
            )

        # Create segment loader
        segment_loader = COCOSegmentLoader(annotation_path)

        # Create single-frame video
        frames = []
        for frame_idx in range(self.num_frames):
            frames.append(VOSFrame(frame_idx, image_path=image_path))

        # Use image index as video ID
        video = VOSVideo(image_name, idx, frames)

        return video, segment_loader

    def __len__(self):
        return len(self.image_names)
