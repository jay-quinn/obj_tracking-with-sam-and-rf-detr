# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

# Import custom COCO dataset classes for Hydra instantiation
from .coco_raw_dataset import COCORawDataset
from .coco_segment_loader import COCOSegmentLoader

__all__ = ['COCORawDataset', 'COCOSegmentLoader']
