# -*- coding: utf-8 -*-
# Copyright (c) Facebook, Inc. and its affiliates.
import csv
import logging
import numpy as np
from typing import Any, Callable, Dict, List, Optional, Union
import av
import torch
from torch.utils.data.dataset import Dataset

from detectron2.utils.file_io import PathManager

from ..utils import maybe_prepend_base_path
from .frame_selector import FrameSelector, FrameTsList

_AVError = getattr(av, "AVError", OSError)

FrameList = List[av.frame.Frame]
FrameTransform = Callable[[torch.Tensor], torch.Tensor]

logger = logging.getLogger(__name__)


def list_keyframes(video_fpath: str, video_stream_idx: int = 0) -> FrameTsList:
    """Returns [] if the video cannot be read."""
    try:
        with PathManager.open(video_fpath, "rb") as io:
            container = av.open(io, mode="r")
            stream = container.streams.video[video_stream_idx]
            keyframes = []
            pts = -1
            # a forward seek may still land on an earlier packet: this many in a row are retried
            backward_seeks_left = 2
            while True:
                seek_error = (
                    f"List keyframes: Error seeking video file {video_fpath}, "
                    f"video stream {video_stream_idx}, pts {pts + 1}"
                )
                try:
                    container.seek(pts + 1, backward=False, any_frame=False, stream=stream)
                except _AVError as e:
                    # raised past the end of the video: what was found so far is the answer
                    logger.debug(f"{seek_error}, AV error: {e}")
                    return keyframes
                except OSError as e:
                    logger.warning(f"{seek_error}, OS error: {e}")
                    return []
                packet = next(container.demux(video=video_stream_idx))
                if packet.pts is not None and packet.pts <= pts:
                    logger.warning(
                        f"Video file {video_fpath}, stream {video_stream_idx}: "
                        f"bad seek for packet {pts + 1} (got packet {packet.pts}), "
                        f"tolerance {backward_seeks_left}."
                    )
                    backward_seeks_left -= 1
                    if backward_seeks_left == 0:
                        return []
                    pts += 1
                    continue
                backward_seeks_left = 2
                pts = packet.pts
                if pts is None:
                    return keyframes
                if packet.is_keyframe:
                    keyframes.append(pts)
    except OSError as e:
        logger.warning(
            f"List keyframes: Error opening video file container {video_fpath}, OS error: {e}"
        )
    except RuntimeError as e:
        logger.warning(
            f"List keyframes: Error opening video file container {video_fpath}, "
            f"Runtime error: {e}"
        )
    return []


def read_keyframes(
    video_fpath: str, keyframes: FrameTsList, video_stream_idx: int = 0
) -> FrameList:
    """Stops at the first timestamp whose frame cannot be read."""
    try:
        with PathManager.open(video_fpath, "rb") as io:
            container = av.open(io)
            stream = container.streams.video[video_stream_idx]
            frames = []
            for pts in keyframes:
                seek_error = (
                    f"Read keyframes: Error seeking video file {video_fpath}, "
                    f"video stream {video_stream_idx}, pts {pts}"
                )
                try:
                    container.seek(pts, any_frame=False, stream=stream)
                    frames.append(next(container.decode(video=0)))
                    continue
                except _AVError as e:
                    logger.warning(f"{seek_error}, AV error: {e}")
                except OSError as e:
                    logger.warning(f"{seek_error}, OS error: {e}")
                except StopIteration:
                    logger.warning(
                        f"Read keyframes: Error decoding frame from {video_fpath}, "
                        f"video stream {video_stream_idx}, pts {pts}"
                    )
                break
            container.close()
            return frames
    except OSError as e:
        logger.warning(
            f"Read keyframes: Error opening video file container {video_fpath}, OS error: {e}"
        )
    except RuntimeError as e:
        logger.warning(
            f"Read keyframes: Error opening video file container {video_fpath}, Runtime error: {e}"
        )
    return []


def video_list_from_file(video_list_fpath: str, base_path: Optional[str] = None):
    with PathManager.open(video_list_fpath, "r") as io:
        return [maybe_prepend_base_path(base_path, str(line.strip())) for line in io]


def read_keyframe_helper_data(fpath: str):
    """
    Reads a CSV file with the columns "video_id" (int) and "keyframes" (as
    "[1,11,21]") into a dict; on an error, keeps the rows read before it.
    """
    video_id_to_keyframes = {}
    try:
        with PathManager.open(fpath, "r") as io:
            rows = csv.reader(io)
            header = next(rows)
            video_id_idx = header.index("video_id")
            keyframes_idx = header.index("keyframes")
            for row in rows:
                video_id = int(row[video_id_idx])
                assert (
                    video_id not in video_id_to_keyframes
                ), f"Duplicate keyframes entry for video {fpath}"
                keyframes = row[keyframes_idx]
                video_id_to_keyframes[video_id] = (
                    [int(ts) for ts in keyframes[1:-1].split(",")] if len(keyframes) > 2 else []
                )
    except Exception as e:
        logger.warning(f"Error reading keyframe helper data from {fpath}: {e}")
    return video_id_to_keyframes


class VideoKeyframeDataset(Dataset):
    _EMPTY_FRAMES = torch.empty((0, 3, 1, 1))

    def __init__(
        self,
        video_list: List[str],
        category_list: Union[str, List[str], None] = None,
        frame_selector: Optional[FrameSelector] = None,
        transform: Optional[FrameTransform] = None,
        keyframe_helper_fpath: Optional[str] = None,
    ):
        """
        A category that is no list applies to all videos. The helper file
        gives the keyframes of videos by their index in `video_list`.
        """
        if type(category_list) is not list:
            category_list = [category_list] * len(video_list)
        assert len(video_list) == len(
            category_list
        ), "length of video and category lists must be equal"
        self.category_list = category_list
        self.video_list = video_list
        self.frame_selector = frame_selector
        self.transform = transform
        self.keyframe_helper_data = (
            read_keyframe_helper_data(keyframe_helper_fpath)
            if keyframe_helper_fpath is not None
            else None
        )

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        """Returns "images", float BGR [N, 3, H, W] before the transform, and "categories"."""
        empty = {"images": self._EMPTY_FRAMES, "categories": []}
        fpath = self.video_list[idx]
        helper = self.keyframe_helper_data
        keyframes = list_keyframes(fpath) if helper is None or idx not in helper else helper[idx]
        if not keyframes:
            return empty
        if self.frame_selector is not None:
            keyframes = self.frame_selector(keyframes)
        frames = read_keyframes(fpath, keyframes)
        if not frames:
            return empty
        frames = np.stack([frame.to_rgb().to_ndarray() for frame in frames])
        frames = torch.as_tensor(frames, device=torch.device("cpu"))
        frames = frames[..., [2, 1, 0]].permute(0, 3, 1, 2).float()
        if self.transform is not None:
            frames = self.transform(frames)
        return {"images": frames, "categories": [self.category_list[idx]]}

    def __len__(self):
        return len(self.video_list)
