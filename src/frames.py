from pathlib import Path

import cv2
import numpy as np


def extract_frames(video_path, num_frames=16):
    """Extracts evenly-spaced frames from a video.

    Returns:
        frames: list of (frame_index, RGB numpy array)
        info:   dict with total_frames and fps
    """
    video_path = str(Path(video_path))
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f" The video couldn't be opened: {video_path}")

    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    frames = []

    if total > 0:
        idxs = np.linspace(0, total - 1, min(num_frames, total)).astype(int)
        for i in sorted(set(idxs.tolist())):
            cap.set(cv2.CAP_PROP_POS_FRAMES, i)
            ok, bgr = cap.read()
            if not ok:
                continue
            frames.append((i, cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)))
    else:
        # Some videos don't provide the frame count, so read them sequentially instead.
        all_frames = []
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            all_frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        total = len(all_frames)
        if total > 0:
            idxs = np.linspace(0, total - 1, min(num_frames, total)).astype(int)
            frames = [(int(i), all_frames[i]) for i in sorted(set(idxs.tolist()))]

    cap.release()
    return frames, {"total_frames": total, "fps": fps}