"""
Wildlife video dataset loader -- WITH FRAME CACHING for training, plus a
direct-decode path for ad-hoc inference (e.g. the Streamlit demo) on
videos that were never part of the cached training set.

Two distinct read paths, by design:
  - TRAINING reads from the frame cache (_read_clip_from_cache) -- fast,
    pre-validated, no repeated video decoding.
  - AD-HOC / DEMO reads (read_clip_from_video) decode directly from a
    raw video file on the fly -- for a freshly-uploaded clip that was
    never cached, caching it first would be wasted work for a one-off read.
"""

import os
import csv
import time
import random
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

VIDEO_EXTS = (".mp4", ".avi", ".mov", ".mkv", ".MOV", ".MP4")
IGNORED_FILENAMES = {".DS_Store", "Thumbs.db", "desktop.ini"}
MIN_USABLE_FRAMES = 2


def _detect_classes(raw_dir):
    raw_dir = Path(raw_dir)
    return sorted([d.name for d in raw_dir.iterdir() if d.is_dir()])


def _list_videos(raw_dir, classes):
    raw_dir = Path(raw_dir)
    items = []
    for cls in classes:
        cls_dir = raw_dir / cls
        if not cls_dir.is_dir():
            continue
        for f in sorted(cls_dir.iterdir()):
            if not f.is_file() or f.name in IGNORED_FILENAMES:
                continue
            has_known_ext = f.suffix in VIDEO_EXTS or f.suffix.lower() in VIDEO_EXTS
            if has_known_ext or f.suffix == "":
                items.append((str(f), cls))
    return items


def _apply_read_timeouts(cap, open_timeout_ms=8000, read_timeout_ms=8000):
    try:
        cap.set(cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, open_timeout_ms)
        cap.set(cv2.CAP_PROP_READ_TIMEOUT_MSEC, read_timeout_ms)
    except Exception:
        pass


def _cache_path(raw_path, raw_dir, cache_dir, frame_size):
    rel = os.path.relpath(raw_path, raw_dir)
    cls, fname = os.path.split(rel)
    stem = os.path.splitext(fname)[0] if os.path.splitext(fname)[1] else fname
    return os.path.join(cache_dir, f"fs{frame_size}", cls, f"{stem}.npy")


def _extract_frames_to_cache(raw_path, cache_path, frame_size):
    cap = cv2.VideoCapture(raw_path)
    _apply_read_timeouts(cap)
    if not cap.isOpened():
        cap.release()
        return False, 0, False

    reported_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frames = []
    truncated = False
    max_frames_to_try = max(reported_total, 1) if reported_total > 0 else 100000

    for i in range(max_frames_to_try):
        ok, frame = cap.read()
        if not ok:
            truncated = (i > 0)
            break
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frame = cv2.resize(frame, (frame_size, frame_size))
        frames.append(frame)
    cap.release()

    if len(frames) < MIN_USABLE_FRAMES:
        return False, len(frames), truncated

    arr = np.stack(frames, axis=0).astype(np.uint8)
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    tmp_path = cache_path + ".tmp"
    with open(tmp_path, "wb") as fh:
        np.save(fh, arr)
    os.replace(tmp_path, cache_path)
    return True, len(frames), truncated


def build_frame_cache(raw_dir="data/raw", cache_dir="data/processed",
                       classes=None, frame_size=112, force=False):
    import concurrent.futures

    if classes is None:
        classes = _detect_classes(raw_dir)

    all_videos = _list_videos(raw_dir, classes)
    frame_counts = {}
    bad_files = []

    print(f"Building frame cache for {len(all_videos)} videos (frame_size={frame_size}, parallel=8)...")
    t_start = time.time()

    def _process_single(item):
        raw_path, cls = item
        cache_path = _cache_path(raw_path, raw_dir, cache_dir, frame_size)
        if not force and os.path.exists(cache_path):
            try:
                arr = np.load(cache_path, mmap_mode="r")
                if arr.shape[0] >= MIN_USABLE_FRAMES:
                    return raw_path, cache_path, arr.shape[0], False, False, cls
            except Exception:
                pass
        ok, n_frames, truncated = _extract_frames_to_cache(raw_path, cache_path, frame_size)
        return raw_path, cache_path, n_frames, ok, truncated, cls

    n_cached_already = 0
    n_newly_extracted = 0

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as executor:
        futures = [executor.submit(_process_single, v) for v in all_videos]
        for i, fut in enumerate(concurrent.futures.as_completed(futures)):
            raw_path, cache_path, n_frames, ok, truncated, cls = fut.result()
            if not ok and n_frames >= MIN_USABLE_FRAMES:  # Reused from disk
                frame_counts[raw_path] = (cache_path, n_frames)
                n_cached_already += 1
            elif ok:
                frame_counts[raw_path] = (cache_path, n_frames)
                n_newly_extracted += 1
            else:
                reason = "corrupted / unreadable" if n_frames == 0 else f"only {n_frames} usable frame(s)"
                bad_files.append((raw_path, cls, reason))

            if (i + 1) % 50 == 0 or (i + 1) == len(all_videos):
                elapsed = time.time() - t_start
                print(f"  processed {i + 1}/{len(all_videos)} ({elapsed:.1f}s elapsed)", end="\r")

    print()
    print(f"Frame cache ready: {len(frame_counts)} usable videos "
          f"({n_cached_already} reused, {n_newly_extracted} newly processed).")

    if bad_files:
        print(f"WARNING: {len(bad_files)} video(s) excluded:")
        for raw_path, cls, reason in bad_files:
            print(f"    [{cls}] {raw_path} -- {reason}")
        os.makedirs(cache_dir, exist_ok=True)
        with open(os.path.join(cache_dir, "excluded_corrupt_files.txt"), "w") as f:
            for raw_path, cls, reason in bad_files:
                f.write(f"{cls}\t{raw_path}\t{reason}\n")

    return frame_counts, bad_files


def _clip_starts(total_frames, clip_len, stride):
    if total_frames <= clip_len:
        return [0]
    starts = list(range(0, total_frames - clip_len + 1, stride))
    return starts or [0]


def build_splits(raw_dir="data/raw", splits_dir="data/splits", cache_dir="data/processed",
                  frame_size=112, clip_len=16, stride=8, val_frac=0.15, test_frac=0.15,
                  seed=42, force_cache_rebuild=False):
    random.seed(seed)
    os.makedirs(splits_dir, exist_ok=True)

    classes = _detect_classes(raw_dir)
    with open(os.path.join(splits_dir, "classes.txt"), "w") as f:
        f.write("\n".join(classes))

    frame_counts, bad_files = build_frame_cache(
        raw_dir=raw_dir, cache_dir=cache_dir, classes=classes,
        frame_size=frame_size, force=force_cache_rebuild)

    videos_by_class = {c: [] for c in classes}
    for raw_path, (cache_path, n_frames) in frame_counts.items():
        cls = os.path.relpath(raw_path, raw_dir).split(os.sep)[0]
        videos_by_class[cls].append((cache_path, n_frames))

    train_rows, val_rows, test_rows = [], [], []
    fallback_classes = []

    for cls, entries in videos_by_class.items():
        if not entries:
            continue
        random.shuffle(entries)
        if len(entries) >= 3:
            n = len(entries)
            n_val = max(1, int(n * val_frac))
            n_test = max(1, int(n * test_frac))
            val_v, test_v, train_v = entries[:n_val], entries[n_val:n_val+n_test], entries[n_val+n_test:]
            for vids, bucket in [(train_v, train_rows), (val_v, val_rows), (test_v, test_rows)]:
                for cache_path, n_frames in vids:
                    for s in _clip_starts(n_frames, clip_len, stride):
                        bucket.append((cache_path, s, cls))
        else:
            fallback_classes.append(cls)
            all_clips = []
            for cache_path, n_frames in entries:
                for s in _clip_starts(n_frames, clip_len, stride):
                    all_clips.append((cache_path, s, cls))
            random.shuffle(all_clips)
            n = len(all_clips)
            n_val = max(1, int(n * val_frac))
            n_test = max(1, int(n * test_frac))
            val_rows += all_clips[:n_val]
            test_rows += all_clips[n_val:n_val+n_test]
            train_rows += all_clips[n_val+n_test:]

    for name, rows in [("train", train_rows), ("val", val_rows), ("test", test_rows)]:
        with open(os.path.join(splits_dir, f"{name}.txt"), "w", newline="") as f:
            writer = csv.writer(f)
            for path, start, cls in rows:
                writer.writerow([path, start, cls])

    counts = {n: len(r) for n, r in [("train", train_rows), ("val", val_rows), ("test", test_rows)]}
    print(f"Classes detected: {classes}")
    print(f"Wrote splits to {splits_dir}: {counts}")
    if fallback_classes:
        print(f"WARNING: classes {fallback_classes} had <3 usable source videos -- leaky clip-level split.")
    return counts, fallback_classes


def load_classes(splits_dir="data/splits"):
    with open(os.path.join(splits_dir, "classes.txt")) as f:
        return [line.strip() for line in f if line.strip()]


def _read_clip_from_cache(cache_path, clip_len, start_frame=0):
    arr = np.load(cache_path, mmap_mode="r")
    total = arr.shape[0]
    end = min(start_frame + clip_len, total)
    frames = np.array(arr[start_frame:end])
    if frames.shape[0] < clip_len:
        if frames.shape[0] == 0:
            frame_size = arr.shape[1]
            frames = np.zeros((clip_len, frame_size, frame_size, 3), dtype=np.uint8)
        else:
            pad = frames[-1:].repeat(clip_len - frames.shape[0], axis=0)
            frames = np.concatenate([frames, pad], axis=0)
    clip = frames.astype(np.float32) / 255.0
    return torch.from_numpy(clip).permute(3, 0, 1, 2)


def read_clip_from_video(video_path, clip_len, frame_size, start_frame=0):
    """
    PUBLIC function for ad-hoc reads from a raw video file that was never
    part of the cached training set -- e.g. a freshly uploaded clip in the
    Streamlit demo (app.py). Decodes directly, on the fly, no caching
    (a one-off read doesn't benefit from a cache that would never be
    reused). This is the direct-decode counterpart to
    _read_clip_from_cache(), which training uses instead for speed.
    """
    cap = cv2.VideoCapture(video_path)
    _apply_read_timeouts(cap)
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

    frames = []
    last_valid = None
    for _ in range(clip_len):
        ok, frame = cap.read()
        if not ok:
            frame = last_valid if last_valid is not None else np.zeros((frame_size, frame_size, 3), dtype=np.uint8)
        else:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frame = cv2.resize(frame, (frame_size, frame_size))
            last_valid = frame
        frames.append(frame)
    cap.release()

    clip = np.stack(frames, axis=0).astype(np.float32) / 255.0
    return torch.from_numpy(clip).permute(3, 0, 1, 2)


class WildlifeClipDataset(Dataset):
    def __init__(self, split_file, classes, clip_len=16, frame_size=112, augment=False):
        self.items = []
        with open(split_file, newline="") as f:
            for row in csv.reader(f):
                if len(row) != 3:
                    continue
                path, start, cls = row
                self.items.append((path, int(start), cls))
        self.classes = classes
        self.class_to_idx = {c: i for i, c in enumerate(classes)}
        self.clip_len = clip_len
        self.frame_size = frame_size
        self.augment = augment

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        cache_path, start, cls = self.items[idx]
        clip = _read_clip_from_cache(cache_path, self.clip_len, start_frame=start)
        if self.augment:
            # 1. Random horizontal flip
            if random.random() < 0.5:
                clip = torch.flip(clip, dims=[-1])

            # 2. Random spatial crop and resize (80% - 100% scale) to break background memorization
            if random.random() < 0.7:
                C, T, H, W = clip.shape
                scale = random.uniform(0.8, 1.0)
                crop_h = int(H * scale)
                crop_w = int(W * scale)
                top = random.randint(0, H - crop_h)
                left = random.randint(0, W - crop_w)
                cropped = clip[:, :, top:top+crop_h, left:left+crop_w]
                cropped_2d = cropped.permute(1, 0, 2, 3)  # [T, C, crop_h, crop_w]
                resized_2d = torch.nn.functional.interpolate(cropped_2d, size=(H, W), mode="bilinear", align_corners=False)
                clip = resized_2d.permute(1, 0, 2, 3)     # [C, T, H, W]

            # 3. Random photometric jitter (brightness & contrast variance)
            if random.random() < 0.5:
                alpha = random.uniform(0.85, 1.15)
                beta = random.uniform(-0.05, 0.05)
                clip = torch.clamp(clip * alpha + beta, 0.0, 1.0)

        return clip, self.class_to_idx[cls]


if __name__ == "__main__":
    build_splits()
