import copy
import os
import random

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset


def get_patch(*args, patch_size=(64, 64), scale=4, prefix_ix_iy=None):
    ih, iw = args[0].shape[:2]
    tph = scale * patch_size[0]
    tpw = scale * patch_size[1]
    iph = patch_size[0]
    ipw = patch_size[1]

    if prefix_ix_iy is None:
        ix = random.randrange(0, iw - ipw + 1)
        iy = random.randrange(0, ih - iph + 1)
    else:
        ix, iy = prefix_ix_iy

    tx, ty = scale * ix, scale * iy
    return [a[ty:ty + tph, tx:tx + tpw, :] for a in args]


def set_channel(*args, n_channels=1):
    def _set_channel(img):
        if img.ndim == 2:
            img = np.expand_dims(img, axis=2)
        c = img.shape[2]
        if n_channels == 1 and c == 3:
            img = img[:, :, :1]
        elif n_channels == 3 and c == 1:
            img = np.concatenate([img] * n_channels, axis=2)
        return img

    return [_set_channel(a) for a in args]


def np2Tensor(*args, rgb_range=1):
    def _np2Tensor(img):
        np_transpose = np.ascontiguousarray(img.transpose((2, 0, 1)))
        tensor = torch.from_numpy(np_transpose).float()
        tensor.mul_(rgb_range / 255.0)
        return tensor.unsqueeze(0)

    return [_np2Tensor(a) for a in args]


def augment(*args, hflip=True, vflip=True, rot_n=0, prefix=False):
    if not prefix:
        hflip = random.random() < 0.5
        vflip = random.random() < 0.5
        rot_n = np.random.randint(0, 4)

    def _augment(img):
        if hflip:
            img = img[:, ::-1, :]
        if vflip:
            img = img[::-1, :, :]
        if rot_n != 0:
            img = np.rot90(img, rot_n)
        return img

    return [_augment(a) for a in args]


def _read_grayscale(path):
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"Failed to read grayscale image: {path}")
    return img


def _load_mv_pair(mv_dir, idx, max_idx):
    """Load 4-channel MV at frame `idx`.

    Supports both pre-stacked 4-channel `(H/4, W/4, 4)` `.npy` files and
    per-frame 2-channel `(H/4, W/4, 2)` `.npy` files (pairing `[mv_t, mv_{t+1}]`).
    """
    cur_path = os.path.join(mv_dir, f'{idx:05d}.npy')
    if not os.path.exists(cur_path):
        raise FileNotFoundError(f"Failed to read motion vector file: {cur_path}")
    mv_cur = np.load(cur_path)
    if mv_cur.ndim == 3 and mv_cur.shape[2] == 4:
        return mv_cur
    if mv_cur.ndim == 3 and mv_cur.shape[2] == 2:
        next_idx = min(max_idx, idx + 1)
        next_path = os.path.join(mv_dir, f'{next_idx:05d}.npy')
        if not os.path.exists(next_path):
            raise FileNotFoundError(f"Failed to read next-frame motion vector file: {next_path}")
        mv_next = np.load(next_path)
        return np.concatenate([mv_cur, mv_next], axis=2)
    raise ValueError(f"Expected MV shape (H/4, W/4, 2) or (H/4, W/4, 4), got {mv_cur.shape} at {cur_path}")


class CVCPDataloader(Dataset):
    """Training dataloader for the CVCP dataset (1080p Y-channel + 1/4-res MVs)."""

    def __init__(self, datadir, patch_size=(256, 256), rgb_range=1, iters=800000, frame_num=3, QP=37):
        gt_path = os.path.join(datadir, 'Uncompressed_IMG')
        if not os.path.isdir(gt_path):
            raise FileNotFoundError(f"CVCP dataset directory not found: {gt_path}")

        self.gt_sets = sorted(
            vid for vid in os.listdir(gt_path)
            if os.path.isdir(os.path.join(gt_path, vid))
        )
        if not self.gt_sets:
            raise RuntimeError(f"No video clip folders found under {gt_path}")

        self.datadir = datadir
        self.iters = iters
        self.patch_size = copy.deepcopy(patch_size)
        self.rgb_range = rgb_range
        self.frame_num = frame_num
        self.QP = QP

        if self.patch_size != -1:
            self.mv_patch_size = [int(self.patch_size[0] // 4), int(self.patch_size[1] // 4)]
        else:
            self.mv_patch_size = -1

    def __getitem__(self, idx):
        gt_set_name = self.gt_sets[idx % len(self.gt_sets)]
        gt_set = os.path.join(self.datadir, 'Uncompressed_IMG', gt_set_name)
        lq_set = os.path.join(self.datadir, 'Compressed_IMG', f'QP{self.QP}', gt_set_name)
        mv_set = os.path.join(self.datadir, 'Compressed_MV', f'QP{self.QP}', gt_set_name)

        frame_index = random.randint(0, 31)
        lq_frames = []
        for i in range(self.frame_num):
            key_index = max(0, min(31, frame_index - self.frame_num // 2 + i))
            lq = _read_grayscale(os.path.join(lq_set, f'{key_index:05d}.png'))
            lq_frames.append(lq)

        gt = _read_grayscale(os.path.join(gt_set, f'{frame_index:05d}.png'))
        mv = _load_mv_pair(mv_set, frame_index, max_idx=31)

        lq_frames = set_channel(*lq_frames, n_channels=1)
        gt_frames = set_channel(gt, n_channels=1)

        if self.mv_patch_size != -1:
            mv_h, mv_w = mv.shape[:2]
            iph, ipw = self.mv_patch_size[0], self.mv_patch_size[1]
            ix = random.randrange(0, mv_w - ipw + 1)
            iy = random.randrange(0, mv_h - iph + 1)

            lq_frames = get_patch(*lq_frames, patch_size=self.mv_patch_size, scale=4, prefix_ix_iy=(ix, iy))
            gt_frames = get_patch(*gt_frames, patch_size=self.mv_patch_size, scale=4, prefix_ix_iy=(ix, iy))
            mv_frames = get_patch(mv, patch_size=self.mv_patch_size, scale=1, prefix_ix_iy=(ix, iy))
        else:
            mv_frames = [mv]

        hflip = random.random() < 0.5
        vflip = random.random() < 0.5
        lq_frames = augment(*lq_frames, hflip=hflip, vflip=vflip, rot_n=0, prefix=True)
        gt_frames = augment(*gt_frames, hflip=hflip, vflip=vflip, rot_n=0, prefix=True)
        mv_frames = augment(*mv_frames, hflip=hflip, vflip=vflip, rot_n=0, prefix=True)

        lq_tensors = np2Tensor(*lq_frames, rgb_range=self.rgb_range)
        gt_tensors = np2Tensor(*gt_frames, rgb_range=self.rgb_range)
        mv_tensors = np2Tensor(*mv_frames, rgb_range=255)

        lq = torch.cat(lq_tensors, dim=0)
        gt = torch.cat(gt_tensors, dim=0)
        mv = torch.cat(mv_tensors, dim=0)

        return lq, gt, mv, self.QP

    def __len__(self):
        return self.iters


class HEVC_TEST_Dataloader(Dataset):
    """Evaluation dataloader for JCT-VC HEVC test sequences (Y-channel PNGs + 1/4-res MVs).

    Supports both flat layout (`Raw_img/<seq>`, `Compressed_img/QP<qp>/<seq>`, `MV/QP<qp>/<seq>`)
    and class-grouped layout (`Uncompressed_IMG/<Class>/<seq>`, `Compressed_IMG/<Class>/QP<qp>/<seq>`,
    `Compressed_MV/<Class>/QP<qp>/<seq>`).
    """

    def __init__(self, datadir, QP=37, rgb_range=1, frame_num=3, gt_set_name='FourPeople_1280x720_60'):
        self.frame_num = frame_num
        self.datadir = datadir
        self.QP = QP
        self.rgb_range = rgb_range

        flat_gt = os.path.join(self.datadir, 'Raw_img', gt_set_name)
        if os.path.isdir(flat_gt):
            self.gt_set = flat_gt
            self.lq_set = os.path.join(self.datadir, 'Compressed_img', f'QP{self.QP}', gt_set_name)
            self.mv_set = os.path.join(self.datadir, 'MV', f'QP{self.QP}', gt_set_name)
        else:
            self.gt_set, self.lq_set, self.mv_set = self._resolve_class_dirs(gt_set_name)

        if not os.path.isdir(self.gt_set):
            raise FileNotFoundError(f"HEVC test sequence directory not found: {self.gt_set}")

        self.frame_files = sorted(f for f in os.listdir(self.gt_set) if f.endswith('.png'))
        self.num_frames = len(self.frame_files)
        if self.num_frames == 0:
            raise RuntimeError(f"No PNG frames found in {self.gt_set}")

        self.has_mv = os.path.isdir(self.mv_set)
        if not self.has_mv:
            print(f"[Warning] MV directory not found at '{self.mv_set}'; falling back to zero MVs.")

    def _resolve_class_dirs(self, gt_set_name):
        uncomp_root = os.path.join(self.datadir, 'Uncompressed_IMG')
        if os.path.isdir(uncomp_root):
            for cls_name in sorted(os.listdir(uncomp_root)):
                cand_gt = os.path.join(uncomp_root, cls_name, gt_set_name)
                if os.path.isdir(cand_gt):
                    cand_lq = os.path.join(self.datadir, 'Compressed_IMG', cls_name, f'QP{self.QP}', gt_set_name)
                    cand_mv = os.path.join(self.datadir, 'Compressed_MV', cls_name, f'QP{self.QP}', gt_set_name)
                    if not os.path.isdir(cand_mv):
                        cand_mv = os.path.join(self.datadir, 'MV', cls_name, f'QP{self.QP}', gt_set_name)
                    return cand_gt, cand_lq, cand_mv
        raise FileNotFoundError(
            f"Sequence '{gt_set_name}' not found under '{self.datadir}/Raw_img' or '{uncomp_root}/<Class>'."
        )

    def __getitem__(self, idx):
        lq_frames = []
        for i in range(self.frame_num):
            key_index = max(0, min(self.num_frames - 1, idx - self.frame_num // 2 + i))
            lq = _read_grayscale(os.path.join(self.lq_set, f'{key_index:05d}.png'))
            lq_frames.append(lq)

        gt = _read_grayscale(os.path.join(self.gt_set, f'{idx:05d}.png'))
        if self.has_mv:
            mv = _load_mv_pair(self.mv_set, idx, max_idx=self.num_frames - 1)
        else:
            h, w = gt.shape[:2]
            mv = np.zeros((h // 4, w // 4, 4), dtype=np.float32)

        lq_frames = set_channel(*lq_frames, n_channels=1)
        gt_frames = set_channel(gt, n_channels=1)

        lq_tensors = np2Tensor(*lq_frames, rgb_range=self.rgb_range)
        gt_tensors = np2Tensor(*gt_frames, rgb_range=self.rgb_range)
        mv_tensors = np2Tensor(mv, rgb_range=255)

        lq = torch.cat(lq_tensors, dim=0)
        gt = torch.cat(gt_tensors, dim=0)
        mv = torch.cat(mv_tensors, dim=0)

        return lq, gt, mv, self.QP

    def __len__(self):
        return self.num_frames
