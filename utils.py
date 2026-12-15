import numpy as np
import torch
from pytorch_msssim import ms_ssim, ssim


def tensor_to_numpy(tensor_data, is_in_gpu=True):
    """Convert [C, H, W] tensor in [0, 1] to uint8 [H, W, C] numpy array."""
    tmp = torch.clip(tensor_data.mul(255.0), 0.0, 255.0)
    if is_in_gpu:
        tmp = tmp.byte().permute(1, 2, 0).cpu().numpy()
    else:
        tmp = tmp.byte().permute(1, 2, 0).numpy()
    return tmp


def reorder_image(img, input_order='HWC'):
    if input_order not in ('HWC', 'CHW'):
        raise ValueError(f"Wrong input_order {input_order}. Supported input_orders are 'HWC' and 'CHW'.")
    if img.ndim == 2:
        img = img[..., None]
    if input_order == 'CHW':
        img = img.transpose(1, 2, 0)
    return img


def calculate_psnr(img1, img2, crop_border=0, input_order='HWC'):
    """Calculate PSNR (Peak Signal-to-Noise Ratio) on [0, 255] images."""
    assert img1.shape == img2.shape, f'Image shapes are different: {img1.shape}, {img2.shape}.'
    img1 = reorder_image(img1, input_order=input_order).astype(np.float64)
    img2 = reorder_image(img2, input_order=input_order).astype(np.float64)

    if crop_border != 0:
        img1 = img1[crop_border:-crop_border, crop_border:-crop_border, ...]
        img2 = img2[crop_border:-crop_border, crop_border:-crop_border, ...]

    mse = np.mean((img1 - img2) ** 2)
    if mse == 0:
        return float('inf')
    return 20.0 * np.log10(255.0 / np.sqrt(mse))


def calc_ssim(sr, hr):
    val = ssim(sr.float().detach(), hr.float().detach(), data_range=1.0, size_average=False)
    return val.mean().cpu().item()


def calc_msssim(sr, hr):
    val = ms_ssim(sr.float().detach(), hr.float().detach(), data_range=1.0, size_average=False)
    return val.mean().cpu().item()
