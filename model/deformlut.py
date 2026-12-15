import os
from math import ceil

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from model.deformlut_utils import (
    Feature_codec,
    FourSimplexInterp,
    ModulatedDeformConv,
    Normal_1x1Conv_Module,
    Short_2x2Conv_Module,
    round_func,
)


def make_model(args):
    mv_nc = getattr(args, 'mv_channels', 4)
    return DeformLUT_Network(args, mv_nc=mv_nc)


class DeformLUT_Network(nn.Module):
    """Multi-Frame Deformable Look-Up Table (DeformLUT) for Compressed Video Quality Enhancement.

    Supports three training/inference stages:
      - Stage '1': Full CNN training with ModulatedDeformConv across 4 scales.
      - Stage '2': Sampling & quantization-aware finetuning (explicit grid_sample + 1x1 conv).
      - Stage '3': LUT-converted finetuning & fast CUDA 4D-LUT inference (13 4D-LUTs total).
    """

    def __init__(self, args=None, in_nc=3, mv_nc=4, nf=32, lut_nf=64, base_ks=3, deform_ks=2):
        super(DeformLUT_Network, self).__init__()
        self.args = args
        self.in_nc = in_nc
        self.mv_nc = mv_nc
        self.deform_ks = deform_ks
        self.size_dk = deform_ks ** 2

        # ------------------------------------------------------------------
        # Motion Feature Modulation Network (MFMN)
        # ------------------------------------------------------------------
        self.dn_conv1 = nn.Sequential(
            nn.Conv2d(in_nc, nf, base_ks, stride=2, padding=base_ks // 2),
            nn.ReLU(inplace=True),
        )
        self.dn_conv2 = nn.Sequential(
            nn.Conv2d(nf, nf, base_ks, stride=2, padding=base_ks // 2),
            nn.ReLU(inplace=True),
        )
        self.dn_conv3 = nn.Sequential(
            nn.Conv2d(nf, nf, base_ks, stride=2, padding=base_ks // 2),
            nn.ReLU(inplace=True),
        )

        self.mv_conv = nn.Sequential(
            nn.Conv2d(mv_nc, nf, 3, 1, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(nf, nf, 3, 1, 1),
            nn.ReLU(inplace=True),
        )

        self.fused = Feature_codec(dim=nf, dim_out=nf)

        self.tr_conv = nn.Sequential(
            nn.Conv2d(nf, nf, base_ks, stride=1, padding=base_ks // 2),
            nn.ReLU(inplace=True),
            nn.Conv2d(nf, nf, base_ks, stride=1, padding=base_ks // 2),
            nn.ReLU(inplace=True),
        )

        self.up_conv1 = nn.Sequential(
            nn.ConvTranspose2d(nf + nf, nf, 4, stride=2, padding=1),
            nn.ReLU(inplace=True),
        )
        self.up_conv2 = nn.Sequential(
            nn.ConvTranspose2d(nf + nf, nf, 4, stride=2, padding=1),
            nn.ReLU(inplace=True),
        )
        self.up_conv3 = nn.Sequential(
            nn.ConvTranspose2d(nf + nf, nf, 4, stride=2, padding=1),
            nn.ReLU(inplace=True),
        )

        self.offset_mask_d0 = nn.Sequential(
            nn.Conv2d(nf, in_nc * 3 * self.size_dk, base_ks, padding=base_ks // 2)
        )
        self.offset_mask_d1 = nn.Sequential(
            nn.Conv2d(nf, in_nc * 3 * self.size_dk, base_ks, padding=base_ks // 2)
        )
        self.offset_mask_d2 = nn.Sequential(
            nn.Conv2d(nf, in_nc * 3 * self.size_dk, base_ks, padding=base_ks // 2)
        )
        self.offset_mask_d3 = nn.Sequential(
            nn.Conv2d(nf, in_nc * 3 * self.size_dk, base_ks, padding=base_ks // 2)
        )
        self.offset_mask = [
            self.offset_mask_d3,
            self.offset_mask_d2,
            self.offset_mask_d1,
            self.offset_mask_d0,
        ]

        # ------------------------------------------------------------------
        # Stage 1: Deformable Convolution Branches (3 frames x 4 scales = 12)
        # ------------------------------------------------------------------
        dcn_pad = ceil((deform_ks - 1) // 2)
        self.deform_conv_d0_0 = ModulatedDeformConv(1, lut_nf, deform_ks, padding=dcn_pad, deformable_groups=1)
        self.deform_conv_d1_0 = ModulatedDeformConv(1, lut_nf, deform_ks, padding=dcn_pad, deformable_groups=1)
        self.deform_conv_d2_0 = ModulatedDeformConv(1, lut_nf, deform_ks, padding=dcn_pad, deformable_groups=1)
        self.deform_conv_d3_0 = ModulatedDeformConv(1, lut_nf, deform_ks, padding=dcn_pad, deformable_groups=1)

        self.deform_conv_d0_1 = ModulatedDeformConv(1, lut_nf, deform_ks, padding=dcn_pad, deformable_groups=1)
        self.deform_conv_d1_1 = ModulatedDeformConv(1, lut_nf, deform_ks, padding=dcn_pad, deformable_groups=1)
        self.deform_conv_d2_1 = ModulatedDeformConv(1, lut_nf, deform_ks, padding=dcn_pad, deformable_groups=1)
        self.deform_conv_d3_1 = ModulatedDeformConv(1, lut_nf, deform_ks, padding=dcn_pad, deformable_groups=1)

        self.deform_conv_d0_2 = ModulatedDeformConv(1, lut_nf, deform_ks, padding=dcn_pad, deformable_groups=1)
        self.deform_conv_d1_2 = ModulatedDeformConv(1, lut_nf, deform_ks, padding=dcn_pad, deformable_groups=1)
        self.deform_conv_d2_2 = ModulatedDeformConv(1, lut_nf, deform_ks, padding=dcn_pad, deformable_groups=1)
        self.deform_conv_d3_2 = ModulatedDeformConv(1, lut_nf, deform_ks, padding=dcn_pad, deformable_groups=1)

        self.deform_conv = [
            [self.deform_conv_d3_0, self.deform_conv_d2_0, self.deform_conv_d1_0, self.deform_conv_d0_0],
            [self.deform_conv_d3_1, self.deform_conv_d2_1, self.deform_conv_d1_1, self.deform_conv_d0_1],
            [self.deform_conv_d3_2, self.deform_conv_d2_2, self.deform_conv_d1_2, self.deform_conv_d0_2],
        ]

        # TFEM subsequent 1x1 dense convolutions + PixelShuffle
        self.tail_d0_0 = Normal_1x1Conv_Module(nf=lut_nf, out_channels=1, module_upscale=1)
        self.tail_d1_0 = Normal_1x1Conv_Module(nf=lut_nf, out_channels=1, module_upscale=2)
        self.tail_d2_0 = Normal_1x1Conv_Module(nf=lut_nf, out_channels=1, module_upscale=4)
        self.tail_d3_0 = Normal_1x1Conv_Module(nf=lut_nf, out_channels=1, module_upscale=8)
        self.tail_0 = [self.tail_d3_0, self.tail_d2_0, self.tail_d1_0, self.tail_d0_0]

        self.tail_d0_1 = Normal_1x1Conv_Module(nf=lut_nf, out_channels=1, module_upscale=1)
        self.tail_d1_1 = Normal_1x1Conv_Module(nf=lut_nf, out_channels=1, module_upscale=2)
        self.tail_d2_1 = Normal_1x1Conv_Module(nf=lut_nf, out_channels=1, module_upscale=4)
        self.tail_d3_1 = Normal_1x1Conv_Module(nf=lut_nf, out_channels=1, module_upscale=8)
        self.tail_1 = [self.tail_d3_1, self.tail_d2_1, self.tail_d1_1, self.tail_d0_1]

        self.tail_d0_2 = Normal_1x1Conv_Module(nf=lut_nf, out_channels=1, module_upscale=1)
        self.tail_d1_2 = Normal_1x1Conv_Module(nf=lut_nf, out_channels=1, module_upscale=2)
        self.tail_d2_2 = Normal_1x1Conv_Module(nf=lut_nf, out_channels=1, module_upscale=4)
        self.tail_d3_2 = Normal_1x1Conv_Module(nf=lut_nf, out_channels=1, module_upscale=8)
        self.tail_2 = [self.tail_d3_2, self.tail_d2_2, self.tail_d1_2, self.tail_d0_2]

        # Multi-Scale Fusion Module (MSFM)
        self.conv_fuse = Short_2x2Conv_Module(
            in_channels=4,
            out_channels=1,
            nf=64,
            kernel_size=1,
            stride=1,
            padding=0,
            module_upscale=1,
        )

        # ------------------------------------------------------------------
        # Stage 2: Sampling Finetuning (1x1 conv replacing 2x2 deform conv)
        # ------------------------------------------------------------------
        self.de_p_d0 = nn.Conv2d(4, 64, 1, 1, 0)
        self.de_p_d1 = nn.Conv2d(4, 64, 1, 1, 0)
        self.de_p_d2 = nn.Conv2d(4, 64, 1, 1, 0)
        self.de_p_d3 = nn.Conv2d(4, 64, 1, 1, 0)
        self.deform_p = [self.de_p_d3, self.de_p_d2, self.de_p_d1, self.de_p_d0]

        self.de_c_d0 = nn.Conv2d(4, 64, 1, 1, 0)
        self.de_c_d1 = nn.Conv2d(4, 64, 1, 1, 0)
        self.de_c_d2 = nn.Conv2d(4, 64, 1, 1, 0)
        self.de_c_d3 = nn.Conv2d(4, 64, 1, 1, 0)
        self.deform_c = [self.de_c_d3, self.de_c_d2, self.de_c_d1, self.de_c_d0]

        self.de_n_d0 = nn.Conv2d(4, 64, 1, 1, 0)
        self.de_n_d1 = nn.Conv2d(4, 64, 1, 1, 0)
        self.de_n_d2 = nn.Conv2d(4, 64, 1, 1, 0)
        self.de_n_d3 = nn.Conv2d(4, 64, 1, 1, 0)
        self.deform_n = [self.de_n_d3, self.de_n_d2, self.de_n_d1, self.de_n_d0]

        # Lazy grid cache keyed by (H, W, device)
        self._p_k_cache = {}
        self._p_cache = {}

        # ------------------------------------------------------------------
        # Stage 3: LUT-Converted Parameters & Fast CUDA Interpolation
        # ------------------------------------------------------------------
        self.LUT_p0 = None
        self.LUT_p1 = None
        self.LUT_p2 = None
        self.LUT_p3 = None

        self.LUT_c0 = None
        self.LUT_c1 = None
        self.LUT_c2 = None
        self.LUT_c3 = None

        self.LUT_n0 = None
        self.LUT_n1 = None
        self.LUT_n2 = None
        self.LUT_n3 = None

        self.LUT_4d = None
        self.register_buffer('cond_LUT', None)

        self.lut_ps = None
        self.lut_cs = None
        self.lut_ns = None

        self._interp_4d = None

    def _get_interp_4d(self):
        if self._interp_4d is None:
            try:
                from model.Interp4Luts.interp_luts import Interpolation4D
            except ImportError as exc:
                raise ImportError(
                    "Failed to import compiled CUDA extension 'linear_interp' for Stage 3 inference. "
                    "Please build it first via: cd model/Interp4Luts && bash setup.sh"
                ) from exc
            self._interp_4d = Interpolation4D(q=16, l=17)
        return self._interp_4d

    def transfer_stage1_to_stage2_weights(self):
        """Copy trained 2x2 deformable conv weights into Stage 2 1x1 conv layers."""
        for src, dst in zip(
            [
                self.deform_conv_d0_0, self.deform_conv_d0_1, self.deform_conv_d0_2,
                self.deform_conv_d1_0, self.deform_conv_d1_1, self.deform_conv_d1_2,
                self.deform_conv_d2_0, self.deform_conv_d2_1, self.deform_conv_d2_2,
                self.deform_conv_d3_0, self.deform_conv_d3_1, self.deform_conv_d3_2,
            ],
            [
                self.de_p_d0, self.de_c_d0, self.de_n_d0,
                self.de_p_d1, self.de_c_d1, self.de_n_d1,
                self.de_p_d2, self.de_c_d2, self.de_n_d2,
                self.de_p_d3, self.de_c_d3, self.de_n_d3,
            ],
        ):
            dst.weight.data.copy_(src.weight.data.squeeze(1).reshape(64, 4).unsqueeze(2).unsqueeze(2))
            dst.bias.data.copy_(src.bias.data)

    def init_lut_params(self, device=None, q=16, l=17):
        """Allocate placeholder LUT Parameters and cond_LUT buffer for loading Stage 3 checkpoints."""
        if device is None:
            device = next(self.parameters()).device
        n_4d = l ** 4

        self.LUT_p0 = nn.Parameter(torch.zeros(n_4d, 1 * 1, dtype=torch.float32, device=device), requires_grad=True)
        self.LUT_p1 = nn.Parameter(torch.zeros(n_4d, 2 * 2, dtype=torch.float32, device=device), requires_grad=True)
        self.LUT_p2 = nn.Parameter(torch.zeros(n_4d, 4 * 4, dtype=torch.float32, device=device), requires_grad=True)
        self.LUT_p3 = nn.Parameter(torch.zeros(n_4d, 8 * 8, dtype=torch.float32, device=device), requires_grad=True)

        self.LUT_c0 = nn.Parameter(torch.zeros(n_4d, 1 * 1, dtype=torch.float32, device=device), requires_grad=True)
        self.LUT_c1 = nn.Parameter(torch.zeros(n_4d, 2 * 2, dtype=torch.float32, device=device), requires_grad=True)
        self.LUT_c2 = nn.Parameter(torch.zeros(n_4d, 4 * 4, dtype=torch.float32, device=device), requires_grad=True)
        self.LUT_c3 = nn.Parameter(torch.zeros(n_4d, 8 * 8, dtype=torch.float32, device=device), requires_grad=True)

        self.LUT_n0 = nn.Parameter(torch.zeros(n_4d, 1 * 1, dtype=torch.float32, device=device), requires_grad=True)
        self.LUT_n1 = nn.Parameter(torch.zeros(n_4d, 2 * 2, dtype=torch.float32, device=device), requires_grad=True)
        self.LUT_n2 = nn.Parameter(torch.zeros(n_4d, 4 * 4, dtype=torch.float32, device=device), requires_grad=True)
        self.LUT_n3 = nn.Parameter(torch.zeros(n_4d, 8 * 8, dtype=torch.float32, device=device), requires_grad=True)

        self.LUT_4d = nn.Parameter(torch.zeros(n_4d, 1 * 1, dtype=torch.float32, device=device), requires_grad=True)
        self.register_buffer('cond_LUT', torch.zeros(q ** 4, 8, dtype=torch.float32, device=device))

        self.lut_ps = [self.LUT_p3, self.LUT_p2, self.LUT_p1, self.LUT_p0]
        self.lut_cs = [self.LUT_c3, self.LUT_c2, self.LUT_c1, self.LUT_c0]
        self.lut_ns = [self.LUT_n3, self.LUT_n2, self.LUT_n1, self.LUT_n0]

    def load_luts_from_npy(self, luts_dir=None, device=None):
        """Load the 13 converted 4D-LUT .npy files and LUT_cond.npy into model parameters."""
        if luts_dir is None:
            luts_dir = self.args.converted_luts_folder
        if device is None:
            device = next(self.parameters()).device

        def _load_param(fname, out_cols):
            arr = np.load(os.path.join(luts_dir, fname)).astype(np.float32).reshape(-1, out_cols)
            return nn.Parameter(torch.from_numpy(arr).to(device=device), requires_grad=True)

        self.LUT_p0 = _load_param('LUT_p0.npy', 1 * 1)
        self.LUT_p1 = _load_param('LUT_p1.npy', 2 * 2)
        self.LUT_p2 = _load_param('LUT_p2.npy', 4 * 4)
        self.LUT_p3 = _load_param('LUT_p3.npy', 8 * 8)

        self.LUT_c0 = _load_param('LUT_c0.npy', 1 * 1)
        self.LUT_c1 = _load_param('LUT_c1.npy', 2 * 2)
        self.LUT_c2 = _load_param('LUT_c2.npy', 4 * 4)
        self.LUT_c3 = _load_param('LUT_c3.npy', 8 * 8)

        self.LUT_n0 = _load_param('LUT_n0.npy', 1 * 1)
        self.LUT_n1 = _load_param('LUT_n1.npy', 2 * 2)
        self.LUT_n2 = _load_param('LUT_n2.npy', 4 * 4)
        self.LUT_n3 = _load_param('LUT_n3.npy', 8 * 8)

        self.LUT_4d = _load_param('LUT_4d.npy', 1 * 1)

        cond_arr = np.load(os.path.join(luts_dir, 'LUT_cond.npy')).astype(np.float32)
        self.register_buffer('cond_LUT', torch.from_numpy(cond_arr).to(device=device))

        self.lut_ps = [self.LUT_p3, self.LUT_p2, self.LUT_p1, self.LUT_p0]
        self.lut_cs = [self.LUT_c3, self.LUT_c2, self.LUT_c1, self.LUT_c0]
        self.lut_ns = [self.LUT_n3, self.LUT_n2, self.LUT_n1, self.LUT_n0]

    def export_luts_to_npy(self, output_dir):
        """Export current Stage 3 LUT parameters and cond_LUT to .npy files."""
        if self.LUT_4d is None:
            raise RuntimeError("No Stage 3 LUT parameters are loaded to export.")
        os.makedirs(output_dir, exist_ok=True)
        lut_map = {
            'LUT_p0.npy': self.LUT_p0,
            'LUT_p1.npy': self.LUT_p1,
            'LUT_p2.npy': self.LUT_p2,
            'LUT_p3.npy': self.LUT_p3,
            'LUT_c0.npy': self.LUT_c0,
            'LUT_c1.npy': self.LUT_c1,
            'LUT_c2.npy': self.LUT_c2,
            'LUT_c3.npy': self.LUT_c3,
            'LUT_n0.npy': self.LUT_n0,
            'LUT_n1.npy': self.LUT_n1,
            'LUT_n2.npy': self.LUT_n2,
            'LUT_n3.npy': self.LUT_n3,
            'LUT_4d.npy': self.LUT_4d,
        }
        for fname, param in lut_map.items():
            np.save(os.path.join(output_dir, fname), param.detach().cpu().numpy())
        if self.cond_LUT is not None:
            np.save(os.path.join(output_dir, 'LUT_cond.npy'), self.cond_LUT.detach().cpu().numpy().astype(np.int8))

    @staticmethod
    def _get_p_k(N, device):
        kernel_size = 2
        p_k_x, p_k_y = np.meshgrid(
            range(-(kernel_size - 1) // 2, (kernel_size - 1) // 2 + 1),
            range(-(kernel_size - 1) // 2, (kernel_size - 1) // 2 + 1),
            indexing='ij',
        )
        p_k = np.concatenate((p_k_x.flatten(), p_k_y.flatten()))
        p_k = np.reshape(p_k, (1, 2 * N, 1, 1))
        return torch.from_numpy(p_k).to(device=device)

    @staticmethod
    def _get_p(h, w, N, device):
        p_0_x, p_0_y = np.meshgrid(range(1, h + 1), range(1, w + 1), indexing='ij')
        p_0_x = p_0_x.flatten().reshape(1, 1, h, w).repeat(N, axis=1)
        p_0_y = p_0_y.flatten().reshape(1, 1, h, w).repeat(N, axis=1)
        p_0 = np.concatenate((p_0_x, p_0_y), axis=1)
        return torch.from_numpy(p_0).to(device=device)

    def _get_p_k_tensor(self, device):
        key = str(device)
        if key not in self._p_k_cache:
            self._p_k_cache[key] = self._get_p_k(4, device)
        return self._p_k_cache[key]

    def _get_grids(self, H, W, device):
        key = (H, W, str(device))
        if key not in self._p_cache:
            self._p_cache[key] = [
                self._get_p(H // 8, W // 8, 4, device),
                self._get_p(H // 4, W // 4, 4, device),
                self._get_p(H // 2, W // 2, 4, device),
                self._get_p(H, W, 4, device),
            ]
        return self._p_cache[key]

    @staticmethod
    def _scale_grid(grid):
        _, H, W, _ = grid.shape
        grid_x = 2.0 * grid[:, :, :, :1] / max(W - 1, 1) - 1.0
        grid_y = 2.0 * grid[:, :, :, 1:] / max(H - 1, 1) - 1.0
        return torch.cat([grid_x, grid_y], dim=3)

    # ------------------------------------------------------------------
    # MFMN: Multi-Scale Offset & Mask Prediction
    # ------------------------------------------------------------------
    def offset_extraction(self, inputs_d0, mv):
        inputs_d1 = F.avg_pool2d(inputs_d0, kernel_size=(2, 2))
        inputs_d2 = F.avg_pool2d(inputs_d1, kernel_size=(2, 2))
        inputs_d3 = F.avg_pool2d(inputs_d2, kernel_size=(2, 2))
        inputs = [inputs_d3, inputs_d2, inputs_d1, inputs_d0]

        in_nc = self.in_nc
        n_off_msk = self.deform_ks * self.deform_ks

        # Feature extraction (with downsampling)
        out_lst = [inputs_d0]
        dn_conv = self.dn_conv1(out_lst[-1])
        out_lst.append(dn_conv)

        dn_conv = self.dn_conv2(out_lst[-1])
        mv_feat = self.mv_conv(mv)
        cat_feat = torch.cat([mv_feat, dn_conv], dim=1)
        dn_conv = self.fused(cat_feat)
        out_lst.append(dn_conv)

        dn_conv = self.dn_conv3(out_lst[-1])
        out_lst.append(dn_conv)

        out = self.tr_conv(out_lst[-1])

        features = [out]
        # Feature reconstruction (with upsampling)
        for i in range(4 - 1, 0, -1):
            up_conv = getattr(self, 'up_conv{}'.format(i))
            out = up_conv(torch.cat([out, out_lst[i]], dim=1))
            features.append(out)

        # Compute offset and mask
        off = []
        msk = []
        for i in range(len(features)):
            off_msk = self.offset_mask[i](features[i])
            off.append(off_msk[:, :in_nc * 2 * n_off_msk, ...])
            msk.append(torch.sigmoid(off_msk[:, in_nc * 2 * n_off_msk:, ...]))

        return inputs, off, msk

    # ------------------------------------------------------------------
    # Stage 1: Full CNN Training
    # ------------------------------------------------------------------
    def deform_process(self, i, inputs, off, msk):
        n_off_msk = self.deform_ks * self.deform_ks

        out_prev = F.relu(
            self.deform_conv[0][i](
                F.pad(inputs[i][:, :1, :, :], (0, 1, 0, 1), mode='replicate'),
                off[i][:, :2 * n_off_msk, :, :],
                msk[i][:, :n_off_msk, :, :],
            )
        )
        out_curt = F.relu(
            self.deform_conv[1][i](
                F.pad(inputs[i][:, 1:2, :, :], (0, 1, 0, 1), mode='replicate'),
                off[i][:, 2 * n_off_msk:4 * n_off_msk, :, :],
                msk[i][:, n_off_msk:2 * n_off_msk, :, :],
            )
        )
        out_next = F.relu(
            self.deform_conv[2][i](
                F.pad(inputs[i][:, 2:, :, :], (0, 1, 0, 1), mode='replicate'),
                off[i][:, 4 * n_off_msk:, :, :],
                msk[i][:, 2 * n_off_msk:, :, :],
            )
        )
        return self.tail_0[i](out_prev) + self.tail_1[i](out_curt) + self.tail_2[i](out_next)

    def stage1_process(self, inputs_d0, mv):
        inputs, off, msk = self.offset_extraction(inputs_d0, mv)

        fused_feat = []
        for i in range(len(inputs)):
            fused_feat.append(self.deform_process(i, inputs, off, msk))

        out = torch.cat([fused_feat[3], fused_feat[2], fused_feat[1], fused_feat[0]], dim=1)
        out = torch.tanh(out)
        out = self.conv_fuse(out)
        return out

    # ------------------------------------------------------------------
    # Shared Offset Sampling Helper for Stage 2 & Stage 3
    # ------------------------------------------------------------------
    def _sample_aligned_patches(self, tensor, off_i, msk_i, p, p_k):
        off_p = (off_i[:, :8, :, :] + p + p_k).permute(0, 2, 3, 1)
        off_c = (off_i[:, 8:16, :, :] + p + p_k).permute(0, 2, 3, 1)
        off_n = (off_i[:, 16:, :, :] + p + p_k).permute(0, 2, 3, 1)

        tensor_p = tensor[:, :1, :, :]
        tensor_c = tensor[:, 1:2, :, :]
        tensor_n = tensor[:, 2:, :, :]

        sample_p = [
            F.grid_sample(tensor_p, self._scale_grid(off_p[:, :, :, :2])),
            F.grid_sample(tensor_p, self._scale_grid(off_p[:, :, :, 2:4])),
            F.grid_sample(tensor_p, self._scale_grid(off_p[:, :, :, 4:6])),
            F.grid_sample(tensor_p, self._scale_grid(off_p[:, :, :, 6:])),
        ]
        sample_c = [
            F.grid_sample(tensor_c, self._scale_grid(off_c[:, :, :, :2])),
            F.grid_sample(tensor_c, self._scale_grid(off_c[:, :, :, 2:4])),
            F.grid_sample(tensor_c, self._scale_grid(off_c[:, :, :, 4:6])),
            F.grid_sample(tensor_c, self._scale_grid(off_c[:, :, :, 6:])),
        ]
        sample_n = [
            F.grid_sample(tensor_n, self._scale_grid(off_n[:, :, :, :2])),
            F.grid_sample(tensor_n, self._scale_grid(off_n[:, :, :, 2:4])),
            F.grid_sample(tensor_n, self._scale_grid(off_n[:, :, :, 4:6])),
            F.grid_sample(tensor_n, self._scale_grid(off_n[:, :, :, 6:])),
        ]

        sample_p = torch.cat(sample_p, dim=1) * msk_i[:, :4, :, :]
        sample_c = torch.cat(sample_c, dim=1) * msk_i[:, 4:8, :, :]
        sample_n = torch.cat(sample_n, dim=1) * msk_i[:, 8:, :, :]
        return sample_p, sample_c, sample_n

    # ------------------------------------------------------------------
    # Stage 2: Sampling Reconstruction Finetuning
    # ------------------------------------------------------------------
    def stage2_process(self, inputs_d0, mv, is_training):
        inputs, off, msk = self.offset_extraction(inputs_d0, mv)

        _, _, H, W = inputs_d0.shape
        ps = self._get_grids(H, W, inputs_d0.device)
        p_k = self._get_p_k_tensor(inputs_d0.device)

        out_list = []
        for i in range(4):
            sample_p, sample_c, sample_n = self._sample_aligned_patches(
                inputs[i], off[i], msk[i], ps[i], p_k
            )
            sample_p = round_func(255.0 * sample_p) / 255.0
            sample_c = round_func(255.0 * sample_c) / 255.0
            sample_n = round_func(255.0 * sample_n) / 255.0
            out_list.append(
                self.tail_0[i](self.deform_p[i](sample_p))
                + self.tail_1[i](self.deform_c[i](sample_c))
                + self.tail_2[i](self.deform_n[i](sample_n))
            )

        out = torch.cat([out_list[-1], out_list[-2], out_list[-3], out_list[-4]], dim=1)
        out = torch.tanh(out) * 0.5 + 0.5  # [0, 1]
        out = round_func(255.0 * out) / 255.0  # [0, 1]
        out = out * 2.0 - 1.0  # [-1, 1]

        out = self.conv_fuse(out)
        return out

    # ------------------------------------------------------------------
    # Stage 3: LUT-Convert Finetuning & Inference
    # ------------------------------------------------------------------
    def stage3_process(self, inputs_d0, mv, is_training):
        if self.LUT_4d is None or self.lut_ps is None:
            raise RuntimeError(
                "Stage 3 LUT parameters are not initialized. Call load_luts_from_npy() "
                "or load a Stage 3 checkpoint before running stage='3'."
            )

        inputs, off, msk = self.offset_extraction(inputs_d0, mv)

        _, _, H, W = inputs_d0.shape
        ps = self._get_grids(H, W, inputs_d0.device)
        p_k = self._get_p_k_tensor(inputs_d0.device)

        interp_4d = None if is_training else self._get_interp_4d()

        out_list = []
        for i in range(4):
            sample_p, sample_c, sample_n = self._sample_aligned_patches(
                inputs[i], off[i], msk[i], ps[i], p_k
            )
            sample_p = torch.clamp(round_func(255.0 * sample_p), 0.0, 255.0)
            sample_c = torch.clamp(round_func(255.0 * sample_c), 0.0, 255.0)
            sample_n = torch.clamp(round_func(255.0 * sample_n), 0.0, 255.0)

            upscale = int(2 ** (3 - i))
            lut_p = self.lut_ps[i]
            lut_c = self.lut_cs[i]
            lut_n = self.lut_ns[i]

            if is_training:
                out_scale = (
                    FourSimplexInterp(weight=lut_p, upscale=upscale, img_in=sample_p)
                    + FourSimplexInterp(weight=lut_c, upscale=upscale, img_in=sample_c)
                    + FourSimplexInterp(weight=lut_n, upscale=upscale, img_in=sample_n)
                )
            else:
                out_scale = (
                    interp_4d(sample_p, lut_p, self.cond_LUT, upscale)
                    + interp_4d(sample_c, lut_c, self.cond_LUT, upscale)
                    + interp_4d(sample_n, lut_n, self.cond_LUT, upscale)
                )
            out_list.append(out_scale)

        out = torch.cat([out_list[-1], out_list[-2], out_list[-3], out_list[-4]], dim=1)
        out = torch.tanh(out) * 0.5 + 0.5  # [0, 1]
        out = torch.clamp(round_func(255.0 * out), 0.0, 255.0)

        if is_training:
            out = FourSimplexInterp(weight=self.LUT_4d, upscale=1, img_in=out)
        else:
            out = interp_4d(out, self.LUT_4d, self.cond_LUT, 1)

        return out

    # ------------------------------------------------------------------
    # LUT Conversion Forward Pass
    # ------------------------------------------------------------------
    def convert_process(self, inp, conv='2x2'):
        if conv == '2x2':
            out_p_d0 = self.tail_d0_0(self.deform_p[3](inp))
            out_p_d1 = self.tail_d1_0(self.deform_p[2](inp))
            out_p_d2 = self.tail_d2_0(self.deform_p[1](inp))
            out_p_d3 = self.tail_d3_0(self.deform_p[0](inp))

            out_c_d0 = self.tail_d0_1(self.deform_c[3](inp))
            out_c_d1 = self.tail_d1_1(self.deform_c[2](inp))
            out_c_d2 = self.tail_d2_1(self.deform_c[1](inp))
            out_c_d3 = self.tail_d3_1(self.deform_c[0](inp))

            out_n_d0 = self.tail_d0_2(self.deform_n[3](inp))
            out_n_d1 = self.tail_d1_2(self.deform_n[2](inp))
            out_n_d2 = self.tail_d2_2(self.deform_n[1](inp))
            out_n_d3 = self.tail_d3_2(self.deform_n[0](inp))

            return [
                out_p_d0, out_p_d1, out_p_d2, out_p_d3,
                out_c_d0, out_c_d1, out_c_d2, out_c_d3,
                out_n_d0, out_n_d1, out_n_d2, out_n_d3,
            ]

        if conv == '1x4':
            out = self.conv_fuse(inp)
            return [out]

        raise ValueError(f"Unsupported conv mode in convert_process: {conv}")

    def forward(self, x, mv=None, stage='1', is_training=False):
        if stage in ('convert_2x2', 'convert_1x4'):
            conv_mode = '2x2' if stage == 'convert_2x2' else '1x4'
            return self.convert_process(x, conv=conv_mode)

        if stage in ('1', '2', '3'):
            if mv is None:
                raise ValueError(f"Motion vector tensor `mv` is required for stage='{stage}'.")
            mv = mv.clone()
            mv[:, 0, :, :] = mv[:, 0, :, :] / 1920.0
            mv[:, 1, :, :] = mv[:, 1, :, :] / 1080.0
            if mv.shape[1] >= 4:
                mv[:, 2, :, :] = mv[:, 2, :, :] / 1920.0
                mv[:, 3, :, :] = mv[:, 3, :, :] / 1080.0

            x_frames = x[:, :, 0, :, :]  # [B, 3, H, W]
            center = x_frames[:, 1:2, :, :]

            if stage == '1':
                return self.stage1_process(x_frames, mv) + center
            if stage == '2':
                return self.stage2_process(x_frames, mv, is_training) + center
            if stage == '3':
                return self.stage3_process(x_frames, mv, is_training) + center

        raise ValueError(f"Unknown stage '{stage}'. Expected '1', '2', '3', 'convert_2x2', or 'convert_1x4'.")
