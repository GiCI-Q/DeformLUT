import math
import torch
import torch.nn as nn
from torch.nn.modules.utils import _pair
from torchvision.ops import deform_conv2d


class ModulatedDeformConv(nn.Module):
    """Modulated Deformable Convolution v2 using torchvision.ops.deform_conv2d.

    Preserves the exact parameter names (``weight``, ``bias``) and shapes
    of mmdetection/DCNv2 for full checkpoint compatibility under PyTorch 2.x.
    """

    def __init__(
        self,
        in_channels,
        out_channels,
        kernel_size,
        stride=1,
        padding=0,
        dilation=1,
        groups=1,
        deformable_groups=1,
        bias=True,
    ):
        super(ModulatedDeformConv, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = _pair(kernel_size)
        self.stride = _pair(stride)
        self.padding = _pair(padding)
        self.dilation = _pair(dilation)
        self.groups = groups
        self.deformable_groups = deformable_groups
        self.with_bias = bias

        self.weight = nn.Parameter(
            torch.Tensor(out_channels, in_channels // groups, *self.kernel_size)
        )
        if bias:
            self.bias = nn.Parameter(torch.Tensor(out_channels))
        else:
            self.register_parameter('bias', None)
        self.reset_parameters()

    def reset_parameters(self):
        n = self.in_channels
        for k in self.kernel_size:
            n *= k
        stdv = 1.0 / math.sqrt(n)
        self.weight.data.uniform_(-stdv, stdv)
        if self.bias is not None:
            self.bias.data.zero_()

    def forward(self, x, offset, mask):
        return deform_conv2d(
            x,
            offset,
            self.weight,
            self.bias,
            stride=self.stride,
            padding=self.padding,
            dilation=self.dilation,
            mask=mask,
        )


def FourSimplexInterp(weight, upscale, img_in):
    """Differentiable 4D tetrahedral (four-simplex) interpolation in PyTorch."""
    img_in = torch.clamp(img_in, 0.0, 255.0)

    q = 2 ** 4
    L = 2 ** (8 - 4) + 1

    img_a1 = torch.floor_divide(img_in[:, 0:1, :, :], q).type(torch.int64)
    img_b1 = torch.floor_divide(img_in[:, 1:2, :, :], q).type(torch.int64)
    img_c1 = torch.floor_divide(img_in[:, 2:3, :, :], q).type(torch.int64)
    img_d1 = torch.floor_divide(img_in[:, 3:4, :, :], q).type(torch.int64)

    # Extract LSBs
    fa = img_in[:, 0:1, :, :] % q
    fb = img_in[:, 1:2, :, :] % q
    fc = img_in[:, 2:3, :, :] % q
    fd = img_in[:, 3:4, :, :] % q

    img_a2 = img_a1 + 1
    img_b2 = img_b1 + 1
    img_c2 = img_c1 + 1
    img_d2 = img_d1 + 1

    shape_out = (img_a1.shape[0], img_a1.shape[1], img_a1.shape[2], img_a1.shape[3], upscale, upscale)

    p0000 = weight[img_a1.flatten() * L * L * L + img_b1.flatten() * L * L + img_c1.flatten() * L + img_d1.flatten()].reshape(shape_out)
    p0001 = weight[img_a1.flatten() * L * L * L + img_b1.flatten() * L * L + img_c1.flatten() * L + img_d2.flatten()].reshape(shape_out)
    p0010 = weight[img_a1.flatten() * L * L * L + img_b1.flatten() * L * L + img_c2.flatten() * L + img_d1.flatten()].reshape(shape_out)
    p0011 = weight[img_a1.flatten() * L * L * L + img_b1.flatten() * L * L + img_c2.flatten() * L + img_d2.flatten()].reshape(shape_out)
    p0100 = weight[img_a1.flatten() * L * L * L + img_b2.flatten() * L * L + img_c1.flatten() * L + img_d1.flatten()].reshape(shape_out)
    p0101 = weight[img_a1.flatten() * L * L * L + img_b2.flatten() * L * L + img_c1.flatten() * L + img_d2.flatten()].reshape(shape_out)
    p0110 = weight[img_a1.flatten() * L * L * L + img_b2.flatten() * L * L + img_c2.flatten() * L + img_d1.flatten()].reshape(shape_out)
    p0111 = weight[img_a1.flatten() * L * L * L + img_b2.flatten() * L * L + img_c2.flatten() * L + img_d2.flatten()].reshape(shape_out)

    p1000 = weight[img_a2.flatten() * L * L * L + img_b1.flatten() * L * L + img_c1.flatten() * L + img_d1.flatten()].reshape(shape_out)
    p1001 = weight[img_a2.flatten() * L * L * L + img_b1.flatten() * L * L + img_c1.flatten() * L + img_d2.flatten()].reshape(shape_out)
    p1010 = weight[img_a2.flatten() * L * L * L + img_b1.flatten() * L * L + img_c2.flatten() * L + img_d1.flatten()].reshape(shape_out)
    p1011 = weight[img_a2.flatten() * L * L * L + img_b1.flatten() * L * L + img_c2.flatten() * L + img_d2.flatten()].reshape(shape_out)
    p1100 = weight[img_a2.flatten() * L * L * L + img_b2.flatten() * L * L + img_c1.flatten() * L + img_d1.flatten()].reshape(shape_out)
    p1101 = weight[img_a2.flatten() * L * L * L + img_b2.flatten() * L * L + img_c1.flatten() * L + img_d2.flatten()].reshape(shape_out)
    p1110 = weight[img_a2.flatten() * L * L * L + img_b2.flatten() * L * L + img_c2.flatten() * L + img_d1.flatten()].reshape(shape_out)
    p1111 = weight[img_a2.flatten() * L * L * L + img_b2.flatten() * L * L + img_c2.flatten() * L + img_d2.flatten()].reshape(shape_out)

    out = torch.zeros(shape_out, dtype=weight.dtype, device=weight.device)
    sz = img_a1.shape[0] * img_a1.shape[1] * img_a1.shape[2] * img_a1.shape[3]
    out = out.reshape(sz, -1)

    p0000, p0100, p1000, p1100 = p0000.reshape(sz, -1), p0100.reshape(sz, -1), p1000.reshape(sz, -1), p1100.reshape(sz, -1)
    p0001, p0101, p1001, p1101 = p0001.reshape(sz, -1), p0101.reshape(sz, -1), p1001.reshape(sz, -1), p1101.reshape(sz, -1)
    p0010, p0110, p1010, p1110 = p0010.reshape(sz, -1), p0110.reshape(sz, -1), p1010.reshape(sz, -1), p1110.reshape(sz, -1)
    p0011, p0111, p1011, p1111 = p0011.reshape(sz, -1), p0111.reshape(sz, -1), p1011.reshape(sz, -1), p1111.reshape(sz, -1)

    fa = fa.reshape(-1, 1)
    fb = fb.reshape(-1, 1)
    fc = fc.reshape(-1, 1)
    fd = fd.reshape(-1, 1)

    fab = fa > fb
    fac = fa > fc
    fad = fa > fd
    fbc = fb > fc
    fbd = fb > fd
    fcd = fc > fd

    i1 = i = torch.all(torch.cat([fab, fbc, fcd], dim=1), dim=1)
    out[i] = (q - fa[i]) * p0000[i] + (fa[i] - fb[i]) * p1000[i] + (fb[i] - fc[i]) * p1100[i] + (fc[i] - fd[i]) * p1110[i] + fd[i] * p1111[i]
    i2 = i = torch.all(torch.cat([~i1[:, None], fab, fbc, fbd], dim=1), dim=1)
    out[i] = (q - fa[i]) * p0000[i] + (fa[i] - fb[i]) * p1000[i] + (fb[i] - fd[i]) * p1100[i] + (fd[i] - fc[i]) * p1101[i] + fc[i] * p1111[i]
    i3 = i = torch.all(torch.cat([~i1[:, None], ~i2[:, None], fab, fbc, fad], dim=1), dim=1)
    out[i] = (q - fa[i]) * p0000[i] + (fa[i] - fd[i]) * p1000[i] + (fd[i] - fb[i]) * p1001[i] + (fb[i] - fc[i]) * p1101[i] + fc[i] * p1111[i]
    i4 = i = torch.all(torch.cat([~i1[:, None], ~i2[:, None], ~i3[:, None], fab, fbc], dim=1), dim=1)
    out[i] = (q - fd[i]) * p0000[i] + (fd[i] - fa[i]) * p0001[i] + (fa[i] - fb[i]) * p1001[i] + (fb[i] - fc[i]) * p1101[i] + fc[i] * p1111[i]

    i5 = i = torch.all(torch.cat([~fbc, fab, fac, fbd], dim=1), dim=1)
    out[i] = (q - fa[i]) * p0000[i] + (fa[i] - fc[i]) * p1000[i] + (fc[i] - fb[i]) * p1010[i] + (fb[i] - fd[i]) * p1110[i] + fd[i] * p1111[i]
    i6 = i = torch.all(torch.cat([~fbc, ~i5[:, None], fab, fac, fcd], dim=1), dim=1)
    out[i] = (q - fa[i]) * p0000[i] + (fa[i] - fc[i]) * p1000[i] + (fc[i] - fd[i]) * p1010[i] + (fd[i] - fb[i]) * p1011[i] + fb[i] * p1111[i]
    i7 = i = torch.all(torch.cat([~fbc, ~i5[:, None], ~i6[:, None], fab, fac, fad], dim=1), dim=1)
    out[i] = (q - fa[i]) * p0000[i] + (fa[i] - fd[i]) * p1000[i] + (fd[i] - fc[i]) * p1001[i] + (fc[i] - fb[i]) * p1011[i] + fb[i] * p1111[i]
    i8 = i = torch.all(torch.cat([~fbc, ~i5[:, None], ~i6[:, None], ~i7[:, None], fab, fac], dim=1), dim=1)
    out[i] = (q - fd[i]) * p0000[i] + (fd[i] - fa[i]) * p0001[i] + (fa[i] - fc[i]) * p1001[i] + (fc[i] - fb[i]) * p1011[i] + fb[i] * p1111[i]

    i9 = i = torch.all(torch.cat([~fbc, ~fac, fab, fbd], dim=1), dim=1)
    out[i] = (q - fc[i]) * p0000[i] + (fc[i] - fa[i]) * p0010[i] + (fa[i] - fb[i]) * p1010[i] + (fb[i] - fd[i]) * p1110[i] + fd[i] * p1111[i]
    i10 = i = torch.all(torch.cat([~fbc, ~fac, ~i9[:, None], fab, fad], dim=1), dim=1)
    out[i] = (q - fc[i]) * p0000[i] + (fc[i] - fa[i]) * p0010[i] + (fa[i] - fd[i]) * p1010[i] + (fd[i] - fb[i]) * p1011[i] + fb[i] * p1111[i]
    i11 = i = torch.all(torch.cat([~fbc, ~fac, ~i9[:, None], ~i10[:, None], fab, fcd], dim=1), dim=1)
    out[i] = (q - fc[i]) * p0000[i] + (fc[i] - fd[i]) * p0010[i] + (fd[i] - fa[i]) * p0011[i] + (fa[i] - fb[i]) * p1011[i] + fb[i] * p1111[i]
    i12 = i = torch.all(torch.cat([~fbc, ~fac, ~i9[:, None], ~i10[:, None], ~i11[:, None], fab], dim=1), dim=1)
    out[i] = (q - fd[i]) * p0000[i] + (fd[i] - fc[i]) * p0001[i] + (fc[i] - fa[i]) * p0011[i] + (fa[i] - fb[i]) * p1011[i] + fb[i] * p1111[i]

    i13 = i = torch.all(torch.cat([~fab, fac, fcd], dim=1), dim=1)
    out[i] = (q - fb[i]) * p0000[i] + (fb[i] - fa[i]) * p0100[i] + (fa[i] - fc[i]) * p1100[i] + (fc[i] - fd[i]) * p1110[i] + fd[i] * p1111[i]
    i14 = i = torch.all(torch.cat([~fab, ~i13[:, None], fac, fad], dim=1), dim=1)
    out[i] = (q - fb[i]) * p0000[i] + (fb[i] - fa[i]) * p0100[i] + (fa[i] - fd[i]) * p1100[i] + (fd[i] - fc[i]) * p1101[i] + fc[i] * p1111[i]
    i15 = i = torch.all(torch.cat([~fab, ~i13[:, None], ~i14[:, None], fac, fbd], dim=1), dim=1)
    out[i] = (q - fb[i]) * p0000[i] + (fb[i] - fd[i]) * p0100[i] + (fd[i] - fa[i]) * p0101[i] + (fa[i] - fc[i]) * p1101[i] + fc[i] * p1111[i]
    i16 = i = torch.all(torch.cat([~fab, ~i13[:, None], ~i14[:, None], ~i15[:, None], fac], dim=1), dim=1)
    out[i] = (q - fd[i]) * p0000[i] + (fd[i] - fb[i]) * p0001[i] + (fb[i] - fa[i]) * p0101[i] + (fa[i] - fc[i]) * p1101[i] + fc[i] * p1111[i]

    i17 = i = torch.all(torch.cat([~fab, ~fac, fbc, fad], dim=1), dim=1)
    out[i] = (q - fb[i]) * p0000[i] + (fb[i] - fc[i]) * p0100[i] + (fc[i] - fa[i]) * p0110[i] + (fa[i] - fd[i]) * p1110[i] + fd[i] * p1111[i]
    i18 = i = torch.all(torch.cat([~fab, ~fac, ~i17[:, None], fbc, fcd], dim=1), dim=1)
    out[i] = (q - fb[i]) * p0000[i] + (fb[i] - fc[i]) * p0100[i] + (fc[i] - fd[i]) * p0110[i] + (fd[i] - fa[i]) * p0111[i] + fa[i] * p1111[i]
    i19 = i = torch.all(torch.cat([~fab, ~fac, ~i17[:, None], ~i18[:, None], fbc, fbd], dim=1), dim=1)
    out[i] = (q - fb[i]) * p0000[i] + (fb[i] - fd[i]) * p0100[i] + (fd[i] - fc[i]) * p0101[i] + (fc[i] - fa[i]) * p0111[i] + fa[i] * p1111[i]
    i20 = i = torch.all(torch.cat([~fab, ~fac, ~i17[:, None], ~i18[:, None], ~i19[:, None], fbc], dim=1), dim=1)
    out[i] = (q - fd[i]) * p0000[i] + (fd[i] - fb[i]) * p0001[i] + (fb[i] - fc[i]) * p0101[i] + (fc[i] - fa[i]) * p0111[i] + fa[i] * p1111[i]

    i21 = i = torch.all(torch.cat([~fab, ~fac, ~fbc, fad], dim=1), dim=1)
    out[i] = (q - fc[i]) * p0000[i] + (fc[i] - fb[i]) * p0010[i] + (fb[i] - fa[i]) * p0110[i] + (fa[i] - fd[i]) * p1110[i] + fd[i] * p1111[i]
    i22 = i = torch.all(torch.cat([~fab, ~fac, ~fbc, ~i21[:, None], fbd], dim=1), dim=1)
    out[i] = (q - fc[i]) * p0000[i] + (fc[i] - fb[i]) * p0010[i] + (fb[i] - fd[i]) * p0110[i] + (fd[i] - fa[i]) * p0111[i] + fa[i] * p1111[i]
    i23 = i = torch.all(torch.cat([~fab, ~fac, ~fbc, ~i21[:, None], ~i22[:, None], fcd], dim=1), dim=1)
    out[i] = (q - fc[i]) * p0000[i] + (fc[i] - fd[i]) * p0010[i] + (fd[i] - fb[i]) * p0011[i] + (fb[i] - fa[i]) * p0111[i] + fa[i] * p1111[i]
    i24 = i = torch.all(torch.cat([~fab, ~fac, ~fbc, ~i21[:, None], ~i22[:, None], ~i23[:, None]], dim=1), dim=1)
    out[i] = (q - fd[i]) * p0000[i] + (fd[i] - fc[i]) * p0001[i] + (fc[i] - fb[i]) * p0011[i] + (fb[i] - fa[i]) * p0111[i] + fa[i] * p1111[i]

    out = out.reshape(shape_out)
    out = out.permute(0, 1, 2, 4, 3, 5).reshape(
        (img_a1.shape[0], img_a1.shape[1], img_a1.shape[2] * upscale, img_a1.shape[3] * upscale)
    )
    out = out / q
    return out


def round_func(input):
    """Straight-through estimator (STE / BPDA) for rounding quantization."""
    forward_value = torch.round(input)
    out = input.clone()
    out.data = forward_value.data
    return out


class Conv(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, dilation=1, bias=True):
        super(Conv, self).__init__()
        self.conv = nn.Conv2d(
            in_channels, out_channels, kernel_size,
            stride=stride, padding=padding, dilation=dilation, bias=bias
        )

    def forward(self, x):
        return self.conv(x)


class ActConv(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, dilation=1, bias=True):
        super(ActConv, self).__init__()
        self.conv = nn.Conv2d(
            in_channels, out_channels, kernel_size,
            stride=stride, padding=padding, dilation=dilation, bias=bias
        )
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.act(self.conv(x))


class DenseConv(nn.Module):
    def __init__(self, in_nf, nf=64):
        super(DenseConv, self).__init__()
        self.act = nn.ReLU()
        self.conv1 = Conv(in_nf, nf, 1)

    def forward(self, x):
        feat = self.act(self.conv1(x))
        out = torch.cat([x, feat], dim=1)
        return out


class Normal_1x1Conv_Module(nn.Module):
    def __init__(self, nf, out_channels, module_upscale):
        super(Normal_1x1Conv_Module, self).__init__()
        self.module = nn.Sequential(
            DenseConv(nf, nf),
            DenseConv(nf + 1 * nf, nf),
            DenseConv(nf + 2 * nf, nf),
            DenseConv(nf + 3 * nf, nf),
            Conv(5 * nf, out_channels * module_upscale ** 2, 1),
            nn.PixelShuffle(module_upscale) if module_upscale > 1 else nn.Identity(),
        )

    def forward(self, inp):
        return self.module(inp)


class Normal_2x2Conv_Module(nn.Module):
    def __init__(self, in_channels, out_channels, nf, kernel_size, stride, padding, module_upscale, dilation=1, bias=True):
        super(Normal_2x2Conv_Module, self).__init__()
        self.module = nn.Sequential(
            ActConv(in_channels, nf, kernel_size, stride, padding, dilation, bias),
            DenseConv(nf, nf),
            DenseConv(nf + 1 * nf, nf),
            DenseConv(nf + 2 * nf, nf),
            DenseConv(nf + 3 * nf, nf),
            Conv(5 * nf, out_channels * module_upscale ** 2, 1),
            nn.PixelShuffle(module_upscale) if module_upscale > 1 else nn.Identity(),
        )

    def forward(self, inp):
        return self.module(inp)


class Short_2x2Conv_Module(nn.Module):
    def __init__(self, in_channels, out_channels, nf, kernel_size, stride, padding, module_upscale, dilation=1, bias=True):
        super(Short_2x2Conv_Module, self).__init__()
        self.module = nn.Sequential(
            ActConv(in_channels, nf, kernel_size, stride, padding, dilation, bias),
            DenseConv(nf, nf),
            DenseConv(nf + 1 * nf, nf),
            DenseConv(nf + 2 * nf, nf),
            Conv(4 * nf, out_channels * module_upscale ** 2, 1),
        )

    def forward(self, inp):
        return self.module(inp)


class Feature_codec(nn.Module):
    """Spatial fusion module combining encoder and motion vector features."""

    def __init__(self, dim=64, dim_out=1):
        super(Feature_codec, self).__init__()
        self.stage1 = nn.Sequential(
            nn.Conv2d(dim * 2, dim, 3, 1, 1),
            nn.Conv2d(dim, dim, 3, 1, 1),
            nn.GELU(),
            nn.Conv2d(dim, dim, 3, 1, 1),
        )
        self.stage2 = nn.Sequential(
            nn.Conv2d(dim * 2 + dim, dim, 3, 1, 1),
            nn.GELU(),
            nn.Conv2d(dim, dim_out, 3, 1, 1),
        )

    def forward(self, inp):
        out = torch.cat([inp, self.stage1(inp)], dim=1)
        out = self.stage2(out)
        return out
