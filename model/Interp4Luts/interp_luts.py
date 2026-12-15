import os
import sys

sys.path.append(os.path.abspath(os.path.dirname(__file__)))

import torch
import torch.nn as nn
from torch.autograd import Function
import linear_interp


class Interpolation4DFunction(Function):
    """CUDA-accelerated 4D tetrahedral LUT interpolation with ConditionsLUT."""

    @staticmethod
    def forward(ctx, input, lut, cond_lut, L=17, upscale=1, q=16):
        ctx.L = L
        ctx.upscale = upscale
        ctx.q = q
        ctx.save_for_backward(input, lut, cond_lut)

        img1 = input[:, 0:1, :, :].contiguous()
        img2 = input[:, 1:2, :, :].contiguous()
        img3 = input[:, 2:3, :, :].contiguous()
        img4 = input[:, 3:4, :, :].contiguous()
        b, c, h, w = img1.shape

        output = input.new_empty((b, c, h * upscale, w * upscale))
        linear_interp.interp_4d_forward(
            lut, cond_lut, img1, img2, img3, img4, output, L, upscale, q, w, h, b
        )
        return output

    @staticmethod
    def backward(ctx, grad_output):
        input, lut, cond_lut = ctx.saved_tensors

        img1 = input[:, 0:1, :, :].contiguous()
        img2 = input[:, 1:2, :, :].contiguous()
        img3 = input[:, 2:3, :, :].contiguous()
        img4 = input[:, 3:4, :, :].contiguous()
        b, c, h, w = img1.shape

        weight_grad = torch.zeros_like(input)
        linear_interp.interp_4d_backward(
            lut, cond_lut, weight_grad, img1, img2, img3, img4,
            grad_output.contiguous(), ctx.L, ctx.upscale, ctx.q, w, h, b
        )
        return (weight_grad, None, None, None, None, None)


class Interpolation4D(nn.Module):
    """Wrapper module for CUDA 4D LUT tetrahedral interpolation."""

    def __init__(self, q=16, l=17):
        super(Interpolation4D, self).__init__()
        self.q = q
        self.l = l

    def forward(self, inp, lut, cond_lut, upscale):
        return Interpolation4DFunction.apply(inp, lut, cond_lut, self.l, upscale, self.q)


if __name__ == '__main__':
    lut = torch.rand(17 ** 4, 16).cuda()
    cond_lut = torch.ones(16 ** 4, 8).cuda()
    imgs = torch.rand(1, 4, 48, 48).cuda() * 255.0

    model_4d = Interpolation4D(16, 17)
    out = model_4d(imgs, lut, cond_lut, 4)
    print('4D LUT CUDA output shape:', out.shape)
