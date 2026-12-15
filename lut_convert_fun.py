import os
import numpy as np
import torch


def _build_4d_grid(q=16, device='cuda'):
    """Build quantized 4D lookup grid of shape (L^4, 4) with L = 256 // q + 1."""
    base = torch.arange(0, 257, q, device=device)
    base[-1] -= 1
    L = base.size(0)

    first = base.unsqueeze(1).repeat(1, L).reshape(-1)
    second = base.repeat(L)
    onebytwo = torch.stack([first, second], dim=1)

    third = base.unsqueeze(1).repeat(1, L * L).reshape(-1)
    onebytwo = onebytwo.repeat(L, 1)
    onebythree = torch.cat([third.unsqueeze(1), onebytwo], dim=1)

    fourth = base.unsqueeze(1).repeat(1, L * L * L).reshape(-1)
    onebythree = onebythree.repeat(L, 1)
    onebyfourth = torch.cat([fourth.unsqueeze(1), onebythree], dim=1)
    return onebyfourth


def _chunked_forward(model, inp, stage, chunk_size=16384):
    """Run LUT conversion forward pass in chunks to keep GPU memory bounded."""
    n = inp.shape[0]
    outputs = None
    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        out_chunk = model(inp[start:end], None, stage, False)
        if outputs is None:
            outputs = [[] for _ in range(len(out_chunk))]
        for idx, tensor in enumerate(out_chunk):
            outputs[idx].append(tensor.cpu().numpy())
    return [np.concatenate(parts, axis=0) for parts in outputs]


def convert_2x2_lut(luts_dir, model, chunk_size=16384):
    """Convert the 12 TFEM branches (3 frames x 4 scales) into 4D-LUTs."""
    os.makedirs(luts_dir, exist_ok=True)
    device = next(model.parameters()).device

    with torch.no_grad():
        model.eval()
        onebyfourth = _build_4d_grid(q=16, device=device)
        inp = onebyfourth.unsqueeze(-1).unsqueeze(-1).float() / 255.0  # [17^4, 4, 1, 1]

        outputs = _chunked_forward(model, inp, stage='convert_2x2', chunk_size=chunk_size)

        names = [
            'LUT_p0', 'LUT_p1', 'LUT_p2', 'LUT_p3',
            'LUT_c0', 'LUT_c1', 'LUT_c2', 'LUT_c3',
            'LUT_n0', 'LUT_n1', 'LUT_n2', 'LUT_n3',
        ]
        for name, arr in zip(names, outputs):
            np.save(os.path.join(luts_dir, f'{name}.npy'), arr)


def convert_1x4_lut(luts_dir, model, chunk_size=16384):
    """Convert the 4-channel MSFM (conv_fuse) into a single 4D-LUT."""
    os.makedirs(luts_dir, exist_ok=True)
    device = next(model.parameters()).device

    with torch.no_grad():
        model.eval()
        onebyfourth = _build_4d_grid(q=16, device=device)
        # Stage 2 normalizes MSFM inputs to [-1, 1] before conv_fuse
        inp = (onebyfourth.unsqueeze(-1).unsqueeze(-1).float() / 255.0) * 2.0 - 1.0  # [17^4, 4, 1, 1]

        outputs = _chunked_forward(model, inp, stage='convert_1x4', chunk_size=chunk_size)
        np.save(os.path.join(luts_dir, 'LUT_4d.npy'), outputs[0])


def generate_cond_lut(luts_dir, q=16):
    """Generate the ConditionsLUT mapping 4-bit LSBs to tetrahedral interpolation weights & indices."""
    os.makedirs(luts_dir, exist_ok=True)
    con_lut = np.zeros((q ** 4, 8), dtype=np.int8)

    for fa in range(q):
        for fb in range(q):
            for fc in range(q):
                for fd in range(q):
                    index = fa * q * q * q + fb * q * q + fc * q + fd

                    fab = fa > fb
                    fac = fa > fc
                    fad = fa > fd
                    fbc = fb > fc
                    fbd = fb > fd
                    fcd = fc > fd

                    i1 = all([fab, fbc, fcd])
                    i2 = all([not i1, fab, fbc, fbd])
                    i3 = all([not i1, not i2, fab, fbc, fad])
                    i4 = all([not i1, not i2, not i3, fab, fbc])
                    if i1:
                        con_lut[index] = q - fa, fa - fb, fb - fc, fc - fd, fd, 0b1000, 0b1100, 0b1110
                        continue
                    if i2:
                        con_lut[index] = q - fa, fa - fb, fb - fd, fd - fc, fc, 0b1000, 0b1100, 0b1101
                        continue
                    if i3:
                        con_lut[index] = q - fa, fa - fd, fd - fb, fb - fc, fc, 0b1000, 0b1001, 0b1101
                        continue
                    if i4:
                        con_lut[index] = q - fd, fd - fa, fa - fb, fb - fc, fc, 0b0001, 0b1001, 0b1101
                        continue

                    i5 = all([not fbc, fab, fac, fbd])
                    i6 = all([not fbc, not i5, fab, fac, fcd])
                    i7 = all([not fbc, not i5, not i6, fab, fac, fad])
                    i8 = all([not fbc, not i5, not i6, not i7, fab, fac])
                    if i5:
                        con_lut[index] = q - fa, fa - fc, fc - fb, fb - fd, fd, 0b1000, 0b1010, 0b1110
                        continue
                    if i6:
                        con_lut[index] = q - fa, fa - fc, fc - fd, fd - fb, fb, 0b1000, 0b1010, 0b1011
                        continue
                    if i7:
                        con_lut[index] = q - fa, fa - fd, fd - fc, fc - fb, fb, 0b1000, 0b1001, 0b1011
                        continue
                    if i8:
                        con_lut[index] = q - fd, fd - fa, fa - fc, fc - fb, fb, 0b0001, 0b1001, 0b1011
                        continue

                    i9 = all([not fbc, not fac, fab, fbd])
                    i10 = all([not fbc, not fac, not i9, fab, fad])
                    i11 = all([not fbc, not fac, not i9, not i10, fab, fcd])
                    i12 = all([not fbc, not fac, not i9, not i10, not i11, fab])
                    if i9:
                        con_lut[index] = q - fc, fc - fa, fa - fb, fb - fd, fd, 0b0010, 0b1010, 0b1110
                        continue
                    if i10:
                        con_lut[index] = q - fc, fc - fa, fa - fd, fd - fb, fb, 0b0010, 0b1010, 0b1011
                        continue
                    if i11:
                        con_lut[index] = q - fc, fc - fd, fd - fa, fa - fb, fb, 0b0010, 0b0011, 0b1011
                        continue
                    if i12:
                        con_lut[index] = q - fd, fd - fc, fc - fa, fa - fb, fb, 0b0001, 0b0011, 0b1011
                        continue

                    i13 = all([not fab, fac, fcd])
                    i14 = all([not fab, not i13, fac, fad])
                    i15 = all([not fab, not i13, not i14, fac, fbd])
                    i16 = all([not fab, not i13, not i14, not i15, fac])
                    if i13:
                        con_lut[index] = q - fb, fb - fa, fa - fc, fc - fd, fd, 0b0100, 0b1100, 0b1110
                        continue
                    if i14:
                        con_lut[index] = q - fb, fb - fa, fa - fd, fd - fc, fc, 0b0100, 0b1100, 0b1101
                        continue
                    if i15:
                        con_lut[index] = q - fb, fb - fd, fd - fa, fa - fc, fc, 0b0100, 0b0101, 0b1101
                        continue
                    if i16:
                        con_lut[index] = q - fd, fd - fb, fb - fa, fa - fc, fc, 0b0001, 0b0101, 0b1101
                        continue

                    i17 = all([not fab, not fac, fbc, fad])
                    i18 = all([not fab, not fac, not i17, fbc, fcd])
                    i19 = all([not fab, not fac, not i17, not i18, fbc, fbd])
                    i20 = all([not fab, not fac, not i17, not i18, not i19, fbc])
                    if i17:
                        con_lut[index] = q - fb, fb - fc, fc - fa, fa - fd, fd, 0b0100, 0b0110, 0b1110
                        continue
                    if i18:
                        con_lut[index] = q - fb, fb - fc, fc - fd, fd - fa, fa, 0b0100, 0b0110, 0b0111
                        continue
                    if i19:
                        con_lut[index] = q - fb, fb - fd, fd - fc, fc - fa, fa, 0b0100, 0b0101, 0b0111
                        continue
                    if i20:
                        con_lut[index] = q - fd, fd - fb, fb - fc, fc - fa, fa, 0b0001, 0b0101, 0b0111
                        continue

                    i21 = all([not fab, not fac, not fbc, fad])
                    i22 = all([not fab, not fac, not fbc, not i21, fbd])
                    i23 = all([not fab, not fac, not fbc, not i21, not i22, fcd])
                    i24 = all([not fab, not fac, not fbc, not i21, not i22, not i23])
                    if i21:
                        con_lut[index] = q - fc, fc - fb, fb - fa, fa - fd, fd, 0b0010, 0b0110, 0b1110
                        continue
                    if i22:
                        con_lut[index] = q - fc, fc - fb, fb - fd, fd - fa, fa, 0b0010, 0b0110, 0b0111
                        continue
                    if i23:
                        con_lut[index] = q - fc, fc - fd, fd - fb, fb - fa, fa, 0b0010, 0b0011, 0b0111
                        continue
                    if i24:
                        con_lut[index] = q - fd, fd - fc, fc - fb, fb - fa, fa, 0b0001, 0b0011, 0b0111
                        continue

    np.save(os.path.join(luts_dir, 'LUT_cond.npy'), con_lut)
