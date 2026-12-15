import argparse
import os
import time


HEVC_TEST_SEQUENCES = [
    # Class A (2560x1600)
    'PeopleOnStreet_2560x1600_150',
    'Traffic_2560x1600_150',
    # Class B (1920x1080)
    'BQTerrace_1920x1080_600',
    'BasketballDrive_1920x1080_500',
    'Cactus_1920x1080_500',
    'Kimono1_1920x1080_240',
    'ParkScene_1920x1080_240',
    # Class C (832x480)
    'RaceHorses_832x480_300',
    'BQMall_832x480_600',
    'PartyScene_832x480_500',
    'BasketballDrill_832x480_500',
    # Class D (416x240)
    'RaceHorses_416x240_300',
    'BQSquare_416x240_600',
    'BlowingBubbles_416x240_500',
    'BasketballPass_416x240_500',
    # Class E (1280x720)
    'FourPeople_1280x720_600',
    'Johnny_1280x720_600',
    'KristenAndSara_1280x720_600',
]

BENCHMARK_RESOLUTIONS = [
    ('Class A', 1600, 2560),
    ('Class B', 1080, 1920),
    ('Class E', 720, 1280),
    ('Class C', 480, 832),
    ('Class D', 240, 416),
]


def parse_args():
    parser = argparse.ArgumentParser(description='Evaluate or benchmark DeformLUT on HEVC test sequences')
    parser.add_argument('--stage', type=str, default='3', choices=['1', '2', '3'], help='inference stage')
    parser.add_argument('--checkpoint', type=str, default='', help='path to model .pt checkpoint')
    parser.add_argument('--luts_dir', type=str, default='', help='directory containing Stage 3 .npy LUTs (optional if in .pt)')
    parser.add_argument('--hevc_test_dir', type=str, default='./datasets/HEVC_TEST', help='HEVC test dataset root')
    parser.add_argument('--QP', type=int, default=37, choices=[22, 27, 32, 37], help='HEVC quantization parameter')
    parser.add_argument('--sequences', type=str, nargs='+', default=None, help='subset of HEVC sequences to evaluate')
    parser.add_argument('--mv_channels', type=int, default=4, help='number of motion vector channels')
    parser.add_argument('--frame_num', type=int, default=3, help='number of input frames')
    parser.add_argument('--num_workers', type=int, default=4, help='dataloader workers')
    parser.add_argument('--save_results', action='store_true', help='save enhanced PNG frames')
    parser.add_argument('--output_dir', type=str, default='results', help='directory to save enhanced frames')
    parser.add_argument('--benchmark', action='store_true', help='run synthetic FPS and FLOPs benchmark across Class A-E')
    parser.add_argument('--warmup', type=int, default=50, help='warmup iterations for --benchmark')
    parser.add_argument('--repeats', type=int, default=200, help='timed iterations for --benchmark')
    parser.add_argument('--cuda_id', type=str, default='0', help='CUDA_VISIBLE_DEVICES id')
    return parser.parse_args()


def load_model_for_eval(args, device):
    import torch
    from model.deformlut import DeformLUT_Network

    net = DeformLUT_Network(args=None, mv_nc=args.mv_channels).to(device)

    if args.checkpoint:
        ckpt = torch.load(args.checkpoint, map_location=device)
        if isinstance(ckpt, dict) and 'state_dict' in ckpt:
            ckpt = ckpt['state_dict']
        if 'LUT_4d' in ckpt:
            net.init_lut_params(device=device)
        net.load_state_dict(ckpt, strict=(args.stage != '1'))

    if args.stage == '3':
        if args.luts_dir:
            net.load_luts_from_npy(args.luts_dir, device=device)
        elif net.LUT_4d is None:
            if args.benchmark:
                net.init_lut_params(device=device)
            else:
                raise ValueError(
                    "Stage 3 evaluation requires either a Stage 3 checkpoint (with LUT_* parameters) "
                    "or --luts_dir pointing to the converted .npy LUT directory."
                )

    net.eval()
    return net


def run_benchmark(net, args, device):
    import numpy as np
    import torch

    try:
        from thop import profile
    except ImportError:
        profile = None

    print(f'\nRunning synthetic speed/FLOPs benchmark (stage={args.stage}, device={device}) ...')
    for cls_name, H, W in BENCHMARK_RESOLUTIONS:
        lq = torch.rand(1, args.frame_num, 1, H, W, device=device)
        mv = torch.rand(1, args.mv_channels, H // 4, W // 4, device=device)

        flops_str = 'N/A'
        if profile is not None and args.stage in ('1', '2'):
            with torch.no_grad():
                flops, params = profile(net, inputs=(lq, mv, args.stage, False), verbose=False)
            flops_str = f'{flops / 1e9:.2f} GFLOPs (MFMN+Conv params: {params / 1e6:.3f} M)'

        with torch.no_grad():
            for _ in range(args.warmup):
                _ = net(lq, mv, args.stage, False)
        if device.type == 'cuda':
            torch.cuda.synchronize()

        timings = np.zeros(args.repeats, dtype=np.float64)
        with torch.no_grad():
            for rep in range(args.repeats):
                if device.type == 'cuda':
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
                _ = net(lq, mv, args.stage, False)
                if device.type == 'cuda':
                    torch.cuda.synchronize()
                timings[rep] = time.perf_counter() - t0

        avg_ms = 1000.0 * timings.mean()
        fps = 1000.0 / avg_ms if avg_ms > 0 else 0.0
        print(f'{cls_name} ({W}x{H}): {avg_ms:.2f} ms/frame | {fps:.2f} fps | {flops_str}')


def run_hevc_eval(net, args, device):
    import cv2
    import torch
    from torch.utils.data import DataLoader
    from data.dataloader import HEVC_TEST_Dataloader
    from utils import calc_ssim, calculate_psnr, tensor_to_numpy

    seqs = args.sequences if args.sequences else HEVC_TEST_SEQUENCES
    all_psnr = []
    all_ssim = []

    print(f'\nEvaluating DeformLUT (stage={args.stage}, QP={args.QP}) on {len(seqs)} sequences ...')
    for vidname in seqs:
        dataset = HEVC_TEST_Dataloader(
            datadir=args.hevc_test_dir,
            QP=args.QP,
            rgb_range=1,
            frame_num=args.frame_num,
            gt_set_name=vidname,
        )
        loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=args.num_workers)

        seq_psnr = []
        seq_ssim = []
        if args.save_results:
            seq_out_dir = os.path.join(args.output_dir, f'QP{args.QP}', vidname)
            os.makedirs(seq_out_dir, exist_ok=True)

        with torch.no_grad():
            for frame_idx, (lq, gt, mv, _) in enumerate(loader):
                lq = lq.to(device)
                gt = gt[:, 0, :, :, :].to(device)
                mv = mv[:, 0, :, :, :].to(device)

                pred = net(lq, mv, args.stage, False)

                ssim_enh = calc_ssim(gt, pred)
                ssim_ori = calc_ssim(gt, lq[:, 1, :, :, :])
                seq_ssim.append(ssim_enh - ssim_ori)

                pred_np = tensor_to_numpy(pred[0], is_in_gpu=(device.type == 'cuda'))
                lq_np = tensor_to_numpy(lq[0, 1, :, :, :], is_in_gpu=(device.type == 'cuda'))
                gt_np = tensor_to_numpy(gt[0], is_in_gpu=(device.type == 'cuda'))

                psnr_enh = calculate_psnr(gt_np, pred_np, crop_border=0, input_order='HWC')
                psnr_ori = calculate_psnr(gt_np, lq_np, crop_border=0, input_order='HWC')
                if psnr_enh != float('inf') and psnr_ori != float('inf'):
                    seq_psnr.append(psnr_enh - psnr_ori)

                if args.save_results:
                    cv2.imwrite(os.path.join(seq_out_dir, f'{frame_idx:05d}.png'), pred_np[:, :, 0])

        avg_d_psnr = sum(seq_psnr) / len(seq_psnr) if seq_psnr else 0.0
        avg_d_ssim = 100.0 * (sum(seq_ssim) / len(seq_ssim)) if seq_ssim else 0.0
        all_psnr.append(avg_d_psnr)
        all_ssim.append(avg_d_ssim)
        print(f'  {vidname:<32s} | delta-PSNR: {avg_d_psnr:+.4f} dB | delta-SSIM: {avg_d_ssim:+.4f} (x1e-2)')

    if all_psnr:
        mean_psnr = sum(all_psnr) / len(all_psnr)
        mean_ssim = sum(all_ssim) / len(all_ssim)
        print('-' * 76)
        print(f'  {"Average":<32s} | delta-PSNR: {mean_psnr:+.4f} dB | delta-SSIM: {mean_ssim:+.4f} (x1e-2)')


def main():
    args = parse_args()
    os.environ['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'
    os.environ['CUDA_VISIBLE_DEVICES'] = args.cuda_id

    import torch
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    net = load_model_for_eval(args, device)

    if args.benchmark:
        run_benchmark(net, args, device)
    else:
        if not args.checkpoint:
            raise ValueError('--checkpoint is required for HEVC dataset evaluation.')
        run_hevc_eval(net, args, device)


if __name__ == '__main__':
    main()
