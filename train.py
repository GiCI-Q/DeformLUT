import os
import time

from cfgs import get_args, prepare_folders

args = get_args()
os.environ['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'
os.environ['CUDA_VISIBLE_DEVICES'] = args.cuda_id
prepare_folders(args)

import torch
import torch.optim as optim
from tqdm import tqdm

import data
import log
import loss as loss_module
import model
from lut_convert_fun import convert_1x4_lut, convert_2x2_lut, generate_cond_lut
from utils import calculate_psnr, tensor_to_numpy


def evaluate_hevc(net, loader, stage_str):
    """Evaluate average delta-PSNR (dB) on the validation HEVC sequence."""
    net.eval()
    eval_psnr = []
    with torch.no_grad():
        for _lq, _gt, _mv, _ in loader:
            _lq = _lq.cuda()
            _gt = _gt[:, 0, :, :, :]
            _mv = _mv[:, 0, :, :, :].cuda()
            _pred = net(_lq, _mv, stage_str, False)

            _lq_center = tensor_to_numpy(_lq[0, 1, :, :, :])
            _pred_np = tensor_to_numpy(_pred[0])
            _gt_np = tensor_to_numpy(_gt[0], is_in_gpu=False)

            psnr_enh = calculate_psnr(_gt_np, _pred_np, crop_border=0, input_order='HWC')
            psnr_ori = calculate_psnr(_gt_np, _lq_center, crop_border=0, input_order='HWC')
            if psnr_enh != float('inf') and psnr_ori != float('inf'):
                eval_psnr.append(psnr_enh - psnr_ori)

    if not eval_psnr:
        return 0.0
    return float(f'{sum(eval_psnr) / len(eval_psnr):.5f}')


def train_stage(stage_num, net, criterion, optimizer, loader, logger, args):
    stage_str = str(stage_num)
    logger.write('Train_info', '---------------------------------------------------------------')
    logger.write('Train_info', f'                        Begin Stage {stage_num}')
    logger.write('Train_info', '---------------------------------------------------------------')

    best_psnr = -float('inf')
    loss_show = 0.0
    data_time = 0.0
    model_time = 0.0
    dt_start = time.time()

    for i, (lq, gt, mv, _) in enumerate(tqdm(loader.loader_cvcp_train, ncols=100)):
        lq = lq.cuda()
        gt = gt[:, 0, :, :, :].cuda()
        mv = mv[:, 0, :, :, :].cuda()

        net.train()
        data_time += time.time() - dt_start
        mt_start = time.time()

        optimizer.zero_grad()
        pred = net(lq, mv, stage_str, True)
        loss_val = criterion(pred, gt)
        loss_val.backward()
        optimizer.step()

        loss_show += loss_val.item()
        model_time += time.time() - mt_start

        if (i + 1) % args.display_per_iters == 0:
            eta_hours = (args.iters - i) / args.display_per_iters * (model_time + data_time) / 3600.0
            content = (
                f"\n[{time.strftime('%Y-%m-%d_%H:%M:%S', time.localtime())}] | "
                f"Model:{args.model_name} | Stage:{stage_num} Iter:{i + 1:6d}  "
                f"loss:{loss_show / args.display_per_iters:.2e}  "
                f"model_time:{model_time:.4f}s/{args.display_per_iters}iters  "
                f"data_time:{data_time:.4f}s/{args.display_per_iters}iters  "
                f"ETA:{eta_hours:.2f}h"
            )
            logger.write('Train_info', content)
            model_time = 0.0
            data_time = 0.0
            loss_show = 0.0

        if (i + 1) % args.eval_per_iters == 0:
            eval_psnr_result = evaluate_hevc(net, loader.loader_hevc_test, stage_str)
            if eval_psnr_result > best_psnr:
                best_psnr = eval_psnr_result
                net.save(iters=i, stage=stage_num, is_best=True, best_psnr=best_psnr, current_psnr=eval_psnr_result)
                if stage_num == 3:
                    net.model.export_luts_to_npy(os.path.join(args.converted_luts_folder, 'best'))
            net.save(iters=i, stage=stage_num, is_best=False, best_psnr=best_psnr, current_psnr=eval_psnr_result)
            logger.write('Train_info', f'Current/Best Eval AVG delta-PSNR: {eval_psnr_result}/{best_psnr}')

        dt_start = time.time()


def main():
    logger = log.Logger(args)
    logger.write('Train_info', f"GPU selection: {os.environ['CUDA_VISIBLE_DEVICES']}")
    logger.write('Train_info', f'Initializing model: {args.model_name}')

    criterion = loss_module.Loss(args)
    net = model.Model(args)
    loader = data.Data(args)
    logger.write('Train_info', 'Initialization complete.')

    # ------------------------------------------------------------------
    # Stage 1: Full CNN Training
    # ------------------------------------------------------------------
    if args.train_stages[0]:
        if args.resume_stage1:
            logger.write('Train_info', f'Loading Stage 1 checkpoint: {args.resume_stage1}')
            net.load_ckp(args.resume_stage1, strict=False)
        opt_stage1 = optim.Adam(filter(lambda p: p.requires_grad, net.model.parameters()), lr=args.lr)
        train_stage(1, net, criterion, opt_stage1, loader, logger, args)

    # ------------------------------------------------------------------
    # Stage 2: Sampling Reconstruction Finetuning
    # ------------------------------------------------------------------
    if args.train_stages[1]:
        stage2_ckpt = args.resume_stage2 or os.path.join(args.best_checkpoints_folder, 'model_best_stage1.pt')
        logger.write('Train_info', f'Loading checkpoint for Stage 2: {stage2_ckpt}')
        net.load_ckp(stage2_ckpt, strict=False)
        if not args.skip_weight_transfer:
            net.model.transfer_stage1_to_stage2_weights()
            logger.write('Train_info', 'Transferred Stage 1 deformable conv weights to Stage 2 1x1 conv layers.')

        opt_stage2 = optim.Adam(filter(lambda p: p.requires_grad, net.model.parameters()), lr=args.lr)
        train_stage(2, net, criterion, opt_stage2, loader, logger, args)

    # ------------------------------------------------------------------
    # Stage 3: LUT-Convert Finetuning
    # ------------------------------------------------------------------
    if args.train_stages[2]:
        if args.resume_stage3:
            logger.write('Train_info', f'Loading Stage 3 checkpoint: {args.resume_stage3}')
            net.load_ckp(args.resume_stage3, strict=False)
            if args.luts_dir:
                net.model.load_luts_from_npy(args.luts_dir, device=net.device)
        else:
            stage3_src_ckpt = args.resume_stage2 or os.path.join(args.best_checkpoints_folder, 'model_best_stage2.pt')
            logger.write('Train_info', f'Loading Stage 2 checkpoint for LUT conversion: {stage3_src_ckpt}')
            net.load_ckp(stage3_src_ckpt, strict=False)

            luts_dir = args.luts_dir or args.converted_luts_folder
            required_lut_files = [
                'LUT_p0.npy', 'LUT_p1.npy', 'LUT_p2.npy', 'LUT_p3.npy',
                'LUT_c0.npy', 'LUT_c1.npy', 'LUT_c2.npy', 'LUT_c3.npy',
                'LUT_n0.npy', 'LUT_n1.npy', 'LUT_n2.npy', 'LUT_n3.npy',
                'LUT_4d.npy', 'LUT_cond.npy',
            ]
            has_existing_luts = all(os.path.exists(os.path.join(luts_dir, f)) for f in required_lut_files)

            if has_existing_luts and args.luts_dir:
                logger.write('Train_info', f'Using pre-converted LUTs from: {luts_dir}')
            else:
                logger.write('Train_info', f'Converting Stage 2 modules into 13 4D-LUTs under: {luts_dir}')
                convert_2x2_lut(luts_dir, net.model)
                convert_1x4_lut(luts_dir, net.model)
                generate_cond_lut(luts_dir, q=16)

            net.model.load_luts_from_npy(luts_dir, device=net.device)

        # Build optimizer AFTER loading LUT parameters so all 13 LUTs are optimized
        opt_stage3 = optim.Adam(filter(lambda p: p.requires_grad, net.model.parameters()), lr=args.lr)
        train_stage(3, net, criterion, opt_stage3, loader, logger, args)


if __name__ == '__main__':
    main()
