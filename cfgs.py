import argparse
import os
import time


def get_args(argv=None):
    parser = argparse.ArgumentParser(description='DeformLUT: Multi-Frame Deformable Look-Up Table for CVQE')

    # Model settings
    parser.add_argument('--model_name', type=str, default='deformlut', help='model name')
    parser.add_argument('--mv_channels', type=int, default=4, help='number of motion vector channels')

    # Data settings
    parser.add_argument('--dataset_dir', type=str, default='./datasets/CVCP', help='training dataset directory')
    parser.add_argument('--hevc_test_dir', type=str, default='./datasets/HEVC_TEST', help='HEVC test dataset directory')
    parser.add_argument('--test_set_name', type=str, default='FourPeople_1280x720_60', help='validation sequence during training')
    parser.add_argument('--QP', type=int, default=37, choices=[22, 27, 32, 37], help='HEVC quantization parameter')
    parser.add_argument('--patch_size', type=int, nargs='+', default=[256, 256], help='training patch size [H, W]')
    parser.add_argument('--frame_num', type=int, default=3, help='number of input consecutive frames')
    parser.add_argument('--rgb_range', type=int, default=1, help='input intensity normalization range')
    parser.add_argument('--num_workers', type=int, default=8, help='dataloader worker count')

    # Training settings
    parser.add_argument('--iters', type=int, default=800000, help='training iterations per stage')
    parser.add_argument('--display_per_iters', type=int, default=1000, help='logging interval')
    parser.add_argument('--eval_per_iters', type=int, default=5000, help='validation interval')
    parser.add_argument('--batch_size', type=int, default=8, help='training batch size')
    parser.add_argument('--lr', type=float, default=1e-4, help='learning rate')
    parser.add_argument('--loss_type', type=str, default='L2', choices=['L2', 'MSE', 'L1', 'SL1'], help='loss function')
    parser.add_argument(
        '--train_stages',
        type=int,
        nargs='+',
        default=[1, 1, 1],
        help='three flags enabling [Stage 1 (CNN), Stage 2 (Sampling), Stage 3 (LUT)]',
    )

    # Resume / pretrained checkpoints
    parser.add_argument('--resume_stage1', type=str, default='', help='optional checkpoint to resume/finetune Stage 1')
    parser.add_argument('--resume_stage2', type=str, default='', help='optional checkpoint to initialize/resume Stage 2')
    parser.add_argument('--resume_stage3', type=str, default='', help='optional Stage 3 checkpoint (with LUTs)')
    parser.add_argument('--luts_dir', type=str, default='', help='optional directory of pre-converted .npy LUTs for Stage 3')
    parser.add_argument(
        '--skip_weight_transfer',
        action='store_true',
        help='skip copying deform_conv weights into de_p/c/n (use when resuming an existing Stage 2 checkpoint)',
    )

    # Workspace & logging
    parser.add_argument('--save_folder', type=str, default='', help='experiment output directory')
    parser.add_argument('--no_log', action='store_true', help='disable saving logs and model structure to disk')
    parser.add_argument('--cuda_id', type=str, default='0', help='CUDA_VISIBLE_DEVICES id')

    args = parser.parse_args(argv)

    if len(args.train_stages) != 3:
        raise ValueError(f"--train_stages must have 3 values, got {args.train_stages}")
    if len(args.patch_size) != 2:
        raise ValueError(f"--patch_size must have 2 values [H, W], got {args.patch_size}")

    if not args.save_folder:
        args.save_folder = os.path.join('experiment', time.strftime('Run_at_%Y-%m-%d_%H_%M_%S', time.localtime()))

    args.checkpoints_folder = os.path.join(args.save_folder, 'checkpoints')
    args.best_checkpoints_folder = os.path.join(args.save_folder, 'best_checkpoints')
    args.converted_luts_folder = os.path.join(args.save_folder, 'converted_luts')
    args.results_folder = os.path.join(args.save_folder, 'results')

    return args


def prepare_folders(args):
    """Create experiment output directories when logging/training starts."""
    if not args.no_log:
        os.makedirs(args.checkpoints_folder, exist_ok=True)
        os.makedirs(args.best_checkpoints_folder, exist_ok=True)
        os.makedirs(args.converted_luts_folder, exist_ok=True)
        os.makedirs(args.results_folder, exist_ok=True)
