import argparse
import os


def parse_args():
    parser = argparse.ArgumentParser(description='Convert a Stage 2 DeformLUT checkpoint into 13 4D-LUTs + ConditionsLUT')
    parser.add_argument('--checkpoint', type=str, required=True, help='path to Stage 2 .pt checkpoint')
    parser.add_argument('--output_dir', type=str, default='converted_luts', help='output directory for .npy LUT files')
    parser.add_argument('--mv_channels', type=int, default=4, help='number of motion vector channels')
    parser.add_argument('--chunk_size', type=int, default=16384, help='batch chunk size during LUT sampling')
    parser.add_argument(
        '--save_stage3_ckpt',
        type=str,
        default='',
        help='optional path to also save a combined Stage 3 .pt checkpoint containing the converted LUTs',
    )
    parser.add_argument('--cuda_id', type=str, default='0', help='CUDA_VISIBLE_DEVICES id')
    return parser.parse_args()


def main():
    args = parse_args()
    os.environ['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'
    os.environ['CUDA_VISIBLE_DEVICES'] = args.cuda_id

    import torch
    from lut_convert_fun import convert_1x4_lut, convert_2x2_lut, generate_cond_lut
    from model.deformlut import DeformLUT_Network

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    net = DeformLUT_Network(args=None, mv_nc=args.mv_channels).to(device)

    ckpt = torch.load(args.checkpoint, map_location=device)
    if isinstance(ckpt, dict) and 'state_dict' in ckpt:
        ckpt = ckpt['state_dict']
    net.load_state_dict(ckpt, strict=False)
    net.eval()

    print(f'Converting Stage 2 checkpoint "{args.checkpoint}" -> "{args.output_dir}" ...')
    convert_2x2_lut(args.output_dir, net, chunk_size=args.chunk_size)
    convert_1x4_lut(args.output_dir, net, chunk_size=args.chunk_size)
    generate_cond_lut(args.output_dir, q=16)
    print('Successfully generated 13 4D-LUTs and LUT_cond.npy.')

    if args.save_stage3_ckpt:
        net.load_luts_from_npy(args.output_dir, device=device)
        out_dir = os.path.dirname(args.save_stage3_ckpt)
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        torch.save(net.state_dict(), args.save_stage3_ckpt)
        print(f'Saved combined Stage 3 checkpoint to "{args.save_stage3_ckpt}".')


if __name__ == '__main__':
    main()
