import argparse
import csv
import os
import re

import numpy as np


def _infer_resolution(csv_path, width=None, height=None):
    """Infer `(width, height)` from a `<W>x<H>` token in the filename if not provided."""
    if width is not None and height is not None:
        return width, height
    match = re.search(r'(\d+)x(\d+)', os.path.basename(csv_path))
    if match:
        inferred_w, inferred_h = int(match.group(1)), int(match.group(2))
        return width or inferred_w, height or inferred_h
    raise ValueError(
        f"Could not infer resolution from '{csv_path}'. Please pass --width and --height explicitly."
    )


def convert_csv_to_mv(csv_path, output_dir, width=None, height=None, num_frames=None):
    """Convert an HM 16.20 per-PU MV CSV dump into 1/4-resolution `.npy` files.

    Each output file `{frame_idx:05d}.npy` has shape `(H // 4, W // 4, 2)` and dtype `int16`.
    """
    w, h = _infer_resolution(csv_path, width, height)
    os.makedirs(output_dir, exist_ok=True)

    mv_h, mv_w = h // 4, w // 4
    mv_q = np.zeros((mv_h, mv_w, 2), dtype=np.int16)
    current_frame = 0
    saved_count = 0

    def save_frame(fidx, arr):
        nonlocal saved_count
        if num_frames is not None and fidx >= num_frames:
            raise RuntimeError(f"CSV frame {fidx} exceeds --num_frames={num_frames} in '{csv_path}'.")
        np.save(os.path.join(output_dir, f'{fidx:05d}.npy'), arr)
        saved_count += 1

    with open(csv_path, 'r', newline='') as f:
        reader = csv.reader(f)
        header = next(reader, None)
        if header is None:
            raise RuntimeError(f"Empty CSV file: '{csv_path}'")

        for row in reader:
            if not row:
                continue
            frame_num = int(row[0])
            puidx = int(row[1])
            cu_x = int(row[2])
            cu_y = int(row[3])
            cu_h = int(row[4])
            cu_w = int(row[5])
            mv_x = int(row[6])
            mv_y = int(row[7])

            while frame_num > current_frame:
                save_frame(current_frame, mv_q)
                mv_q.fill(0)
                current_frame += 1

            if frame_num < current_frame:
                raise RuntimeError(
                    f"Non-monotonic frame index {frame_num} < {current_frame} in '{csv_path}'."
                )

            pu_start_x = cu_x + (puidx % 16) * 4
            pu_start_y = cu_y + (puidx // 16) * 4

            y0 = pu_start_y // 4
            y1 = (pu_start_y + cu_h + 3) // 4
            x0 = pu_start_x // 4
            x1 = (pu_start_x + cu_w + 3) // 4

            mv_q[y0:y1, x0:x1, 0] = mv_x
            mv_q[y0:y1, x0:x1, 1] = mv_y

    target_frames = num_frames if num_frames is not None else (current_frame + 1)
    while current_frame < target_frames:
        save_frame(current_frame, mv_q)
        mv_q.fill(0)
        current_frame += 1

    return saved_count, (mv_h, mv_w, 2)


def parse_args():
    parser = argparse.ArgumentParser(
        description='Convert HM 16.20 decoded MV CSV dumps into 1/4-resolution per-frame .npy arrays'
    )
    parser.add_argument('--csv', type=str, required=True, help='path to a .csv file or directory of .csv files')
    parser.add_argument('--output_dir', type=str, required=True, help='output directory for MV .npy files')
    parser.add_argument('--width', type=int, default=None, help='video width (inferred from <W>x<H> if omitted)')
    parser.add_argument('--height', type=int, default=None, help='video height (inferred from <W>x<H> if omitted)')
    parser.add_argument('--num_frames', type=int, default=None, help='expected total frame count (single-CSV mode)')
    return parser.parse_args()


def main():
    args = parse_args()
    if os.path.isdir(args.csv):
        csv_files = sorted(f for f in os.listdir(args.csv) if f.endswith('.csv'))
        if not csv_files:
            raise RuntimeError(f"No .csv files found in '{args.csv}'.")
        for fname in csv_files:
            seq_name = os.path.splitext(fname)[0]
            out_dir = os.path.join(args.output_dir, seq_name)
            count, shape = convert_csv_to_mv(
                os.path.join(args.csv, fname), out_dir, width=args.width, height=args.height
            )
            print(f'{seq_name}: saved {count} frames of shape {shape} -> {out_dir}')
    else:
        count, shape = convert_csv_to_mv(
            args.csv, args.output_dir, width=args.width, height=args.height, num_frames=args.num_frames
        )
        print(f'{os.path.basename(args.csv)}: saved {count} frames of shape {shape} -> {args.output_dir}')


if __name__ == '__main__':
    main()
