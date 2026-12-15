# DeformLUT (AAAI 2025)

Official PyTorch implementation of **"Multi-Frame Deformable Look-Up Table for Compressed Video Quality Enhancement"** (*AAAI 2025*).

![Overview of DeformLUT](assets/framework.png)

---

## Environment Setup

1. **Create environment & install dependencies** (PyTorch $\ge$ 2.1 with CUDA + `torchvision` $\ge$ 0.16):
   ```bash
   conda create -n deformlut python=3.10 -y
   conda activate deformlut
   pip install -r requirements.txt
   ```
   *(Deformable convolution in Stage 1 uses `torchvision.ops.deform_conv2d`, so no separate DCNv2 CUDA compilation is needed.)*

2. **Compile the 4D-LUT CUDA interpolation extension** (required for Stage 3 evaluation & fast inference):
   ```bash
   cd model/Interp4Luts
   bash setup.sh
   cd ../..
   ```

---

## Dataset Preparation

All videos are compressed in **Low Delay P (LDP)** mode using **HM 16.20** at $\text{QP} \in \{22, 27, 32, 37\}$. Only the 8-bit luminance (**Y**) channel is saved as PNG frames, and block-level motion vectors ($4\times 4$ blocks, i.e., $1/4$ spatial resolution) are saved as `.npy` arrays. Both per-frame 2-channel `(H/4, W/4, 2)` MVs (automatically paired as `[mv_t, mv_{t+1}]`) and pre-stacked 4-channel `(H/4, W/4, 4)` MVs are supported.

### 1. Training Dataset ([CVCP](https://ieeexplore.ieee.org/document/9410461))
Organize under `./datasets/CVCP` (or pass `--dataset_dir`):
```text
datasets/CVCP/
├── Uncompressed_IMG/
│   └── <clip_name>/
│       ├── 00000.png
│       └── ... (00031.png)
├── Compressed_IMG/
│   └── QP37/
│       └── <clip_name>/
│           ├── 00000.png
│           └── ...
└── Compressed_MV/
    └── QP37/
        └── <clip_name>/
            ├── 00000.npy   # shape: (H/4, W/4, 2) or (H/4, W/4, 4), int16
            └── ...
```

### 2. Test Dataset (18 JCT-VC HEVC Sequences)
Organize under `./datasets/HEVC_TEST` (or pass `--hevc_test_dir`). Both flat (`Raw_img/<seq>`, `Compressed_img/QP<qp>/<seq>`, `MV/QP<qp>/<seq>`) and class-grouped (`Uncompressed_IMG/<Class>/<seq>`, `Compressed_IMG/<Class>/QP<qp>/<seq>`, `Compressed_MV/<Class>/QP<qp>/<seq>`) layouts are supported:
```text
datasets/HEVC_TEST/
├── Raw_img/
│   └── FourPeople_1280x720_600/
│       ├── 00000.png
│       └── ...
├── Compressed_img/
│   └── QP37/
│       └── FourPeople_1280x720_600/
│           └── ...
└── MV/
    └── QP37/
        └── FourPeople_1280x720_600/
            ├── 00000.npy   # shape: (H/4, W/4, 2) or (H/4, W/4, 4), int16
            └── ...
```
*(If your sequence folders use FPS suffixes such as `FourPeople_1280x720_60`, pass `--sequences` to `test.py`.)*

### 3. Extracting Motion Vectors from HM 16.20 CSV Dumps
If you dump per-PU motion vectors from HM 16.20 into `.csv` (`Frame,rasterPuIdx,CU_X,CU_Y,CU_Height,CU_Width,MV_X,MV_Y`), convert them to 1/4-resolution `.npy` arrays using `tools/csv2mv.py`:
```bash
python tools/csv2mv.py \
    --csv path/to/FourPeople_1280x720_600.csv \
    --output_dir datasets/HEVC_TEST/MV/QP37/FourPeople_1280x720_600
```

---

## Pretrained Checkpoints

The `checkpoints/` directory provides the pretrained Stage 1 CNN checkpoints across four QPs:

| File | QP | Stage | Description |
| :--- | :---: | :---: | :--- |
| `checkpoints/deformlut_qp37_stage1.pt` | 37 | Stage 1 | Full CNN model |
| `checkpoints/deformlut_qp32_stage1.pt` | 32 | Stage 1 | Finetuned from QP 37 |
| `checkpoints/deformlut_qp27_stage1.pt` | 27 | Stage 1 | Finetuned from QP 37 |
| `checkpoints/deformlut_qp22_stage1.pt` | 22 | Stage 1 | Finetuned from QP 37 |

> **Note:** Stage 2 (sampling reconstruction finetuning) and Stage 3 (4D-LUT conversion & LUT-aware finetuning) models can be trained starting from any of the Stage 1 checkpoints above using `train.py` (see commands below).

---

## Usage

### 1. Training (3-Stage Pipeline)
DeformLUT is trained in three stages:
- **Stage 1 (`1 0 0`)**: Full CNN training with deformable convolutions (`MFMN` + `DCN` + `TFEM` + `MSFM`).
- **Stage 2 (`0 1 0`)**: Sampling reconstruction finetuning, replacing `2x2` deformable convolutions with explicit offset-guided grid sampling and integer quantization in preparation for LUT conversion.
- **Stage 3 (`0 0 1`)**: Convert the Stage 2 `TFEM` and `MSFM` convolutions into 13 4D-LUTs and perform LUT-aware finetuning.

Run all three stages end-to-end (for example, at QP 37):
```bash
python train.py --QP 37 --dataset_dir ./datasets/CVCP --hevc_test_dir ./datasets/HEVC_TEST \
    --batch_size 8 --patch_size 256 256 --iters 800000 --train_stages 1 1 1
```

Or run individual stages starting from a pretrained checkpoint:
```bash
# Finetune Stage 1 for QP 32 from the QP 37 Stage 1 checkpoint
python train.py --QP 32 --dataset_dir ./datasets/CVCP --hevc_test_dir ./datasets/HEVC_TEST \
    --train_stages 1 0 0 --resume_stage1 checkpoints/deformlut_qp37_stage1.pt

# Run Stage 2 sampling finetuning starting from a Stage 1 checkpoint (transfers 2x2 weights automatically)
python train.py --QP 37 --dataset_dir ./datasets/CVCP --hevc_test_dir ./datasets/HEVC_TEST \
    --train_stages 0 1 0 --resume_stage2 checkpoints/deformlut_qp37_stage1.pt

# Convert Stage 2 checkpoint into 4D-LUTs & run Stage 3 LUT-aware finetuning
python train.py --QP 37 --dataset_dir ./datasets/CVCP --hevc_test_dir ./datasets/HEVC_TEST \
    --train_stages 0 0 1 --resume_stage2 experiment/<run_dir>/best_checkpoints/model_best_stage2.pt
```
During Stage 3 training, both `model_best_stage3.pt` and the best finetuned `.npy` LUT tables (`converted_luts/best/`) are saved automatically under `experiment/<run_dir>/`.

### 2. Convert Stage 2 Checkpoint to 4D-LUTs
To export the 13 4D-LUT `.npy` files and `LUT_cond.npy` standalone from a trained Stage 2 checkpoint:
```bash
python convert_lut.py \
    --checkpoint experiment/<run_dir>/best_checkpoints/model_best_stage2.pt \
    --output_dir converted_luts/qp37 \
    --save_stage3_ckpt converted_luts/deformlut_qp37_stage3_init.pt
```

### 3. Evaluation on HEVC Test Sequences
Evaluate Stage 1 (using the provided checkpoints), Stage 2, or Stage 3 (CUDA 4D-LUT inference):
```bash
# Evaluate a provided Stage 1 checkpoint (e.g., QP 37)
python test.py --stage 1 --QP 37 \
    --checkpoint checkpoints/deformlut_qp37_stage1.pt \
    --hevc_test_dir ./datasets/HEVC_TEST

# Evaluate a trained Stage 2 checkpoint
python test.py --stage 2 --QP 37 \
    --checkpoint experiment/<run_dir>/best_checkpoints/model_best_stage2.pt \
    --hevc_test_dir ./datasets/HEVC_TEST

# Evaluate Stage 3 (CUDA 4D-LUT inference)
python test.py --stage 3 --QP 37 \
    --checkpoint experiment/<run_dir>/best_checkpoints/model_best_stage2.pt \
    --luts_dir converted_luts/qp37 \
    --hevc_test_dir ./datasets/HEVC_TEST
```
Add `--save_results --output_dir results` to save enhanced PNG frames, or `--sequences <seq1> <seq2>` to evaluate a subset of sequences.

### 4. Speed & FLOPs Benchmark (No Dataset Required)
Measure runtime (`ms/frame` and `fps`) across Class A–E resolutions (`2560x1600`, `1920x1080`, `1280x720`, `832x480`, `416x240`):
```bash
# Benchmark Stage 3 (requires compiled Interp4Luts CUDA extension)
python test.py --stage 3 --benchmark

# Benchmark Stage 1 / Stage 2 (includes GFLOPs)
python test.py --stage 1 --benchmark
```

---

## Repository Structure

```text
DeformLUT/
├── assets/
│   └── framework.png            # Overview diagram of DeformLUT
├── cfgs.py                      # CLI configuration for 3-stage training
├── train.py                     # 3-stage training (CNN -> Sampling -> LUT)
├── convert_lut.py               # Convert Stage 2 checkpoint into 4D-LUTs
├── lut_convert_fun.py           # 2x2 / 1x4 LUT sampling and ConditionsLUT generator
├── test.py                      # HEVC evaluation and synthetic FPS/FLOPs benchmark
├── utils.py                     # PSNR/SSIM metrics and logging helpers
├── checkpoints/                 # Pretrained Stage 1 checkpoints (QP 22/27/32/37)
├── data/
│   ├── __init__.py
│   └── dataloader.py            # CVCP training & HEVC test dataloaders
├── model/
│   ├── __init__.py
│   ├── deformlut.py             # DeformLUT_Network (Stage 1 / 2 / 3)
│   ├── deformlut_utils.py       # MuLUT residual convolutions, ConditionsLUT, DCN wrapper
│   └── Interp4Luts/             # CUDA 4D simplex LUT interpolation extension
├── loss/                        # L1 / L2 / Smooth-L1 losses
├── log/                         # Experiment logger
├── tools/
│   └── csv2mv.py                # HM 16.20 MV CSV -> .npy extraction script
├── requirements.txt
├── LICENSE
└── .gitignore
```

---

## Citation

If you find this work useful in your research, please cite our AAAI 2025 paper:

```bibtex
@inproceedings{he2025deformlut,
  title     = {Multi-Frame Deformable Look-Up Table for Compressed Video Quality Enhancement},
  author    = {He, Gang and Quan, Guancheng and Wu, Chang and Wang, Shihao and Zhou, Dajiang and Li, Yunsong},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence (AAAI)},
  volume    = {39},
  number    = {4},
  pages     = {3392--3400},
  year      = {2025}
}
```

## Acknowledgements

This codebase builds upon ideas and components from [MuLUT](https://github.com/ddlee-cn/MuLUT), [ConvLUT](https://github.com/yinbow/ConvLUT), and [DCNv2](https://github.com/chengdazhi/Deformable-Convolution-V2-PyTorch). We thank the authors for their open-source contributions.
