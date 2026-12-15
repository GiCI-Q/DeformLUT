import os
from importlib import import_module
import torch
import torch.nn as nn


class Model(nn.Module):
    def __init__(self, args):
        super(Model, self).__init__()
        self.args = args
        self.save_folder = getattr(args, 'save_folder', '')
        self.checkpoints_folder = getattr(args, 'checkpoints_folder', '')
        self.best_checkpoints_folder = getattr(args, 'best_checkpoints_folder', '')

        if torch.cuda.is_available():
            self.device = torch.device('cuda')
        else:
            self.device = torch.device('cpu')

        module = import_module('model.deformlut')
        self.model = module.make_model(args).to(self.device)

        if not getattr(args, 'no_log', True) and self.save_folder:
            os.makedirs(self.save_folder, exist_ok=True)
            path = os.path.join(self.save_folder, 'Model_structure.txt')
            with open(path, 'a') as file:
                print(self.model, file=file)

    def forward(self, *inps, **kwargs):
        return self.model(*inps, **kwargs)

    def save(self, iters, stage, is_best, best_psnr, current_psnr):
        if is_best:
            os.makedirs(self.best_checkpoints_folder, exist_ok=True)
            save_path = os.path.join(self.best_checkpoints_folder, f'model_best_stage{stage}.pt')
            torch.save(self.model.state_dict(), save_path)

            psnr_path = os.path.join(self.best_checkpoints_folder, f'stage{stage}_psnr={best_psnr}.pt')
            torch.save(self.model.state_dict(), psnr_path)
        else:
            os.makedirs(self.checkpoints_folder, exist_ok=True)
            save_path = os.path.join(
                self.checkpoints_folder, f'model_iter{iters}_stage{stage}_psnr={current_psnr}.pt'
            )
            torch.save(self.model.state_dict(), save_path)

    def load_ckp(self, ckp_dir, cpu=False, strict=True):
        if cpu or not torch.cuda.is_available():
            kwargs = {'map_location': 'cpu'}
        else:
            kwargs = {'map_location': self.device}

        load_from = torch.load(ckp_dir, **kwargs)
        if isinstance(load_from, dict) and 'state_dict' in load_from:
            load_from = load_from['state_dict']

        # Auto-initialize Stage 3 LUT parameters/buffers if present in the checkpoint
        if 'LUT_4d' in load_from and self.model.LUT_4d is None:
            self.model.init_lut_params(device=self.device)

        self.model.load_state_dict(load_from, strict=strict)
