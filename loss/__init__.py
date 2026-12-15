import torch.nn as nn


class Loss(nn.modules.loss._Loss):
    def __init__(self, args):
        super(Loss, self).__init__()
        self.loss_type = args.loss_type.upper()

        if self.loss_type in ('MSE', 'L2'):
            self.loss_function = nn.MSELoss()
        elif self.loss_type == 'L1':
            self.loss_function = nn.L1Loss()
        elif self.loss_type == 'SL1':
            self.loss_function = nn.SmoothL1Loss()
        else:
            raise ValueError(f"Unsupported loss_type: '{args.loss_type}'. Expected 'L2', 'MSE', 'L1', or 'SL1'.")

    def forward(self, sr, hr):
        return self.loss_function(sr, hr)
