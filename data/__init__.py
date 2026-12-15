from torch.utils.data import DataLoader
from data.dataloader import CVCPDataloader, HEVC_TEST_Dataloader


class Data:
    def __init__(self, args):
        self.loader_hevc_test = DataLoader(
            HEVC_TEST_Dataloader(
                datadir=args.hevc_test_dir,
                QP=args.QP,
                rgb_range=args.rgb_range,
                frame_num=args.frame_num,
                gt_set_name=args.test_set_name,
            ),
            batch_size=1,
            shuffle=False,
            num_workers=args.num_workers,
        )

        self.loader_cvcp_train = DataLoader(
            CVCPDataloader(
                datadir=args.dataset_dir,
                patch_size=args.patch_size,
                rgb_range=args.rgb_range,
                iters=args.iters * args.batch_size,
                frame_num=args.frame_num,
                QP=args.QP,
            ),
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=args.num_workers,
        )
