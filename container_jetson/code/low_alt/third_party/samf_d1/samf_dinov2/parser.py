"""Command-line options for the public SAMF training recipe.

This repository exposes one reproducible training path: Swin-T + NetVLAD +
triplet loss with DSEM and MARM. The defaults below are the settings used by
the released experiment; only dataset, runtime, and training-length options
are configurable from the command line.
"""

import argparse
import os


def parse_arguments(argv=None):
    parser = argparse.ArgumentParser(
        description="Train SAMF on the thermal-to-satellite dataset.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--datasets_folder", default=None,
                        help="Directory containing the dataset folder.")
    parser.add_argument("--dataset_name", default="satellite-thermal-dataset-v1",
                        help="Dataset folder name.")
    parser.add_argument("--save_dir", default="samf_swin_dsm_marm",
                        help="Subdirectory created under ./logs.")
    parser.add_argument("--resize", type=int, nargs=2, default=[256, 256],
                        metavar=("HEIGHT", "WIDTH"), help="Input image size.")
    parser.add_argument("--train_batch_size", type=int, default=4)
    parser.add_argument("--infer_batch_size", type=int, default=16)
    parser.add_argument("--num_workers", type=int, default=8)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epochs_num", type=int, default=30)
    parser.add_argument("--queries_per_epoch", type=int, default=10000)
    parser.add_argument("--cache_refresh_rate", type=int, default=200)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--patience", type=int, default=100)
    parser.add_argument("--margin", type=float, default=0.1)
    parser.add_argument("--prior_location_threshold", type=int, default=-1)
    parser.add_argument("--val_positive_dist_threshold", type=int, default=50)
    parser.add_argument("--train_positives_dist_threshold", type=int, default=35)
    parser.add_argument("--recall_values", type=int, nargs="+", default=[1, 5, 10, 20])
    parser.add_argument("--resume", default=None,
                        help="Path to last_model.pth to continue training from.")
    # Backbone swap (DINOv2) and experiment harness options.
    parser.add_argument("--backbone", choices=["swin_t", "dinov2"], default="swin_t")
    parser.add_argument("--dinov2_path", default="facebook/dinov2-base",
                        help="Local HF folder (config.json + model.safetensors) or hub id.")
    parser.add_argument("--dinov2_trainable_blocks", type=int, default=4,
                        help="Train the last N DINOv2 blocks; 0 = fully frozen backbone.")
    parser.add_argument("--backbone_lr", type=float, default=None,
                        help="LR for trainable backbone params (default: --lr).")
    parser.add_argument("--amp", choices=["none", "bf16", "fp16"], default="none",
                        help="bf16 autocast (A100 / L4 / G4: Ampere or newer), or fp16 autocast with loss scaling "
                        "(T4 and other pre-Ampere GPUs).")
    parser.add_argument("--run_dir", default=None,
                        help="Fixed output folder. Resumes from its last_model.pth if present "
                             "and writes DONE + results.json when finished.")
    parser.add_argument("--run_id", default=None, help="Name used in the summary CSV.")
    parser.add_argument("--summary_csv", default=None, help="CSV to append the final test row to.")
    parser.add_argument("--head", choices=["netvlad", "salad"], default="netvlad",
                        help="Aggregation head: netvlad = the released SAMF; salad = optimal-transport aggregation "
                             "(replaces NetVLAD, 8448-d).")
    parser.add_argument("--salad_clusters", type=int, default=64)
    parser.add_argument("--salad_cluster_dim", type=int, default=128)
    parser.add_argument("--salad_token_dim", type=int, default=256)
    parser.add_argument("--salad_iters", type=int, default=3, help="Sinkhorn iterations.")
    parser.add_argument("--eval_ckpt", default=None,
                        help="Skip training: evaluate this checkpoint on the test set.")
    args = parser.parse_args(argv)

    if args.datasets_folder is None:
        args.datasets_folder = os.environ.get("DATASETS_FOLDER")
    if not args.datasets_folder:
        parser.error("--datasets_folder is required (or set DATASETS_FOLDER).")
    if args.queries_per_epoch % args.cache_refresh_rate != 0:
        parser.error("queries_per_epoch must be divisible by cache_refresh_rate.")

    if args.backbone == "dinov2" and any(s % 14 for s in args.resize):
        parser.error("--resize must be a multiple of 14 for DINOv2 (e.g. 252 252).")
    if args.backbone_lr is None:
        args.backbone_lr = args.lr

    # Fixed SAMF architecture options.
    args.aggregation = args.head
    args.netvlad_clusters = 64
    args.conv_output_dim = 8192
    args.add_bn = True
    args.l2 = "before_pool"
    args.pretrain = "imagenet"
    args.off_the_shelf = "imagenet"
    args.criterion = "triplet"
    args.optim = "adam"
    args.weight_decay = 0.0
    args.backbone_lr_mult = 1.0
    args.negs_num_per_query = 10
    args.neg_samples_num = 1000
    args.mining = "partial"
    args.use_faiss_gpu = False
    args.use_best_n = 1
    args.test_method = "hard_resize"
    args.majority_weight = 0.01
    args.efficient_ram_testing = False
    args.compute_map = False
    args.map_k = 1000
    args.freeze_backbone_bn = False
    args.unfreeze = False
    args.remove_relu = False
    args.non_local = False
    args.num_non_local = 1
    args.channel_bottleneck = 128
    args.fc_output_dim = None
    args.trunc_te = None
    args.freeze_te = None
    args.work_with_tokens = False
    args.DA = "none"

    # DSEM and MARM settings used in the paper.
    args.use_dsm = True
    args.dsm_num_dirs = 8
    args.dsm_low_kernel = 5
    args.dsm_use_semantic_branch = 1
    args.dsm_use_directional_branch = 1
    args.dsm_use_low_frequency_branch = 1
    args.lambda_dir = 0.0
    args.lambda_struct_triplet = 0.0
    args.struct_margin = 0.05
    args.use_modality_affine_remap = True
    args.modality_affine_sigma_gamma = 0.02
    args.modality_affine_sigma_beta = 0.01

    # Dataset preprocessing used by this recipe.
    args.G_contrast = True
    args.G_gray = False
    args.brightness = None
    args.contrast = None
    args.saturation = None
    args.hue = None
    args.rand_perspective = None
    args.horizontal_flip = False
    args.random_resized_crop = None
    args.random_rotation = None

    # Evaluation switches retained as fixed values for train.py.
    args.G_test_norm = "batch"
    args.features_dim = None
    return args
