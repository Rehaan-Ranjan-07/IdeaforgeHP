"""Minimal training entry point for the released SAMF model."""

import contextlib
import csv
import json
import logging
import math
import multiprocessing
import os
import shutil
import subprocess
import time
from datetime import datetime
from os.path import dirname, exists, join
from uuid import uuid4

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

import commons
import datasets_ws
import parser
import test
import util
from model import network


logging.basicConfig(level=logging.INFO)
torch.backends.cudnn.benchmark = True

# Fixed columns so eval-only and training rows share one summary.csv
SUMMARY_FIELDS = [
    "run_id", "dataset", "mode", "backbone", "input_size", "trainable_blocks",
    "R@1", "R@5", "R@10", "R@20", "best_epoch", "best_val_R@5", "epochs_run", "epoch_time_s",
    "params_total_M", "params_trainable_M", "amp", "lr_head", "lr_backbone", "checkpoint",
    "git_sha", "finished_at",
]


def _modalities(batch_size, negatives_per_query, device):
    """Return 1 for thermal queries and 0 for satellite images."""
    group_size = 2 + negatives_per_query
    modality = torch.zeros(batch_size * group_size, dtype=torch.long, device=device)
    modality[::group_size] = 1
    return modality


def _triplet_loss(features, local_indexes, batch_size, negatives_per_query, criterion):
    triplets = local_indexes.view(batch_size, negatives_per_query, 3).transpose(0, 1)
    loss = 0.0
    for batch_triplets in triplets:
        query_idx, positive_idx, negative_idx = batch_triplets.T
        loss = loss + criterion(
            features[query_idx], features[positive_idx], features[negative_idx]
        )
    return loss / (batch_size * negatives_per_query)


def _set_features_dim(args, model):
    """Final descriptor size: NetVLAD = 128 x clusters; SALAD = token_dim + clusters x cluster_dim."""
    if args.aggregation == "salad":
        args.features_dim = model.aggregation.out_dim
    else:
        args.features_dim *= args.netvlad_clusters


def _autocast(args):
    if args.amp in ("bf16", "fp16"):
        return torch.autocast(device_type="cuda" if args.device == "cuda" else "cpu",
                              dtype=torch.bfloat16 if args.amp == "bf16" else torch.float16)
    return contextlib.nullcontext()


def _grad_scaler(args):
    """Loss scaling for fp16 (disabled = a pass-through, so bf16 / fp32 behave exactly as before)."""
    enabled = args.amp == "fp16" and args.device == "cuda"
    try:
        return torch.amp.GradScaler("cuda", enabled=enabled)
    except (AttributeError, TypeError):
        return torch.cuda.amp.GradScaler(enabled=enabled)


def _build_optimizer(args, model):
    """Adam as in SAMF; trainable backbone params get their own LR."""
    backbone_params = [p for p in model.backbone.parameters() if p.requires_grad]
    backbone_ids = {id(p) for p in backbone_params}
    head_params = [p for p in model.parameters() if p.requires_grad and id(p) not in backbone_ids]
    groups = [{"params": head_params, "lr": args.lr}]
    if backbone_params:
        groups.append({"params": backbone_params, "lr": args.backbone_lr})
    return torch.optim.Adam(groups, lr=args.lr, weight_decay=0.0)


def _log_parameter_counts(model):
    counts = {}
    for name, module in [("backbone", model.backbone), ("total", model)]:
        total = sum(p.numel() for p in module.parameters())
        trainable = sum(p.numel() for p in module.parameters() if p.requires_grad)
        counts[name] = (total, trainable)
        logging.info("Params %-8s total=%.2fM trainable=%.2fM frozen=%.2fM",
                     name, total / 1e6, trainable / 1e6, (total - trainable) / 1e6)
    return counts


def _load_model_weights(model, checkpoint_path, device):
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    state_dict = checkpoint.get("model_state_dict", checkpoint)
    state_dict = {k[len("module."):] if k.startswith("module.") else k: v for k, v in state_dict.items()}
    state_dict = util._remap_legacy_dsm_state_dict_keys(state_dict)
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    # timm may register some Swin buffers (e.g. relative_position_index) differently across versions
    real_missing = [k for k in missing if "relative_position_index" not in k and "attn_mask" not in k]
    logging.info("Loaded %s | missing=%d (non-buffer %d) unexpected=%d",
                 checkpoint_path, len(missing), len(real_missing), len(unexpected))
    if real_missing or unexpected:
        raise RuntimeError(f"Checkpoint does not match the model. missing={real_missing[:10]} "
                           f"unexpected={unexpected[:10]}")
    if isinstance(checkpoint, dict) and checkpoint.get("optimizer_state_dict"):
        trained = sum(s["exp_avg"].numel() for s in checkpoint["optimizer_state_dict"]["state"].values()
                      if "exp_avg" in s)
        logging.info("Checkpoint epoch=%s | params with Adam state (trained in that run)=%.2fM",
                     checkpoint.get("epoch_num"), trained / 1e6)
    return checkpoint


def _git_sha():
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"],
                                       cwd=dirname(os.path.abspath(__file__)), text=True).strip()
    except Exception:
        return "unknown"


def _write_results(args, recalls, extra):
    row = {
        "run_id": args.run_id or os.path.basename(args.save_dir),
        "dataset": args.dataset_name,
        "backbone": args.backbone if args.backbone != "dinov2" else f"dinov2:{args.dinov2_path}",
        "input_size": f"{args.resize[0]}x{args.resize[1]}",
        "trainable_blocks": args.dinov2_trainable_blocks if args.backbone == "dinov2" else "",
    }
    row.update({f"R@{n}": round(float(r), 2) for n, r in zip(args.recall_values, recalls)})
    row.update(extra)
    row["git_sha"] = _git_sha()
    row["finished_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with open(join(args.save_dir, "results.json"), "w") as f:
        json.dump(row, f, indent=2)
    if args.summary_csv:
        os.makedirs(dirname(os.path.abspath(args.summary_csv)), exist_ok=True)
        write_header = not exists(args.summary_csv)
        with open(args.summary_csv, "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=SUMMARY_FIELDS, restval="", extrasaction="ignore")
            if write_header:
                writer.writeheader()
            writer.writerow(row)
    logging.info("Results: %s", row)


def main():
    args = parser.parse_arguments()
    if args.device == "cuda" and not torch.cuda.is_available():
        logging.warning("CUDA is unavailable; falling back to CPU.")
        args.device = "cpu"
    start_time = datetime.now()
    if args.run_dir:
        args.save_dir = args.run_dir
        if exists(join(args.save_dir, "DONE")):
            logging.info("%s already has DONE; nothing to do.", args.save_dir)
            return
        last = join(args.save_dir, "last_model.pth")
        if args.resume is None and args.eval_ckpt is None and exists(last):
            args.resume = last
    else:
        args.save_dir = join(
            "logs",
            args.save_dir,
            f"{args.dataset_name}-{start_time.strftime('%Y-%m-%d_%H-%M-%S')}-{uuid4()}",
        )
    commons.setup_logging(args.save_dir, exist_ok=bool(args.run_dir))
    commons.make_deterministic(args.seed)
    logging.info("Arguments: %s", args)
    logging.info(
        "Using %d GPU(s) and %d CPU(s)",
        torch.cuda.device_count() if torch.cuda.is_available() else 0,
        multiprocessing.cpu_count(),
    )

    test_ds = datasets_ws.BaseDataset(args, args.datasets_folder, args.dataset_name, "test")
    logging.info("Test set: %s", test_ds)

    model = network.GeoLocalizationNet(args).to(args.device)
    param_counts = _log_parameter_counts(model)

    if args.eval_ckpt:
        _set_features_dim(args, model)
        _load_model_weights(model, args.eval_ckpt, args.device)
        model.eval()
        with _autocast(args):
            recalls, recalls_str = test.test(args, test_ds, model, test_method=args.test_method)
        logging.info("Test recalls: %s", recalls_str)
        _write_results(args, recalls, {
            "mode": "eval",
            "checkpoint": args.eval_ckpt,
            "params_total_M": round(param_counts["total"][0] / 1e6, 2),
        })
        if args.run_dir:
            open(join(args.save_dir, "DONE"), "w").close()
        return

    train_ds = datasets_ws.TripletsDataset(
        args, args.datasets_folder, args.dataset_name, "train", args.negs_num_per_query
    )
    val_ds = datasets_ws.BaseDataset(args, args.datasets_folder, args.dataset_name, "val")
    logging.info("Train set: %s", train_ds)
    logging.info("Validation set: %s", val_ds)

    if args.resume:
        # the head's weights come from the checkpoint; skip the k-means init.
        _set_features_dim(args, model)
    else:
        if args.aggregation == "netvlad":
            # NetVLAD needs a one-time initialization from training images (SALAD does not).
            train_ds.is_inference = True
            model.aggregation.initialize_netvlad_layer(args, train_ds, model)
            train_ds.is_inference = False
        _set_features_dim(args, model)
    # NetVLAD initialization recreates its centroids and assignment layer on
    # the default device. Move the complete model back to the selected device.
    model.to(args.device)

    optimizer = _build_optimizer(args, model)
    criterion = nn.TripletMarginLoss(margin=args.margin, p=2, reduction="sum")
    scaler = _grad_scaler(args)
    best_r5 = 0.0
    not_improved = 0
    start_epoch = 0
    epoch_times = []
    if args.resume:
        checkpoint = torch.load(args.resume, map_location=args.device, weights_only=False)
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        start_epoch = checkpoint["epoch_num"] + 1
        # "best_r5" is stored before that epoch's update, so include its own R@5
        best_r5 = max(checkpoint["best_r5"], checkpoint["recalls"][1])
        not_improved = checkpoint.get("not_improved_num", 0)
        epoch_times = checkpoint.get("epoch_times", [])
        # the final test reloads best_model.pth from the new run folder
        src_best = join(dirname(args.resume), "best_model.pth")
        dst_best = join(args.save_dir, "best_model.pth")
        if os.path.abspath(src_best) != os.path.abspath(dst_best):
            shutil.copyfile(src_best, dst_best)
        logging.info("Resumed from %s: starting at epoch %02d, best R@5=%.1f",
                     args.resume, start_epoch, best_r5)

    for epoch in range(start_epoch, args.epochs_num):
        logging.info("Start training epoch %02d", epoch)
        epoch_start = time.perf_counter()
        epoch_losses = []
        loops = math.ceil(args.queries_per_epoch / args.cache_refresh_rate)

        for loop in range(loops):
            train_ds.is_inference = True
            with _autocast(args):
                train_ds.compute_triplets(args, model, epoch_num=epoch)
            train_ds.is_inference = False
            loader = DataLoader(
                train_ds,
                batch_size=args.train_batch_size,
                num_workers=args.num_workers,
                collate_fn=datasets_ws.collate_fn,
                drop_last=True,
            )

            model.train()
            for images, local_indexes, _ in tqdm(loader, ncols=100):
                modalities = _modalities(
                    args.train_batch_size,
                    args.negs_num_per_query,
                    args.device,
                )
                with _autocast(args):
                    features = model(
                        images.to(args.device),
                        is_train=True,
                        modality=modalities,
                    )
                loss = _triplet_loss(
                    features.float(),
                    local_indexes,
                    args.train_batch_size,
                    args.negs_num_per_query,
                    criterion,
                )
                optimizer.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                epoch_losses.append(float(loss.detach().cpu()))

            del loader

        epoch_times.append(time.perf_counter() - epoch_start)
        logging.info(
            "Finished epoch %02d | loss=%.6f | time=%.1fs",
            epoch,
            float(np.mean(epoch_losses)),
            epoch_times[-1],
        )

        model.eval()
        with _autocast(args):
            recalls, recalls_str = test.test(args, val_ds, model)
        logging.info("Validation recalls: %s", recalls_str)
        is_best = recalls[1] > best_r5
        if is_best:
            best_r5 = recalls[1]
            not_improved = 0
            logging.info("New best model: epoch=%02d, R@5=%.1f", epoch, best_r5)
        else:
            not_improved += 1
        util.save_checkpoint(
            args,
            {
                "epoch_num": epoch,
                "model_state_dict": model.state_dict(),
                "model_db_state_dict": None,
                "DA_state_dict": None,
                "optimizer_state_dict": optimizer.state_dict(),
                "recalls": recalls,
                "best_r5": best_r5,
                "not_improved_num": not_improved,
                "epoch_times": epoch_times,
            },
            is_best,
            filename="last_model.pth",
        )
        if not_improved >= args.patience:
            logging.info("Early stopping after %d unimproved epochs", not_improved)
            break

    checkpoint = torch.load(join(args.save_dir, "best_model.pth"), map_location=args.device,
                            weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    with _autocast(args):
        recalls, recalls_str = test.test(
            args, test_ds, model, test_method=args.test_method
        )
    logging.info("Final test recalls: %s", recalls_str)
    _write_results(args, recalls, {
        "mode": "train",
        "epochs_run": len(epoch_times),
        "best_epoch": checkpoint["epoch_num"],
        "best_val_R@5": round(float(best_r5), 2),
        "epoch_time_s": round(float(np.mean(epoch_times)), 1) if epoch_times else "",
        "params_total_M": round(param_counts["total"][0] / 1e6, 2),
        "params_trainable_M": round(param_counts["total"][1] / 1e6, 2),
        "amp": args.amp,
        "lr_head": args.lr,
        "lr_backbone": args.backbone_lr,
    })
    if args.run_dir:
        open(join(args.save_dir, "DONE"), "w").close()


if __name__ == "__main__":
    main()
