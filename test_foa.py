import argparse
import math
from pathlib import Path

import torch
import yaml
from torch.utils.data import DataLoader
from tqdm import tqdm

from datasets import get_dataset
from diffusion import create_flow_matching
from sample_foa import load_trained_model
from tools.data_processing import data_processing, match_time_frequency_size
from tools.foa_losses import (
    compute_xyz_aux_losses,
    expand_foa_channel_loss_weights,
    expand_foa_channel_scales,
)
from tools.foa_metrics import (
    channel_names_for_target,
    correlation_from_stats,
    create_correlation_stats,
    format_correlation_report,
    update_correlation_stats,
)
from tools.foa_residual import stereo_to_foa_base_spec
from tools.transforms_audio.audio2spec import AudioToSpec
from tools.transforms_audio.spec2audio import SpecToAudio


def load_config(path):
    with open(path, "r") as file:
        return yaml.safe_load(file)


def config_for_checkpoint_eval(config, checkpoint):
    config = dict(config)
    checkpoint_metric_config = checkpoint.get("best_metric_config")
    if checkpoint_metric_config is not None:
        for key, value in checkpoint_metric_config.items():
            config[key] = value
        if "aux_channel_mode" not in checkpoint_metric_config:
            config["aux_channel_mode"] = "xyz"
    return config


def decode_foa_spec_to_stereo(foa_spec, angle_deg=30.0):
    angle = math.radians(angle_deg)
    w = foa_spec[:, 0:2]
    x = foa_spec[:, 2:4]
    y = foa_spec[:, 4:6]

    front = math.cos(angle) * x
    side = math.sin(angle) * y
    left = 0.70710678 * w + 0.5 * (front + side)
    right = 0.70710678 * w + 0.5 * (front - side)
    return torch.cat([left, right], dim=1)


def reconstruct_x0_from_flow(loss_dict, flow, x):
    t_view = flow._extract_time(loss_dict["t_cont"], x)
    return loss_dict["x_t"] + (1.0 - t_view) * loss_dict["model_output"]


def create_test_loader(config, args):
    test_cfg = config.get("test", {})
    data_cfg = dict(config["data"])
    data_cfg.update(test_cfg.get("data", {}))

    if data_cfg.get("name") == "StereoFOA":
        data_cfg["split"] = args.split
        data_cfg["random_crop"] = False

    data_cfg["subset_fraction"] = args.subset_fraction
    data_cfg["subset_seed"] = args.subset_seed
    if args.max_samples > 0:
        data_cfg["max_samples"] = args.max_samples

    dataset = get_dataset(data_cfg)
    return DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
    )


@torch.no_grad()
def evaluate(
    model,
    dataloader,
    flow,
    audio_to_spec,
    spec_to_audio,
    config,
    device,
):
    spec_scale = config.get("spec_scale", 1.0)
    target_mode = config.get("target_mode", "full_foa")
    stereo_consistency_weight = config.get("stereo_consistency_weight", 0.0)
    stereo_decode_angle_deg = config.get("stereo_decode_angle_deg", 30.0)
    xyz_waveform_l1_weight = config.get("xyz_waveform_l1_weight", 0.0)
    xyz_mrstft_weight = config.get("xyz_mrstft_weight", 0.0)
    xyz_aux_spec_clip = config.get("xyz_aux_spec_clip", config.get("sample_spec_clip"))
    xyz_aux_time_shift_max_lag = config.get("xyz_aux_time_shift_max_lag", 0)
    xyz_aux_time_shift_stride = config.get("xyz_aux_time_shift_stride", 1)
    aux_channel_mode = config.get("aux_channel_mode", "xyz")
    xyz_mrstft_resolutions = config.get("xyz_mrstft_resolutions", [])
    residual_learning = config.get("residual_learning", False)
    spec_size = tuple(config["input_size"])
    channel_names = channel_names_for_target(target_mode)

    flow_channel_loss_weights = expand_foa_channel_loss_weights(
        config.get("foa_channel_loss_weights"),
        target_mode,
        config["in_channels"],
        device,
        torch.float32,
    )
    foa_channel_scales = expand_foa_channel_scales(
        config.get("foa_channel_scales"),
        target_mode,
        config["in_channels"],
        device,
        torch.float32,
    )

    totals = {
        "loss": 0.0,
        "flow_loss": 0.0,
        "consistency_loss": 0.0,
        "xyz_waveform_l1_loss": 0.0,
        "xyz_mrstft_loss": 0.0,
        "xyz_aux_loss": 0.0,
    }
    corr_stats = create_correlation_stats(len(channel_names), device)
    model.eval()

    for data in tqdm(dataloader, desc="Testing"):
        fixed_w_audio = None
        if stereo_consistency_weight > 0 and target_mode == "foa_xyz":
            stereo_audio = data["stereo"].to(device)
            fixed_w_audio = (
                stereo_audio[:, 0:1, :] + stereo_audio[:, 1:2, :]
            ) / math.sqrt(2.0)

        x, cond_tf = data_processing(
            data=data,
            preprocess_func=audio_to_spec,
            device=device,
            target_mode=target_mode,
        )
        x = match_time_frequency_size(x, spec_size)
        cond_tf = match_time_frequency_size(cond_tf, spec_size)

        base_spec = None
        if residual_learning:
            base_spec = stereo_to_foa_base_spec(
                data["stereo"].to(device),
                audio_to_spec,
                device,
                target_mode=target_mode,
                angle_deg=stereo_decode_angle_deg,
            )
            base_spec = match_time_frequency_size(base_spec, spec_size)

        if foa_channel_scales is not None:
            x = x * foa_channel_scales.view(1, -1, 1, 1)
            if base_spec is not None:
                base_spec = base_spec * foa_channel_scales.view(1, -1, 1, 1)
        if spec_scale != 1.0:
            x = x * spec_scale
            cond_tf = cond_tf * spec_scale
            if base_spec is not None:
                base_spec = base_spec * spec_scale
        model_target = x - base_spec if residual_learning else x

        t = torch.randint(0, flow.num_timesteps, (model_target.shape[0],), device=device)
        loss_dict = flow.training_losses(
            model,
            model_target,
            t,
            dict(y=cond_tf),
            channel_weights=flow_channel_loss_weights,
        )
        flow_loss = loss_dict["loss"].mean()
        consistency_loss = torch.zeros((), device=device)
        xyz_waveform_l1_loss = torch.zeros((), device=device)
        xyz_mrstft_loss = torch.zeros((), device=device)

        pred_x0 = reconstruct_x0_from_flow(loss_dict, flow, model_target)
        if residual_learning:
            pred_x0 = pred_x0 + base_spec
        update_correlation_stats(corr_stats, pred_x0, x)

        if xyz_waveform_l1_weight > 0 or xyz_mrstft_weight > 0:
            xyz_aux_losses = compute_xyz_aux_losses(
                pred_spec=pred_x0,
                target_spec=x,
                target_mode=target_mode,
                spec_to_audio=spec_to_audio,
                device=device,
                spec_scale=spec_scale,
                channel_scales=foa_channel_scales,
                spec_clip=xyz_aux_spec_clip,
                mrstft_resolutions=xyz_mrstft_resolutions,
                aux_channel_mode=aux_channel_mode,
                time_shift_max_lag=xyz_aux_time_shift_max_lag,
                time_shift_stride=xyz_aux_time_shift_stride,
            )
            xyz_waveform_l1_loss = xyz_aux_losses["waveform_l1"]
            xyz_mrstft_loss = xyz_aux_losses["mrstft"]

        if stereo_consistency_weight > 0:
            consistency_pred_x0 = pred_x0
            if foa_channel_scales is not None:
                consistency_pred_x0 = consistency_pred_x0 / foa_channel_scales.view(1, -1, 1, 1)
            if target_mode == "foa_xyz":
                w_spec = audio_to_spec(fixed_w_audio, device)
                w_spec = match_time_frequency_size(w_spec, spec_size)
                if spec_scale != 1.0:
                    w_spec = w_spec * spec_scale
                consistency_pred_x0 = torch.cat([w_spec, consistency_pred_x0], dim=1)
            pred_stereo = decode_foa_spec_to_stereo(
                consistency_pred_x0,
                angle_deg=stereo_decode_angle_deg,
            )
            consistency_loss = ((pred_stereo - cond_tf) ** 2).mean()

        xyz_aux_loss = (
            xyz_waveform_l1_weight * xyz_waveform_l1_loss
            + xyz_mrstft_weight * xyz_mrstft_loss
        )
        loss = flow_loss + stereo_consistency_weight * consistency_loss + xyz_aux_loss

        totals["loss"] += loss.item()
        totals["flow_loss"] += flow_loss.item()
        totals["consistency_loss"] += consistency_loss.item()
        totals["xyz_waveform_l1_loss"] += xyz_waveform_l1_loss.item()
        totals["xyz_mrstft_loss"] += xyz_mrstft_loss.item()
        totals["xyz_aux_loss"] += xyz_aux_loss.item()

    denom = len(dataloader)
    for key in totals:
        totals[key] /= denom
    totals["correlations"] = correlation_from_stats(corr_stats).detach().cpu()
    totals["channel_names"] = channel_names
    return totals


def main():
    parser = argparse.ArgumentParser(description="Evaluate a stereo-to-FOA checkpoint on a split.")
    parser.add_argument("--config_yaml", default="config/train_stereo_foa.yaml", type=str)
    parser.add_argument("--checkpoint", type=str, help="Defaults to best.pt under checkpoint_dir.")
    parser.add_argument("--split", default="test", type=str)
    parser.add_argument("--batch_size", default=None, type=int)
    parser.add_argument("--subset_fraction", default=0.1, type=float)
    parser.add_argument("--subset_seed", default=0, type=int)
    parser.add_argument("--max_samples", default=0, type=int)
    parser.add_argument("--seed", default=1234, type=int)
    args = parser.parse_args()

    config = load_config(args.config_yaml)
    if args.checkpoint is None:
        args.checkpoint = str(Path(config["checkpoint_dir"]) / "best.pt")
    if args.batch_size is None:
        args.batch_size = config.get("test", {}).get("batch_size", config["batch_size"])

    torch.manual_seed(args.seed)
    device = config["device"] if torch.cuda.is_available() else "cpu"
    model, checkpoint = load_trained_model(config, args.checkpoint, device)
    eval_config = config_for_checkpoint_eval(config, checkpoint)
    dataloader = create_test_loader(eval_config, args)
    flow = create_flow_matching()
    audio_to_spec = AudioToSpec().to(device)
    spec_to_audio = SpecToAudio().to(device)

    print(f"Checkpoint: {args.checkpoint}")
    print(f"Split: {args.split}")
    print(f"Subset fraction: {args.subset_fraction}")
    print(f"Subset size: {len(dataloader.dataset)}")
    metrics = evaluate(
        model,
        dataloader,
        flow,
        audio_to_spec,
        spec_to_audio,
        eval_config,
        device,
    )

    print(f"Test Loss: {metrics['loss']:.6f}")
    print(f"Test Flow Loss: {metrics['flow_loss']:.6f}")
    print(f"Test Stereo Consistency Loss: {metrics['consistency_loss']:.6f}")
    print(
        f"Test aux losses ({eval_config.get('aux_channel_mode', 'xyz')}): "
        f"waveform_l1={metrics['xyz_waveform_l1_loss']:.6f}, "
        f"mrstft={metrics['xyz_mrstft_loss']:.6f}, "
        f"weighted={metrics['xyz_aux_loss']:.6f}"
    )
    print(format_correlation_report(metrics["correlations"], metrics["channel_names"]))


if __name__ == "__main__":
    main()
