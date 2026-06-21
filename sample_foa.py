import argparse
import math
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import yaml
from scipy.signal import resample_poly
from tqdm import tqdm

from diffusion import create_flow_matching
from models import DiT
from tools.data_processing import match_time_frequency_size
from tools.foa_losses import expand_foa_channel_scales
from tools.foa_residual import stereo_to_foa_base_spec
from tools.transforms_audio.audio2spec import AudioToSpec
from tools.transforms_audio.spec2audio import SpecToAudio


FOA_CHANNELS = ("W", "X", "Y", "Z")


def load_config(path):
    with open(path, "r") as file:
        return yaml.safe_load(file)


def build_model(config, device):
    model = DiT(
        input_size=tuple(config["input_size"]),
        patch_size=config["patch_size"],
        in_channels=config["in_channels"],
        hidden_size=config["hidden_size"],
        depth=config["depth"],
        num_heads=config["num_heads"],
        learn_sigma=False,
        cond_channels=config.get("cond_channels", 2),
        cond_fusion=config.get("cond_fusion", "adaln"),
    )
    model.to(device)
    return model


def model_config_for_checkpoint(config, checkpoint):
    model_cfg = dict(config)
    checkpoint_model_cfg = checkpoint.get("model_config")
    if checkpoint_model_cfg is not None:
        model_cfg.update(checkpoint_model_cfg)
        return model_cfg

    state_dict = checkpoint.get("model_state_dict", {})
    has_additive_condition = any(".y_to_x." in f".{key}" for key in state_dict)
    model_cfg["cond_fusion"] = "adaln_add" if has_additive_condition else "adaln"
    return model_cfg


def load_trained_model(config, checkpoint_path, device):
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model = build_model(model_config_for_checkpoint(config, checkpoint), device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, checkpoint


def config_for_checkpoint_sampling(config, checkpoint):
    config = dict(config)
    checkpoint_metric_config = checkpoint.get("best_metric_config")
    if config.get("residual_learning") and (
        checkpoint_metric_config is None
        or not checkpoint_metric_config.get("residual_learning", False)
    ):
        print(
            "Warning: config enables residual_learning, but this checkpoint "
            "does not record residual training metadata. Make sure it was trained "
            "with residual_learning: true."
        )
    if checkpoint_metric_config is not None:
        for key in (
            "target_mode",
            "spec_scale",
            "foa_channel_scales",
            "residual_learning",
            "stereo_decode_angle_deg",
        ):
            if key in checkpoint_metric_config:
                config[key] = checkpoint_metric_config.get(key)
    elif config.get("foa_channel_scales") is not None:
        print("Checkpoint has no foa_channel_scales metadata; sampling without channel scale undo.")
        config["foa_channel_scales"] = None
    return config


def resample_audio(audio, orig_sr, target_sr):
    if orig_sr == target_sr:
        return audio.astype(np.float32)

    gcd = math.gcd(orig_sr, target_sr)
    up = target_sr // gcd
    down = orig_sr // gcd
    return resample_poly(audio, up, down, axis=1).astype(np.float32)


def crop_or_pad(audio, target_length):
    if target_length is None:
        return audio

    if audio.shape[1] > target_length:
        return audio[:, :target_length]

    if audio.shape[1] < target_length:
        return np.pad(audio, ((0, 0), (0, target_length - audio.shape[1])))

    return audio


def correlation_quality(value):
    if not np.isfinite(value):
        return "无效"
    if value >= 0.9:
        return "很好"
    if value >= 0.7:
        return "还可以"
    if value >= 0.35:
        return "一般"
    return "很差"


def infer_gt_foa_path(stereo_path):
    stereo_path = Path(stereo_path)
    if stereo_path.parent.name == "stereo":
        gt_path = stereo_path.parent.parent / "foa" / stereo_path.name
        if gt_path.exists():
            return gt_path
    return None


def load_foa_for_eval(path, target_sr=None):
    audio, sr = sf.read(path, always_2d=True, dtype="float32")
    if audio.shape[1] != 4:
        raise RuntimeError(f"{path} has {audio.shape[1]} channels, expected FOA WXYZ.")
    if target_sr is not None and sr != target_sr:
        audio = resample_audio(audio.T, sr, target_sr).T
        sr = target_sr
    return audio, sr


def channel_correlations(generated_path, gt_path):
    generated, sr = load_foa_for_eval(generated_path)
    target, _ = load_foa_for_eval(gt_path, target_sr=sr)

    length = min(generated.shape[0], target.shape[0])
    generated = generated[:length]
    target = target[:length]

    correlations = []
    for channel in range(4):
        gen = generated[:, channel] - generated[:, channel].mean()
        gt = target[:, channel] - target[:, channel].mean()
        denom = np.sqrt(np.sum(gen * gen) * np.sum(gt * gt))
        correlations.append(float(np.sum(gen * gt) / denom) if denom > 0 else np.nan)
    return correlations


def print_correlation_report(correlations):
    values = np.asarray(correlations, dtype=np.float64)
    if values.ndim == 1:
        values = values[None, :]

    finite_rows = values[np.isfinite(values).all(axis=1)]
    if finite_rows.size == 0:
        print("没有计算到有效的 FOA 相关性指标。")
        return

    print("\nFOA 通道相关性统计：")
    for index, name in enumerate(FOA_CHANNELS):
        channel_values = finite_rows[:, index]
        corr_min = float(np.min(channel_values))
        corr_max = float(np.max(channel_values))
        corr_mean = float(np.mean(channel_values))
        quality = correlation_quality(corr_mean)
        print(
            f"{name} 通道：{quality}，相关性大概 "
            f"{corr_min:.2f} ~ {corr_max:.2f}，平均 {corr_mean:.2f}"
        )


def write_foa_channel_wavs(foa_audio, output_path, sample_rate, channels_dir=None):
    output_path = Path(output_path)
    channels_dir = Path(channels_dir) if channels_dir else output_path.parent / f"{output_path.stem}_channels"
    channels_dir.mkdir(parents=True, exist_ok=True)

    for channel_index, channel_name in enumerate(FOA_CHANNELS):
        channel_path = channels_dir / f"{output_path.stem}_{channel_name}.wav"
        sf.write(channel_path, foa_audio[channel_index], sample_rate)

    return channels_dir


def default_gt_channels_dir(output_path):
    output_path = Path(output_path)
    return output_path.parent / f"{output_path.stem}_gt_channels"


def load_foa_channel_first(path, sample_rate):
    foa_audio, sr = load_foa_for_eval(path, target_sr=sample_rate)
    return foa_audio.T, sr


def write_foa_channel_set_wavs(foa_audio, output_path, sample_rate, channels_root):
    output_path = Path(output_path)
    channels_root = Path(channels_root)

    for channel_index, channel_name in enumerate(FOA_CHANNELS):
        channel_dir = channels_root / channel_name
        channel_dir.mkdir(parents=True, exist_ok=True)
        sf.write(channel_dir / output_path.name, foa_audio[channel_index], sample_rate)


def load_stereo(path, sample_rate, clip_duration):
    audio, sr = sf.read(path, always_2d=True, dtype="float32")
    audio = audio.T

    if audio.shape[0] != 2:
        raise RuntimeError(f"{path} has {audio.shape[0]} channels, expected stereo.")

    audio = resample_audio(audio, sr, sample_rate)
    target_length = int(round(sample_rate * clip_duration)) if clip_duration else None
    audio = crop_or_pad(audio, target_length)
    return torch.from_numpy(audio).unsqueeze(0)


def generate_foa(model, flow, cond_spec, config, device, sampling_steps, sample_solver):
    latent_size = tuple(config["input_size"])
    noise = torch.randn(
        1,
        config["in_channels"],
        latent_size[0],
        latent_size[1],
        device=device,
    )
    model_kwargs = dict(y=cond_spec)

    with torch.no_grad():
        return flow.p_sample_loop(
            model.forward,
            noise.shape,
            noise,
            clip_denoised=False,
            model_kwargs=model_kwargs,
            progress=True,
            device=device,
            sampling_steps=sampling_steps,
            solver=sample_solver,
        )


def generate_one(
    input_path,
    output_path,
    model,
    flow,
    audio2spec,
    spec2audio,
    config,
    sample_rate,
    clip_duration,
    device,
    sampling_steps,
    sample_solver,
):
    spec_scale = config.get("spec_scale", 1.0)
    target_mode = config.get("target_mode", "full_foa")
    channel_scales = expand_foa_channel_scales(
        config.get("foa_channel_scales"),
        target_mode,
        config["in_channels"],
        device,
        torch.float32,
    )

    stereo = load_stereo(input_path, sample_rate, clip_duration).to(device)
    fixed_w_audio = None
    if target_mode == "foa_xyz":
        fixed_w_audio = (stereo[:, 0:1, :] + stereo[:, 1:2, :]) / math.sqrt(2.0)

    residual_learning = config.get("residual_learning", False)
    spec_size = tuple(config["input_size"])
    base_spec = None
    if residual_learning:
        base_spec = stereo_to_foa_base_spec(
            stereo,
            audio2spec,
            device,
            target_mode=target_mode,
            angle_deg=config.get("stereo_decode_angle_deg", 30.0),
        )
        base_spec = match_time_frequency_size(base_spec, spec_size)

    cond_spec = match_time_frequency_size(audio2spec(stereo.clone(), device), spec_size)
    cond_spec = cond_spec * spec_scale
    generated_spec = generate_foa(
        model,
        flow,
        cond_spec,
        config,
        device,
        sampling_steps=sampling_steps,
        sample_solver=sample_solver,
    )
    generated_spec = generated_spec / spec_scale
    if channel_scales is not None:
        generated_spec = generated_spec / channel_scales.view(1, -1, 1, 1)
    if residual_learning:
        residual_clip = config.get("sample_residual_clip")
        if residual_clip is not None:
            generated_spec = generated_spec.clamp(-residual_clip, residual_clip)
        generated_spec = base_spec + generated_spec
    spec_clip = config.get("sample_spec_clip")
    if spec_clip is not None:
        generated_spec = generated_spec.clamp(-spec_clip, spec_clip)
    if target_mode == "foa_xyz":
        w_spec = audio2spec(fixed_w_audio, device)
        w_spec = match_time_frequency_size(w_spec, spec_size)
        generated_spec = torch.cat([w_spec, generated_spec], dim=1)
    elif target_mode != "full_foa":
        raise ValueError(f"Unsupported target_mode: {target_mode}")
    peak_normalize = config.get("output_peak_normalize", False)
    foa_audio = spec2audio(
        generated_spec,
        device,
        normalize=peak_normalize,
    ).squeeze(0).cpu().numpy()
    output_gain = config.get("output_gain", 1.0)
    foa_audio = np.clip(foa_audio * output_gain, -1.0, 1.0)

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(output_path, foa_audio.T, sample_rate)
    return foa_audio


def main():
    parser = argparse.ArgumentParser(description="Generate FOA WXYZ audio from stereo wav files.")
    parser.add_argument("--config_yaml", default="config/train_stereo_foa.yaml", type=str)
    parser.add_argument("--checkpoint", type=str, help="Defaults to best.pt under checkpoint_dir.")
    parser.add_argument("--input_stereo", type=str, help="Single stereo wav input.")
    parser.add_argument("--output_foa", type=str, help="Single FOA wav output.")
    parser.add_argument("--gt_foa", type=str, help="Optional single FOA WXYZ ground truth.")
    parser.add_argument("--input_stereo_dir", type=str, help="Directory of stereo wav inputs.")
    parser.add_argument("--output_foa_dir", type=str, help="Directory to write generated FOA wavs.")
    parser.add_argument("--gt_foa_dir", type=str, help="Optional directory of FOA WXYZ ground truth wavs.")
    parser.add_argument("--output_channels_dir", type=str, help="Directory to write separate W/X/Y/Z wav files.")
    parser.add_argument("--gt_channels_dir", type=str, help="Directory to write separate ground-truth W/X/Y/Z wav files.")
    parser.add_argument("--max_samples", default=0, type=int, help="0 means process all files.")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--sampling_steps", default=200, type=int)
    parser.add_argument("--sample_solver", choices=("euler", "heun"), help="Flow ODE solver.")
    args = parser.parse_args()

    single_mode = args.input_stereo is not None or args.output_foa is not None
    batch_mode = args.input_stereo_dir is not None or args.output_foa_dir is not None
    if single_mode == batch_mode:
        raise ValueError(
            "Use either --input_stereo/--output_foa for one file, "
            "or --input_stereo_dir/--output_foa_dir for a full set."
        )
    if single_mode and (args.input_stereo is None or args.output_foa is None):
        raise ValueError("Single-file mode requires both --input_stereo and --output_foa.")
    if batch_mode and (args.input_stereo_dir is None or args.output_foa_dir is None):
        raise ValueError("Batch mode requires both --input_stereo_dir and --output_foa_dir.")

    config = load_config(args.config_yaml)
    if args.checkpoint is None:
        args.checkpoint = str(Path(config["checkpoint_dir"]) / "best.pt")

    sample_rate = config["data"]["sample_rate"]
    clip_duration = config["data"].get("clip_duration")
    device = config["device"] if torch.cuda.is_available() else "cpu"

    model, checkpoint = load_trained_model(config, args.checkpoint, device)
    sampling_config = config_for_checkpoint_sampling(config, checkpoint)
    flow = create_flow_matching(sampling_steps=args.sampling_steps)
    audio2spec = AudioToSpec()
    spec2audio = SpecToAudio()
    sample_solver = args.sample_solver or sampling_config.get("sample_solver", "euler")
    print(f"Using sample_solver={sample_solver}")

    if single_mode:
        foa_audio = generate_one(
            args.input_stereo,
            args.output_foa,
            model,
            flow,
            audio2spec,
            spec2audio,
            sampling_config,
            sample_rate,
            clip_duration,
            device,
            args.sampling_steps,
            sample_solver,
        )
        print(f"Wrote FOA WXYZ audio to {args.output_foa}")
        channels_dir = write_foa_channel_wavs(
            foa_audio,
            args.output_foa,
            sample_rate,
            channels_dir=args.output_channels_dir,
        )
        print(f"Wrote separate W/X/Y/Z channels to {channels_dir}")
        gt_path = Path(args.gt_foa) if args.gt_foa else infer_gt_foa_path(args.input_stereo)
        if gt_path is not None and gt_path.exists():
            gt_audio, gt_sr = load_foa_channel_first(gt_path, sample_rate)
            gt_channels_dir = args.gt_channels_dir or default_gt_channels_dir(args.output_foa)
            gt_channels_dir = write_foa_channel_wavs(
                gt_audio,
                gt_path,
                gt_sr,
                channels_dir=gt_channels_dir,
            )
            print(f"Wrote ground-truth W/X/Y/Z channels to {gt_channels_dir}")
            print_correlation_report(channel_correlations(args.output_foa, gt_path))
        else:
            print("没有找到 FOA ground truth，跳过相关性统计。")
        return

    input_dir = Path(args.input_stereo_dir)
    output_dir = Path(args.output_foa_dir)
    channels_root = Path(args.output_channels_dir) if args.output_channels_dir else output_dir.parent / f"{output_dir.name}_channels"
    gt_channels_root = Path(args.gt_channels_dir) if args.gt_channels_dir else output_dir.parent / f"{output_dir.name}_gt_channels"
    gt_dir = Path(args.gt_foa_dir) if args.gt_foa_dir else None
    if gt_dir is None and input_dir.name == "stereo":
        inferred_gt_dir = input_dir.parent / "foa"
        if inferred_gt_dir.is_dir():
            gt_dir = inferred_gt_dir

    input_paths = sorted(input_dir.glob("*.wav"))
    if args.max_samples > 0:
        input_paths = input_paths[:args.max_samples]
    if not input_paths:
        raise RuntimeError(f"No wav files found in {input_dir}.")

    output_dir.mkdir(parents=True, exist_ok=True)
    correlations = []
    wrote_gt_channels = False
    for input_path in tqdm(input_paths, desc="Generating FOA set"):
        output_path = output_dir / input_path.name
        if not output_path.exists() or args.overwrite:
            foa_audio = generate_one(
                input_path,
                output_path,
                model,
                flow,
                audio2spec,
                spec2audio,
                sampling_config,
                sample_rate,
                clip_duration,
                device,
                args.sampling_steps,
                sample_solver,
            )
        else:
            foa_audio, _ = sf.read(output_path, always_2d=True, dtype="float32")
            foa_audio = foa_audio.T
        write_foa_channel_set_wavs(foa_audio, output_path, sample_rate, channels_root)
        if gt_dir is not None:
            gt_path = gt_dir / input_path.name
            if gt_path.exists() and output_path.exists():
                gt_audio, gt_sr = load_foa_channel_first(gt_path, sample_rate)
                write_foa_channel_set_wavs(gt_audio, gt_path, gt_sr, gt_channels_root)
                wrote_gt_channels = True
                correlations.append(channel_correlations(output_path, gt_path))

    print(f"Wrote FOA WXYZ set to {output_dir}")
    print(f"Wrote separate W/X/Y/Z channel set to {channels_root}")
    if wrote_gt_channels:
        print(f"Wrote separate ground-truth W/X/Y/Z channel set to {gt_channels_root}")
    if correlations:
        print_correlation_report(correlations)
    else:
        print("没有找到 FOA ground truth，跳过相关性统计。")


if __name__ == "__main__":
    main()
