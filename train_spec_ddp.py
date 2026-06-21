import os
import argparse
import math
import torch
import yaml
from torch.utils.data import DataLoader, DistributedSampler
from tqdm import tqdm
from diffusion import create_flow_matching
from models import DiT
from datasets import get_dataset
from tools.data_processing import data_processing, match_time_frequency_size
from tools.foa_losses import (
    compute_xyz_aux_losses,
    expand_foa_channel_loss_weights,
    expand_foa_channel_scales,
)
from tools.foa_residual import stereo_to_foa_base_spec
from tools.foa_metrics import (
    FOA_CHANNELS,
    channel_names_for_target,
    correlation_from_stats,
    create_correlation_stats,
    format_correlation_report,
    update_correlation_stats,
)
from tools.transforms_audio.audio2spec import AudioToSpec
from tools.transforms_audio.spec2audio import SpecToAudio
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter  # TensorBoard
# use DDP
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP


local_rank = int(os.getenv('LOCAL_RANK', -1))


def save_checkpoint_atomic(checkpoint, checkpoint_path):
    tmp_path = f"{checkpoint_path}.tmp"
    torch.save(checkpoint, tmp_path)
    os.replace(tmp_path, checkpoint_path)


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


def create_lr_scheduler(optimizer, config):
    scheduler_cfg = config.get('lr_scheduler', {})
    scheduler_type = scheduler_cfg.get('type', 'none')

    if scheduler_type == 'none':
        return None
    if scheduler_type == 'plateau':
        return optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode='min',
            factor=scheduler_cfg.get('factor', 0.5),
            patience=scheduler_cfg.get('patience', 10),
            threshold=scheduler_cfg.get('threshold', 1e-4),
            min_lr=scheduler_cfg.get('min_lr', 1e-6),
            verbose=True,
        )
    if scheduler_type == 'cosine':
        return optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=scheduler_cfg.get('t_max', config['num_epochs']),
            eta_min=scheduler_cfg.get('min_lr', 1e-6),
        )

    raise ValueError(f"Unsupported lr_scheduler type: {scheduler_type}")


def maybe_reset_lr_on_resume(optimizer, config):
    if not config.get('reset_lr_on_resume', False):
        return False

    for param_group in optimizer.param_groups:
        param_group['lr'] = config['lr']
    return True


def format_optimizer_lrs(optimizer):
    return ", ".join(f"{group['lr']:.8g}" for group in optimizer.param_groups)


def reconstruct_x0_from_flow(loss_dict, flow, x):
    t_view = flow._extract_time(loss_dict["t_cont"], x)
    return loss_dict["x_t"] + (1.0 - t_view) * loss_dict["model_output"]


def create_test_correlation_loader(config):
    eval_cfg = dict(config["data"])
    if eval_cfg.get("name") != "StereoFOA":
        return None

    eval_cfg["split"] = config.get("test_correlation_split", "test")
    eval_cfg["random_crop"] = False
    sample_count = config.get("test_correlation_samples", 5)
    try:
        dataset = get_dataset(cfg=eval_cfg)
    except Exception as exc:
        print(f"Warning: test waveform correlation is disabled: {exc}")
        return None

    batch_size = min(sample_count, len(dataset))
    if batch_size <= 0:
        print("Warning: test waveform correlation is disabled: empty test dataset.")
        return None
    return DataLoader(dataset, batch_size=batch_size, shuffle=False)


def _waveform_correlations_at_lag(pred_audio, target_audio, lag):
    length = min(pred_audio.shape[-1], target_audio.shape[-1])
    pred = pred_audio[..., :length].to(torch.float64)
    target = target_audio[..., :length].to(torch.float64)
    if lag > 0:
        pred = pred[..., lag:]
        target = target[..., :-lag]
    elif lag < 0:
        lag = -lag
        pred = pred[..., :-lag]
        target = target[..., lag:]

    pred = pred - pred.mean(dim=-1, keepdim=True)
    target = target - target.mean(dim=-1, keepdim=True)
    numerator = (pred * target).sum(dim=-1)
    denominator = torch.sqrt((pred * pred).sum(dim=-1) * (target * target).sum(dim=-1))
    return torch.where(
        denominator > 0,
        numerator / denominator.clamp_min(1e-12),
        torch.full_like(numerator, float("nan")),
    )


def waveform_channel_correlations(pred_audio, target_audio, max_lag=0, lag_stride=1):
    max_lag = int(max_lag or 0)
    lag_stride = max(1, int(lag_stride or 1))
    if max_lag <= 0:
        return _waveform_correlations_at_lag(pred_audio, target_audio, 0)

    correlations = []
    for lag in range(-max_lag, max_lag + 1, lag_stride):
        correlations.append(_waveform_correlations_at_lag(pred_audio, target_audio, lag))
    stacked = torch.stack(correlations, dim=0)
    finite = torch.isfinite(stacked)
    values = torch.where(finite, stacked, torch.full_like(stacked, float("-inf")))
    best = values.max(dim=0).values
    return torch.where(torch.isfinite(best), best, torch.full_like(best, float("nan")))


def format_test_waveform_correlation_report(correlations, paths, channel_names, max_lag=0):
    if max_lag and max_lag > 0:
        title = f"Test waveform WXYZ lag-tolerant correlation +/-{max_lag} samples"
    else:
        title = "Test waveform WXYZ correlation"
    lines = [f"{title} ({len(correlations)} samples):"]
    for index, values in enumerate(correlations):
        path = paths[index] if index < len(paths) else f"sample_{index}"
        sample_name = os.path.basename(path)
        pairs = " ".join(
            f"{name}={float(value):.3f}" for name, value in zip(channel_names, values)
        )
        lines.append(f"  {index + 1}. {sample_name}: {pairs}")

    finite = torch.isfinite(correlations)
    if finite.any():
        means = []
        for channel_index, name in enumerate(channel_names):
            channel_values = correlations[:, channel_index]
            channel_values = channel_values[torch.isfinite(channel_values)]
            if channel_values.numel() == 0:
                means.append(f"{name}=nan")
            else:
                means.append(f"{name}={float(channel_values.mean()):.3f}")
        lines.append(f"  Mean: {' '.join(means)}")
    return "\n".join(lines)


@torch.no_grad()
def evaluate_test_waveform_correlations(
    model,
    flow,
    test_loader,
    audio_to_spec,
    spec_to_audio,
    config,
    device,
    spec_size,
    spec_scale,
    target_mode,
    foa_channel_scales,
    residual_learning,
    stereo_decode_angle_deg,
):
    if test_loader is None:
        return None, None

    was_training = model.training
    model.eval()
    data = next(iter(test_loader))
    stereo = data["stereo"].to(device)
    target_audio = data["foa"].to(device)
    sample_count = min(config.get("test_correlation_samples", 5), stereo.shape[0])
    stereo = stereo[:sample_count]
    target_audio = target_audio[:sample_count]

    fixed_w_audio = None
    if target_mode == "foa_xyz":
        fixed_w_audio = (stereo[:, 0:1, :] + stereo[:, 1:2, :]) / math.sqrt(2.0)

    base_spec = None
    if residual_learning:
        base_spec = stereo_to_foa_base_spec(
            stereo,
            audio_to_spec,
            device,
            target_mode=target_mode,
            angle_deg=stereo_decode_angle_deg,
        )
        base_spec = match_time_frequency_size(base_spec, spec_size)

    cond_spec = match_time_frequency_size(audio_to_spec(stereo.clone(), device), spec_size)
    cond_spec = cond_spec * spec_scale
    generated_spec = flow.p_sample_loop(
        model,
        (stereo.shape[0], config["in_channels"], spec_size[0], spec_size[1]),
        clip_denoised=False,
        model_kwargs=dict(y=cond_spec),
        progress=False,
        device=device,
        sampling_steps=config.get("test_correlation_sampling_steps", flow.sampling_steps),
        solver=config.get("sample_solver", "euler"),
    )

    generated_spec = generated_spec / spec_scale
    if foa_channel_scales is not None:
        generated_spec = generated_spec / foa_channel_scales.view(1, -1, 1, 1)
    if residual_learning:
        residual_clip = config.get("sample_residual_clip")
        if residual_clip is not None:
            generated_spec = generated_spec.clamp(-residual_clip, residual_clip)
        generated_spec = base_spec + generated_spec
    spec_clip = config.get("sample_spec_clip")
    if spec_clip is not None:
        generated_spec = generated_spec.clamp(-spec_clip, spec_clip)
    if target_mode == "foa_xyz":
        w_spec = match_time_frequency_size(audio_to_spec(fixed_w_audio, device), spec_size)
        generated_spec = torch.cat([w_spec, generated_spec], dim=1)
    elif target_mode != "full_foa":
        raise ValueError(f"Unsupported target_mode: {target_mode}")

    pred_audio = spec_to_audio(generated_spec, device, normalize=False)
    correlations = waveform_channel_correlations(
        pred_audio,
        target_audio,
        max_lag=config.get("test_correlation_max_lag", 0),
        lag_stride=config.get("test_correlation_lag_stride", 1),
    ).detach().cpu()
    paths = list(data.get("path", []))[:sample_count]

    if was_training:
        model.train()
    return correlations, paths


def best_metric_config(config):
    keys = [
        'target_mode',
        'spec_scale',
        'foa_channel_loss_weights',
        'foa_channel_scales',
        'stereo_consistency_weight',
        'xyz_waveform_l1_weight',
        'xyz_mrstft_weight',
        'xyz_aux_spec_clip',
        'xyz_aux_time_shift_max_lag',
        'xyz_aux_time_shift_stride',
        'xyz_mrstft_resolutions',
        'residual_learning',
    ]
    return {key: config.get(key) for key in keys}


def format_metric_config_diff(checkpoint_config, current_config):
    lines = []
    keys = sorted(set(checkpoint_config) | set(current_config))
    for key in keys:
        checkpoint_value = checkpoint_config.get(key)
        current_value = current_config.get(key)
        if checkpoint_value != current_value:
            lines.append(
                f"  {key}: checkpoint={checkpoint_value!r}, config={current_value!r}"
            )
    return "\n".join(lines)


def validate_resume_metric_config(checkpoint, current_metric_config, checkpoint_path, config):
    checkpoint_metric_config = checkpoint.get('best_metric_config')
    if checkpoint_metric_config is None:
        if dist.get_rank() == 0:
            print(
                "Warning: checkpoint has no best_metric_config metadata; "
                "resuming may be unsafe if target scaling or losses changed."
            )
        return

    if checkpoint_metric_config == current_metric_config:
        return

    diff = format_metric_config_diff(checkpoint_metric_config, current_metric_config)
    if config.get('allow_resume_config_mismatch', False):
        if dist.get_rank() == 0:
            print(
                "Warning: resuming despite checkpoint/config training-target mismatch:\n"
                f"{diff}"
            )
        return

    raise RuntimeError(
        f"Refusing to resume from {checkpoint_path} because the checkpoint was "
        "trained with a different target/loss configuration:\n"
        f"{diff}\n"
        "Use a new checkpoint_dir, remove latest.pt, or set "
        "allow_resume_config_mismatch: true if you really want to continue."
    )


parser = argparse.ArgumentParser()
parser.add_argument('--config_yaml', default="/home/suqi/Mono2Stereo/config/train.yaml", type=str, required=True)
parser.add_argument('--local-rank', type=int, default=0, help='Local rank for distributed training')
args = parser.parse_args()

# Load hyperparameters from YAML file
config_yaml = args.config_yaml
with open(config_yaml, 'r') as file:
    config = yaml.safe_load(file)


# DDP: Create TensorBoard writer (only for rank 0)
if local_rank == 0:
    writer = SummaryWriter()


# DDP: backend initialization
torch.cuda.set_device(local_rank)
dist.init_process_group(backend='nccl')


# Dataset & DataLoader
train_dataset = get_dataset(cfg=config["data"])  # E.g., MUSDB18HQ dataset
train_sampler = DistributedSampler(train_dataset)
dataloader = DataLoader(train_dataset, batch_size=config['batch_size'], sampler=train_sampler)
test_correlation_loader = (
    create_test_correlation_loader(config) if dist.get_rank() == 0 else None
)

# Model and optimizer
device = torch.device("cuda", local_rank)
model = DiT(
    input_size=tuple(config['input_size']),
    patch_size=config['patch_size'],
    in_channels=config['in_channels'], 
    hidden_size=config['hidden_size'],
    depth=config['depth'],
    num_heads=config['num_heads'],
    learn_sigma=False,
    cond_channels=config.get('cond_channels', 2),
    cond_fusion=config.get('cond_fusion', 'adaln'),
)
model.to(device)

model = DDP(model, device_ids=[local_rank], output_device=local_rank)

# Create Flow Matching objective
flow = create_flow_matching()

# Optimizer
optimizer = optim.AdamW(model.parameters(), lr=config['lr'])
scheduler = create_lr_scheduler(optimizer, config)

# Create directory to save model checkpoints
os.makedirs(config['checkpoint_dir'], exist_ok=True)
latest_checkpoint_path = os.path.join(config['checkpoint_dir'], "latest.pt")
best_checkpoint_path = os.path.join(config['checkpoint_dir'], "best.pt")
best_loss = math.inf
current_best_metric_config = best_metric_config(config)

# Resume training automatically if latest checkpoint exists.
start_epoch = 0
if os.path.exists(latest_checkpoint_path):
    checkpoint = torch.load(latest_checkpoint_path, map_location=device)
    validate_resume_metric_config(
        checkpoint,
        current_best_metric_config,
        latest_checkpoint_path,
        config,
    )
    try:
        model.module.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        if scheduler is not None and 'scheduler_state_dict' in checkpoint:
            scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
    except RuntimeError as exc:
        raise RuntimeError(
            f"Failed to resume from {latest_checkpoint_path}. "
            "The checkpoint architecture may not match this config. "
            "Use a different checkpoint_dir for stereo-to-FOA training."
        ) from exc
    lr_was_reset = maybe_reset_lr_on_resume(optimizer, config)
    start_epoch = checkpoint.get('epoch', 0)
    if checkpoint.get('best_metric_config') == current_best_metric_config:
        best_loss = checkpoint.get('best_loss', math.inf)
    if dist.get_rank() == 0:
        print(f"Resumed from {latest_checkpoint_path} at epoch {start_epoch}")
        if math.isfinite(best_loss):
            print(f"Best loss so far: {best_loss:.6f}")
        elif 'best_loss' in checkpoint:
            print("Best loss reset because the best-metric config changed.")
        if lr_was_reset:
            print(f"Optimizer lr reset to config lr={config['lr']}")
        else:
            print(f"Optimizer lr restored from checkpoint: {format_optimizer_lrs(optimizer)}")
else:
    if dist.get_rank() == 0:
        print("No latest checkpoint found. Start training from scratch.")

# Training Loop
num_epochs=config['num_epochs']
sample_interval=config['sample_interval']
spec_scale = config.get('spec_scale', 1.0)
target_mode = config.get('target_mode', 'full_foa')
stereo_consistency_weight = config.get('stereo_consistency_weight', 0.0)
stereo_decode_angle_deg = config.get('stereo_decode_angle_deg', 30.0)
xyz_waveform_l1_weight = config.get('xyz_waveform_l1_weight', 0.0)
xyz_mrstft_weight = config.get('xyz_mrstft_weight', 0.0)
xyz_aux_spec_clip = config.get('xyz_aux_spec_clip', config.get('sample_spec_clip'))
xyz_aux_time_shift_max_lag = config.get('xyz_aux_time_shift_max_lag', 0)
xyz_aux_time_shift_stride = config.get('xyz_aux_time_shift_stride', 1)
aux_channel_mode = config.get('aux_channel_mode', 'xyz')
xyz_mrstft_resolutions = config.get('xyz_mrstft_resolutions', [])
residual_learning = config.get('residual_learning', False)
spec_size = tuple(config['input_size'])
channel_names = channel_names_for_target(target_mode)
flow_channel_loss_weights = expand_foa_channel_loss_weights(
    config.get('foa_channel_loss_weights'),
    target_mode,
    config['in_channels'],
    device,
    torch.float32,
)
foa_channel_scales = expand_foa_channel_scales(
    config.get('foa_channel_scales'),
    target_mode,
    config['in_channels'],
    device,
    torch.float32,
)
if dist.get_rank() == 0:
    print(f"Using spec_scale={spec_scale}")
    print(f"Using target_mode={target_mode}")
    print(f"Using stereo_consistency_weight={stereo_consistency_weight}")
    print(f"Using xyz_waveform_l1_weight={xyz_waveform_l1_weight}")
    print(f"Using xyz_mrstft_weight={xyz_mrstft_weight}")
    print(f"Using xyz_aux_time_shift_max_lag={xyz_aux_time_shift_max_lag}")
    print(f"Using test_correlation_max_lag={config.get('test_correlation_max_lag', 0)}")
    print(f"Using aux_channel_mode={aux_channel_mode}")
    print(f"Using sample_solver={config.get('sample_solver', 'euler')}")
    print(f"Using residual_learning={residual_learning}")
    if flow_channel_loss_weights is not None:
        print(
            "Using normalized spec channel loss weights="
            f"{flow_channel_loss_weights.detach().cpu().tolist()}"
        )
    if foa_channel_scales is not None:
        print(
            "Using FOA spec channel scales="
            f"{foa_channel_scales.detach().cpu().tolist()}"
        )
def train_model(model, dataloader, optimizer, flow, num_epochs, sample_interval, start_epoch):
    global best_loss

    audio_to_spec = AudioToSpec().to(device)
    spec_to_audio = SpecToAudio().to(device)
    model.train()
    for epoch in range(start_epoch, num_epochs):
        total_loss = 0.0
        total_flow_loss = 0.0
        total_consistency_loss = 0.0
        total_xyz_waveform_l1_loss = 0.0
        total_xyz_mrstft_loss = 0.0
        total_xyz_aux_loss = 0.0
        corr_stats = create_correlation_stats(len(channel_names), device)
        dataloader.sampler.set_epoch(epoch) # DDP: Set epoch for DistributedSampler
        for step, data in enumerate(tqdm(dataloader, desc=f"Epoch {epoch + 1}/{num_epochs}")):
            fixed_w_audio = None
            if stereo_consistency_weight > 0 and target_mode == "foa_xyz":
                stereo_audio = data["stereo"].to(device)
                fixed_w_audio = (
                    stereo_audio[:, 0:1, :] + stereo_audio[:, 1:2, :]
                ) / math.sqrt(2.0)

            # Preprocess input and condition
            x, cond_tf = data_processing(
                data=data,
                preprocess_func=audio_to_spec,
                device=device,
                target_mode=target_mode,
            ) # x, cond_tf: (b, c, t, f)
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
            
            # Sample t
            t = torch.randint(0, flow.num_timesteps, (model_target.shape[0],), device=device)
            model_kwargs = dict(y=cond_tf)
            loss_dict = flow.training_losses(
                model,
                model_target,
                t,
                model_kwargs,
                channel_weights=flow_channel_loss_weights,
            )
            flow_loss = loss_dict["loss"].mean()
            consistency_loss = torch.zeros((), device=device)
            xyz_waveform_l1_loss = torch.zeros((), device=device)
            xyz_mrstft_loss = torch.zeros((), device=device)
            pred_x0 = None

            with torch.no_grad():
                metric_pred_x0 = reconstruct_x0_from_flow(loss_dict, flow, model_target)
                if residual_learning:
                    metric_pred_x0 = metric_pred_x0 + base_spec
                update_correlation_stats(corr_stats, metric_pred_x0, x)

            if xyz_waveform_l1_weight > 0 or xyz_mrstft_weight > 0 or stereo_consistency_weight > 0:
                pred_x0 = reconstruct_x0_from_flow(loss_dict, flow, model_target)
                if residual_learning:
                    pred_x0 = pred_x0 + base_spec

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
                    aux_channel_mode=aux_channel_mode,
                    mrstft_resolutions=xyz_mrstft_resolutions,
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

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            total_flow_loss += flow_loss.item()
            total_consistency_loss += consistency_loss.item()
            total_xyz_waveform_l1_loss += xyz_waveform_l1_loss.item()
            total_xyz_mrstft_loss += xyz_mrstft_loss.item()
            total_xyz_aux_loss += xyz_aux_loss.item()

        metrics = torch.tensor(
            [
                total_loss,
                total_flow_loss,
                total_consistency_loss,
                total_xyz_waveform_l1_loss,
                total_xyz_mrstft_loss,
                total_xyz_aux_loss,
            ],
            device=device,
            dtype=torch.float64,
        )
        dist.all_reduce(metrics, op=dist.ReduceOp.SUM)
        for value in corr_stats.values():
            dist.all_reduce(value, op=dist.ReduceOp.SUM)
        denom = len(dataloader) * dist.get_world_size()
        avg_loss = (metrics[0] / denom).item()
        avg_flow_loss = (metrics[1] / denom).item()
        avg_consistency_loss = (metrics[2] / denom).item()
        avg_xyz_waveform_l1_loss = (metrics[3] / denom).item()
        avg_xyz_mrstft_loss = (metrics[4] / denom).item()
        avg_xyz_aux_loss = (metrics[5] / denom).item()

        if scheduler is not None:
            if isinstance(scheduler, optim.lr_scheduler.ReduceLROnPlateau):
                scheduler.step(avg_loss)
            else:
                scheduler.step()

        # Only log and save checkpoints for rank 0
        if dist.get_rank() == 0:
            print(f"Epoch {epoch + 1}/{num_epochs}: Average Loss: {avg_loss:.4f}")
            current_lr = optimizer.param_groups[0]['lr']
            print(f"Current lr: {current_lr:.8f}")
            print(
                "XYZ aux losses: "
                f"waveform_l1={avg_xyz_waveform_l1_loss:.6f}, "
                f"mrstft={avg_xyz_mrstft_loss:.6f}, "
                f"weighted={avg_xyz_aux_loss:.6f}"
            )
            correlations = correlation_from_stats(corr_stats).detach().cpu()
            print(format_correlation_report(correlations, channel_names))
            test_waveform_correlations, test_paths = evaluate_test_waveform_correlations(
                model=model.module,
                flow=flow,
                test_loader=test_correlation_loader,
                audio_to_spec=audio_to_spec,
                spec_to_audio=spec_to_audio,
                config=config,
                device=device,
                spec_size=spec_size,
                spec_scale=spec_scale,
                target_mode=target_mode,
                foa_channel_scales=foa_channel_scales,
                residual_learning=residual_learning,
                stereo_decode_angle_deg=stereo_decode_angle_deg,
            )
            if test_waveform_correlations is not None:
                print(
                    format_test_waveform_correlation_report(
                        test_waveform_correlations,
                        test_paths,
                        FOA_CHANNELS,
                        max_lag=config.get("test_correlation_max_lag", 0),
                    )
                )
            writer.add_scalar('Loss/epoch', avg_loss, epoch + 1)
            writer.add_scalar('Loss/flow_epoch', avg_flow_loss, epoch + 1)
            writer.add_scalar('Loss/stereo_consistency_epoch', avg_consistency_loss, epoch + 1)
            writer.add_scalar('Loss/xyz_waveform_l1_epoch', avg_xyz_waveform_l1_loss, epoch + 1)
            writer.add_scalar('Loss/xyz_mrstft_epoch', avg_xyz_mrstft_loss, epoch + 1)
            writer.add_scalar('Loss/xyz_aux_epoch', avg_xyz_aux_loss, epoch + 1)
            writer.add_scalar('LR/epoch', current_lr, epoch + 1)
            for name, value in zip(channel_names, correlations):
                writer.add_scalar(f'Corr/{name}', float(value), epoch + 1)
            if test_waveform_correlations is not None:
                for channel_index, name in enumerate(FOA_CHANNELS):
                    channel_values = test_waveform_correlations[:, channel_index]
                    channel_values = channel_values[torch.isfinite(channel_values)]
                    if channel_values.numel() > 0:
                        writer.add_scalar(
                            f'TestWaveCorr/{name}',
                            float(channel_values.mean()),
                            epoch + 1,
                        )

            is_best = avg_loss < best_loss
            if is_best:
                best_loss = avg_loss

            checkpoint = {
                'epoch': epoch + 1,
                'loss': avg_loss,
                'best_loss': best_loss,
                'best_metric': 'Loss/epoch',
                'best_metric_config': current_best_metric_config,
                'model_state_dict': model.module.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict() if scheduler is not None else None,
            }
            save_checkpoint_atomic(checkpoint, latest_checkpoint_path)
            print(f"Latest checkpoint saved at {latest_checkpoint_path}")
            if is_best:
                save_checkpoint_atomic(checkpoint, best_checkpoint_path)
                print(f"Best checkpoint saved at {best_checkpoint_path} with loss {best_loss:.6f}")

            if (epoch + 1) % sample_interval == 0:
                checkpoint_path = f"{config['checkpoint_dir']}/model_epoch_{epoch + 1}.pt"
                save_checkpoint_atomic(checkpoint, checkpoint_path)
                print(f"Model checkpoint saved at epoch {epoch + 1}")
        dist.barrier()
        

# Start training
train_model(
    model,
    dataloader,
    optimizer,
    flow,
    num_epochs=config['num_epochs'],
    sample_interval=config['sample_interval'],
    start_epoch=start_epoch,
)

# Close TensorBoard writer
if dist.get_rank() == 0:
    writer.close()

# Clean up the process group
dist.destroy_process_group()
    

################
# CUDA_VISIBLE_DEVICES="6,7" python -m torch.distributed.launch --nproc_per_node 2 --master_port=29602 train_spec_ddp.py 
