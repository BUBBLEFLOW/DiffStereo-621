# DiffStereo: End-to-end Mono-to-Stereo Audio Generation with Diffusion Transformer
**DiffStereo** is an end-to-end diffusion transformer-based model for mono-to-stereo audio generation. Unlike traditional methods that require expert knowledge or explicit positional information to create stereo effects—limiting their scalability and generalization—DiffStereo explores this task without relying on any extra condition inputs. It directly synthesizes stereo audio from a mono waveform in an end-to-end fashion, requiring no human intervention or prior knowledge.

## DEMO 
🎧 Before you listen, put on your headphones and make sure they sit nicely on both ears.<br>
👉 When you're ready, navigate to ./demos and enjoy the experience!


## Training 

### Step 1: Build Environment

Create conda environment and install the dependencies:

```bash
conda create -n m2s python=3.9
conda activate m2s
pip install -r requirement.txt
```

### Step 2: Adjust training-realted parameters in the configuration file
```
./config/train.yaml
```

### Step 3: Start training
Use single GPU:
```bash
python train_spec.py --config_yaml /home/cxw/B2FOA/DiffStereo-main/config/train.yaml

```
Use multiple GPUs:
```bash
CUDA_VISIBLE_DEVICES="0,1" python -m torch.distributed.launch --nproc_per_node 2 --master_port=29602 train_spec_ddp.py
```

## Inference

Sample stereo audio using the trained model:

```bash
python sample.py --checkpoint ./checkpoints/latest.pt \
                      --output_gt_dir ./sample_results/gt \
                      --output_gt_mono_dir ./sample_results/gt_mono \
                      --output_gen_dir ./sample_results/gn \
                      --sample_rate 24000
```

## Stereo to FOA WXYZ

This branch also supports training a stereo-to-FOA model. Following "A Deep Learning Approach to the Prediction of Time-Frequency Spatial Parameters for Use in Stereo Upmixing", NIGENS audio is convolved with the 50-point Lebedev stereo/multi-channel IR dataset to synthesize paired stereo and FOA WXYZ wav files. The default generator uses the paper's `AB_Omni_40` stereo configuration and `Eigen_SPH` spherical harmonic IRs, then writes `train`/`val`/`test` splits.

Generate paired data:

```bash
python tools/generate_stereo_foa_dataset.py \
  --rir_root "/home/cxw/B2FOA/Dataset of stereo and multi-channel IRs/All_SIRs_50_Lebedev" \
  --nigens_root /home/cxw/B2FOA/NIGENS \
  --output_root /home/cxw/B2FOA/DiffStereo-main/data/stereo_foa \
  --num_samples 6000 \
  --clip_duration 7.0
```

Train with single GPU:

```bash
python train_spec.py --config_yaml config/train_stereo_foa.yaml
```

Train with multiple GPUs:

```bash
CUDA_VISIBLE_DEVICES="0,1" python -m torch.distributed.launch \
  --nproc_per_node 2 \
  --master_port=29602 \
  train_spec_ddp.py \
  --config_yaml config/train_stereo_foa.yaml
```

Training automatically resumes from `checkpoint_dir/latest.pt`.
The best epoch by training loss is also saved to `checkpoint_dir/best.pt`; use it for FOA sampling.
With `target_mode: "full_foa"`, the model predicts all WXYZ channels, so use an 8-channel checkpoint directory.

Generate FOA from stereo:

```bash
python sample_foa.py \
  --config_yaml config/train_stereo_foa.yaml \
  --checkpoint checkpoints_stereo_foa_wxyz_lebedev_nigens/best.pt \
  --input_stereo data/stereo_foa/train/stereo/sample_000000.wav \
  --gt_foa data/stereo_foa/train/foa/sample_000000.wav \
  --output_foa sample_results/foa/sample_000000.wav \
  --output_channels_dir sample_results/foa/sample_000000_channels \
  --gt_channels_dir sample_results/foa/sample_000000_gt_channels \
  --sampling_steps 200
```

Generate FOA for the full stereo set:

```bash
python sample_foa.py \
  --config_yaml config/train_stereo_foa.yaml \
  --checkpoint checkpoints_stereo_foa_wxyz_condfusion/best.pt \
  --input_stereo_dir data/stereo_foa/test/stereo \
  --gt_foa_dir data/stereo_foa/test/foa \
  --output_foa_dir sample_results/foa_full \
  --output_channels_dir sample_results/foa_full_channels \
  --gt_channels_dir sample_results/foa_full_gt_channels \
  --sampling_steps 200
```

Evaluate Diff-SAGe-style objective metrics (DoA error, FD, FAD, KL) on the generated FOA set. The default `audioldm` backend follows the paper more closely: FD/KL use AudioLDM/PANNs CNN14 features and logits, FAD uses VGGish, and the W channel is temporarily downsampled to 16 kHz for the metric models.

One-time setup for the official metric backend:

```bash
pip install torchlibrosa librosa resampy torchaudio scikit-image
python -m pip install --no-deps https://github.com/haoheliu/audioldm_eval/archive/refs/heads/main.zip
```

If `tools/audioldm_eval-main` is present, the script uses that local copy of AudioLDM Eval automatically.

```bash
python tools/evaluate_diff_sage_metrics.py \
  --gen_channel_root sample_results/foa_full_channels \
  --ref_channel_root sample_results/foa_full_gt_channels \
  --doa_reference ref_foa \
  --metric_backend audioldm \
  --device cuda \
  --details_csv tmp/metrics_details_audioldm.csv \
  --output_json tmp/metrics_summary_audioldm.json
```

The metric script reads `data.sample_rate` and `data.clip_duration` from `config/train_stereo_foa.yaml` by default, so the evaluation keeps this project's 24 kHz / 7 s setting before the W-channel metric audio is downsampled to 16 kHz. The command above runs the metric models on GPU with `--device cuda`. It also prints W/X/Y/Z waveform correlations using `test_correlation_max_lag` and `test_correlation_lag_stride` from the config.

If your generated and reference FOA files are saved as 4-channel WXYZ wavs instead of separate W/X/Y/Z folders, use:

```bash
python tools/evaluate_diff_sage_metrics.py \
  --gen_foa_dir sample_results/foa_full \
  --ref_foa_dir data/stereo_foa/test/foa \
  --doa_reference ref_foa \
  --metric_backend audioldm \
  --device cuda \
  --details_csv tmp/metrics_details_audioldm.csv \
  --output_json tmp/metrics_summary_audioldm.json
```


## To-Do
Further experienment:
- **VAE Integration**: Integrate a VAE to utilize latent representations for improving generation diversity and audio quality.


## External links
[1] DiT: https://github.com/facebookresearch/DiT
