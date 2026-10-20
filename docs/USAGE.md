# Training, evaluation, and generation

[Back to README](../README.md) · [Setup](SETUP.md)

Run all commands from the repository root.

## Weights and generation

Download [the weights-v1 release](https://github.com/chorl0229/T2Mmamba/releases/tag/weights-v1) and follow the [download and checksum instructions](../weights/README.md). See the [model card](../MODEL_CARD.md) and [weight manifest](../weights/manifest.json). Extract the archive at the repository root to obtain:

```text
checkpoints/
  t2m/t2m_condunet1d/{opt.txt,meta/mean.npy,meta/std.npy,model/latest.tar}
  kit/kit_condunet1d/{opt.txt,meta/mean.npy,meta/std.npy,model/latest.tar}
```

Text-prompt generation requires the checkpoint, saved options, and normalization arrays above. It does not require downloading the raw training datasets or evaluator binaries.
The release checkpoints contain selected EMA inference weights under `encoder`, including the frozen CLIP state; no CLIP download is needed for inference.
They do not contain optimizer state and cannot resume the original optimizer trajectory.

```bash
python tools/verify_weights.py
python tools/validate_checkpoint.py --opt_path checkpoints/t2m/t2m_condunet1d/opt.txt --checkpoint checkpoints/t2m/t2m_condunet1d/model/latest.tar
python -m scripts.generate --opt_path checkpoints/t2m/t2m_condunet1d/opt.txt --text_prompt "A person walks forward and waves." --frames 196 --output_dir outputs/walk
```

Switch the option path to `checkpoints/kit/kit_condunet1d/opt.txt` for KIT-ML.
Generation saves normalized feature arrays `(frames, 263/251)` and joint coordinates `(frames, 22/21, 3)`.
HumanML3D uses 20 FPS; KIT-ML uses 12.5 FPS. Generation accepts 1–196 frames.

## Training

These commands use the optimizer settings saved alongside the corresponding checkpoints. Network depth is six Mamba blocks; the inherited `num_layers: 8` option is legacy metadata and is not the backbone depth.

```bash
# HumanML3D
accelerate launch -m scripts.train --dataset_name t2m --name t2m_retrain --model-ema --batch_size 64 --lr 0.0001 --weight_decay 0.015 --clip_grad_norm 0.8 --num_train_steps 300000 --decay_rate 0.95 --update_lr_steps 10000 --save_interval 10000
# KIT-ML
accelerate launch -m scripts.train --dataset_name kit --name kit_retrain --model-ema --batch_size 128 --lr 0.0002 --weight_decay 0.01 --clip_grad_norm 1 --num_train_steps 140000 --decay_rate 0.9 --update_lr_steps 5000
```

Training from scratch downloads CLIP ViT-B/32 when it is not cached.
Use a new experiment name to retain the staged release weights.

## Evaluation

```bash
python -m scripts.evaluation --opt_path checkpoints/t2m/t2m_condunet1d/opt.txt --gpu_id 0 --num_inference_steps 10 --no_fp16
python -m scripts.evaluation --opt_path checkpoints/kit/kit_condunet1d/opt.txt --gpu_id 0 --num_inference_steps 10 --diversity_times 100 --no_fp16
```

The evaluation entry point computes the standard text-motion matching metrics over 20 replications by default. GPU execution, dataset availability, and evaluator assets are required.

The training commands write new experiments (`t2m_retrain` and `kit_retrain`) so they do not overwrite inference exports. To evaluate a new run, point `--opt_path` to that run's saved `opt.txt`.
