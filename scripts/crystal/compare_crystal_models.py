#!/usr/bin/env python

import argparse
import base64
import html
import io
from pathlib import Path

import numpy as np
from PIL import Image

from uvcgan2.config import Args
from uvcgan2.cgan import construct_model
from uvcgan2.consts import MERGE_NONE, SPLIT_VAL
from uvcgan2.data import construct_data_loaders
from uvcgan2.eval.funcs import tensor_to_image
from uvcgan2.torch.funcs import get_torch_device_smart, seed_everything


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL_A = ROOT / (
    'outdir/crystalSmall/crystalWGAN45h1canalNopretrain/'
    'model_m(uvcgan2)_d(basic)_g(vit-modnet)_WGAN-GP-uvcgan2_'
    '(False:10.0:10.0:0.0001:0.0001:bs4)'
)
DEFAULT_MODEL_B = ROOT / (
    'outdir/crystalSmall/crystalSmall_Fixv3_1canal/'
    'model_m(uvcgan2)_d(basic)_g(vit-modnet)_uvcgan2-bn_'
    '(True:10.0:0.01:5e-05:bs4)'
)


def parse_args():
    parser = argparse.ArgumentParser(
        description='Create an HTML inference comparison for two crystal models'
    )
    parser.add_argument('--model-a', type=Path, default=DEFAULT_MODEL_A)
    parser.add_argument('--model-b', type=Path, default=DEFAULT_MODEL_B)
    parser.add_argument(
        '--output',
        type=Path,
        default=ROOT / 'outdir/crystalSmall/comparison_crystal_models.html',
    )
    parser.add_argument('--split', default=SPLIT_VAL)
    parser.add_argument('--n-samples', type=int, default=8)
    parser.add_argument('--step', type=int, default=50)
    return parser.parse_args()


def available_epochs(model_dir):
    checkpoint_dir = model_dir / 'checkpoints'
    epochs = {
        int(path.name.split('_', 1)[0])
        for path in checkpoint_dir.glob('*_net_avg_gen_ab.pth')
    }
    if not epochs:
        raise FileNotFoundError(
            f'No averaged generator checkpoints found in {checkpoint_dir}'
        )
    return sorted(epochs)


def get_epoch_pairs(model_a, model_b, step):
    epochs_a = available_epochs(model_a)
    epochs_b = available_epochs(model_b)
    last_milestone = min(epochs_a[-1], epochs_b[-1])

    milestones = range(step, last_milestone + 1, step)
    return [
        (
            milestone,
            min(epochs_a, key=lambda epoch: (abs(epoch - milestone), epoch)),
            min(epochs_b, key=lambda epoch: (abs(epoch - milestone), epoch)),
        )
        for milestone in milestones
    ]


def get_source_samples(model_dir, split, n_samples):
    args = Args.load(str(model_dir))
    args.config.data.merge_type = MERGE_NONE
    data_loaders = construct_data_loaders(
        args.config.data, args.config.batch_size, split=split
    )
    loader = data_loaders[0]

    samples = []
    for batch in loader:
        for sample in batch:
            samples.append(sample.unsqueeze(0))
            if len(samples) == n_samples:
                return samples

    if not samples:
        raise RuntimeError(f'No images found in the {split!r} split')
    return samples


def image_data_uri(tensor):
    image = np.round(255 * tensor_to_image(tensor)).clip(0, 255).astype(np.uint8)
    buffer = io.BytesIO()
    Image.fromarray(image).save(buffer, format='PNG')
    encoded = base64.b64encode(buffer.getvalue()).decode('ascii')
    return f'data:image/png;base64,{encoded}'


def translate_samples(model_dir, epoch, samples):
    args = Args.load(str(model_dir))
    args.config.data.merge_type = MERGE_NONE
    model_args = dict(args.config.model_args)
    # This legacy setting controls training only and is absent from inference.
    model_args.pop('discriminator_steps', None)
    args.config.model_args = model_args

    model = construct_model(
        args.savedir, args.config, is_train=False,
        device=get_torch_device_smart()
    )
    seed_everything(args.config.seed)
    model.load(epoch)
    model.eval()

    outputs = []
    for sample in samples:
        model.set_input(sample, domain=0)
        model.forward_nograd()
        outputs.append(image_data_uri(model.images.fake_b[0]))
    return outputs


def create_report(model_a, model_b, split, samples, epoch_pairs):
    labels = ('Model A', 'Model B')
    rows = []

    for milestone, epoch_a, epoch_b in epoch_pairs:
        outputs_a = translate_samples(model_a, epoch_a, samples)
        outputs_b = translate_samples(model_b, epoch_b, samples)
        for index, sample in enumerate(samples, start=1):
            rows.append(
                f'<tr><th>{milestone} '
                f'<small>(A: {epoch_a}, B: {epoch_b})</small></th>'
                f'<td>{index}</td>'
                f'<td><img src="{image_data_uri(sample[0])}" alt="Input"></td>'
                f'<td><img src="{outputs_a[index - 1]}" '
                f'alt="{labels[0]} output"></td>'
                f'<td><img src="{outputs_b[index - 1]}" '
                f'alt="{labels[1]} output"></td></tr>'
            )

    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Crystal model inference comparison</title>
<style>
body {{ font: 14px sans-serif; margin: 2rem; }}
table {{ border-collapse: collapse; width: 100%; }}
th, td {{ border: 1px solid #ccc; padding: 0.5rem; text-align: center; }}
thead {{ position: sticky; top: 0; background: #fff; }}
img {{ image-rendering: pixelated; max-width: 240px; width: 100%; }}
small {{ display: block; font-weight: normal; }}
</style>
</head>
<body>
<h1>Crystal model inference comparison</h1>
<p>Input split: {html.escape(split)}. Both models translate real → synthetic.</p>
<p>Model A: {html.escape(str(model_a))}<br>
Model B: {html.escape(str(model_b))}</p>
<p>Milestones are every 50 epochs. Parentheses show the actual checkpoint
epochs used.</p>
<table>
<thead><tr><th>Milestone</th><th>Sample</th><th>Input</th>
<th>{labels[0]}</th><th>{labels[1]}</th></tr></thead>
<tbody>{''.join(rows)}</tbody>
</table>
</body>
</html>
"""


def main():
    args = parse_args()
    if args.n_samples < 1:
        raise ValueError('--n-samples must be positive')
    if args.step < 1:
        raise ValueError('--step must be positive')

    epoch_pairs = get_epoch_pairs(args.model_a, args.model_b, args.step)
    if not epoch_pairs:
        raise RuntimeError('The models have no comparable epoch milestones')

    samples = get_source_samples(args.model_a, args.split, args.n_samples)
    report = create_report(
        args.model_a, args.model_b, args.split, samples, epoch_pairs
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('w', encoding='utf-8') as output_file:
        output_file.write(report)
    print(f'Saved comparison to {args.output}')


if __name__ == '__main__':
    main()
