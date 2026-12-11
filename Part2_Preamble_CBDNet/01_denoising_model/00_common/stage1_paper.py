"""Frozen data, atomic checkpoints and validation for the formal stage-1 runs."""

import argparse
import csv
from hashlib import sha256
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from evaluate_stage1 import METHOD_SOURCE, paired_error
from stage1_data import SHARED, manifest_hash, read_windows, select_windows
from stage1_runtime import MIB, count_params


VERSION = 'v1_paper'
PROJECT = SHARED.parent


def paper_arguments(model_directory):
    parser = argparse.ArgumentParser(description='Start or resume the approved v1_paper experiment.')
    parser.add_argument('--log-dir', type=Path, required=True)
    parser.add_argument('--ablation', action='store_true', help='Run the approved ablation using the same paper configuration.')
    args = parser.parse_args()
    args.log_dir = args.log_dir.resolve()
    if not args.log_dir.is_relative_to(PROJECT / 'logs') or args.log_dir == PROJECT / 'logs':
        raise ValueError('Use a dedicated run directory inside 01_denoising_model/logs.')
    args.log_dir.mkdir(parents=True, exist_ok=True)
    config = json.loads((model_directory / 'configs/v1_paper.json').read_text(encoding='utf-8'))
    if config['version'] != VERSION:
        raise ValueError('Unexpected formal configuration version.')
    return args, config


def validate_recording_split():
    with (SHARED / 'split.csv').open(encoding='utf-8-sig', newline='') as file:
        assignments = list(csv.DictReader(file))
    recorded = {item['recording_id']: item['split'] for item in assignments}
    if len(recorded) != len(assignments) or len(recorded) != 61:
        raise ValueError('The frozen split must contain 61 unique recordings.')
    for split, expected in (('train', 34), ('val', 9), ('test', 18)):
        rows = select_windows(split)
        if len({row.recording_id for row in rows}) != expected or any(
            recorded.get(row.recording_id) != split for row in rows
        ):
            raise ValueError(f'Frozen {split} window assignments differ from split.csv.')


def array_hash(*arrays):
    digest = sha256()
    for array in arrays:
        digest.update(np.ascontiguousarray(array))
    return digest.hexdigest()


def training_data():
    validate_recording_split()
    rows = select_windows('train')
    noisy, clean = read_windows(rows)
    scale = float(np.quantile(np.concatenate((noisy, clean)), 0.999))
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError('The training amplitude scale must be positive and finite.')
    return noisy / scale, clean / scale, scale, array_hash(noisy, clean)


def validation_data():
    noisy, clean = read_windows(select_windows('val'))
    return (noisy, clean), array_hash(noisy, clean)


def identity(log_dir, model, phase, config, scale, **data_hashes):
    return {
        'version': VERSION, 'run_id': log_dir.name, 'model_id': model, 'phase': phase,
        'source_tag': METHOD_SOURCE[model], 'amplitude_scale': scale, 'manifest_sha256': manifest_hash(),
        'split_sha256': sha256((SHARED / 'split.csv').read_bytes()).hexdigest(),
        'config': config, **data_hashes,
    }


def reference_checkpoint_hash(path, metadata, model_id, input_fields):
    reference = torch.load(path, map_location='cpu', weights_only=True)['metadata']
    fields = ('version', 'phase', 'config', 'amplitude_scale', 'manifest_sha256', 'split_sha256', *input_fields)
    expected = {'model_id': model_id, 'source_tag': METHOD_SOURCE[model_id], **{key: metadata[key] for key in fields}}
    differences = [key for key, value in expected.items() if reference.get(key) != value]
    if differences:
        raise ValueError(f'Ablation input differs from {path.name}: {", ".join(differences)}.')
    return sha256(path.read_bytes()).hexdigest()


def atomic_json(path, payload):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    temporary.replace(path)


def atomic_checkpoint(path, payload):
    temporary = path.with_suffix(path.suffix + '.tmp')
    with temporary.open('wb') as file:
        torch.save(payload, file)
        file.flush()
        os.fsync(file.fileno())
    temporary.replace(path)


def resume_state(path, metadata, models, optimizers):
    if not path.exists():
        return {}
    saved = torch.load(path, map_location='cpu', weights_only=True)
    return restore_checkpoint(saved, path, metadata, models, optimizers)


def restore_checkpoint(saved, path, metadata, models, optimizers):
    if saved['metadata'] != metadata:
        raise ValueError(f'Resume identity mismatch for {path}. Check run directory, data and configuration.')
    for name, model in models.items():
        model.load_state_dict(saved['states'][name])
    for name, optimizer in optimizers.items():
        optimizer.load_state_dict(saved['optimizers'][name])
    torch.set_rng_state(saved['cpu_rng'])
    torch.cuda.set_rng_state(saved['cuda_rng'])
    return saved['progress']


def save_resume(path, metadata, models, optimizers, progress):
    atomic_checkpoint(path, {
        'metadata': metadata, 'states': {name: model.state_dict() for name, model in models.items()},
        'optimizers': {name: optimizer.state_dict() for name, optimizer in optimizers.items()},
        'cpu_rng': torch.get_rng_state(), 'cuda_rng': torch.cuda.get_rng_state(), 'progress': progress,
    })


@torch.inference_mode()
def validation_metrics(model, validation, scale, batch_size=8):
    model.eval()
    noisy, clean = validation
    estimate = []
    for batch in torch.from_numpy(noisy[:, None] / scale).split(batch_size):
        estimate.append(model(batch.cuda()).cpu())
    raw = torch.cat(estimate)[:, 0].numpy() * scale
    if not np.isfinite(raw).all():
        raise FloatingPointError('Validation predictions contain a non-finite amplitude.')
    negative_fraction = float(np.mean(raw < 0))
    np.maximum(raw, 0, out=raw)
    mae, rmse = paired_error(raw, clean)
    return {'mae': mae, 'rmse': rmse, 'negative_fraction_before_clip': negative_fraction}


def train_denoiser(model, optimizer, run_epoch, epochs, validation, metadata, hardware, best_path, log_dir, log_stem):
    last_path = best_path.with_stem(best_path.stem + '_last')
    models = {'model': model}
    optimizers = {'train': optimizer}
    state = resume_state(last_path, metadata, models, optimizers)
    history = state.get('history', [])
    best = state.get('best')
    if len(history) > epochs or (history and (best is None or history[-1]['epoch'] != len(history))):
        raise ValueError(f'Invalid epoch progress in {last_path}.')
    if not state:
        save_resume(last_path, metadata, models, optimizers, {'history': [], 'best': None})

    def save_best(best):
        atomic_checkpoint(best_path, {
            'metadata': metadata, 'states': {'model': best['weights']}, 'selection': best['record'],
        })

    def write_progress(status):
        report = {
            'status': status, 'model_id': metadata['model_id'], 'version': VERSION, 'run_id': metadata['run_id'],
            'epochs_completed': len(history), 'epochs_total': epochs, 'hardware': hardware,
            'best': best['record'] if best is not None else None, 'history': history,
            'params_count': count_params(model), 'last_checkpoint': str(last_path), 'best_checkpoint': str(best_path),
            'train_wall_s': sum(row['wall_s'] for row in history), 'amplitude_scale': metadata['amplitude_scale'],
        }
        atomic_json(log_dir / f'{log_stem}.json', report)

    if best is not None:
        save_best(best)
    write_progress('running')
    for epoch in range(len(history) + 1, epochs + 1):
        started = perf_counter()
        model.train()
        training = run_epoch(epoch)
        metrics = validation_metrics(model, validation, metadata['amplitude_scale'])
        record = {
            'epoch': epoch, 'train': training, 'val': metrics, 'wall_s': perf_counter() - started,
            'peak_mib': torch.cuda.max_memory_allocated() / MIB,
        }
        history.append(record)
        improved = best is None or metrics['mae'] < best['record']['val']['mae']
        if improved:
            best = {'record': record, 'weights': {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}}
        save_resume(last_path, metadata, models, optimizers, {'history': history, 'best': best})
        if improved:
            save_best(best)
        write_progress('running')
        print(json.dumps({'stage': log_stem, 'epoch': epoch, 'total': epochs, 'validation': metrics, 'best_epoch': best['record']['epoch'], 'wall_s': record['wall_s']}), flush=True)
    write_progress('completed')
