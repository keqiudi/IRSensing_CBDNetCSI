"""Shared CUDA timings, validation and artifacts for the approved debug runs."""

import argparse
import gc
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.io import savemat
import torch

from evaluate_stage1 import SOURCE_PAPER, paired_error
from stage1_data import DEBUG_RECORDINGS, manifest_hash, mat_index


MIB = 1024**2


def debug_arguments(model_directory):
    parser = argparse.ArgumentParser(description='Run the approved v0_debug configuration on CUDA.')
    parser.add_argument('--log-dir', type=Path, required=True)
    args = parser.parse_args()
    args.log_dir.mkdir(parents=True, exist_ok=True)
    config = json.loads((model_directory / 'configs/v0_debug.json').read_text(encoding='utf-8'))
    if config['version'] != 'v0_debug':
        raise ValueError('This training entry point is limited to v0_debug.')
    return args, config


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + '\n', encoding='utf-8')


def start_cuda(seed):
    if not torch.cuda.is_available():
        raise RuntimeError(f'PyTorch {torch.__version__} did not initialize CUDA.')
    torch.manual_seed(seed)
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.cuda.get_device_properties(0)
    torch.empty(1, device='cuda').fill_(1).cpu()
    return {
        'gpu': device.name, 'capability': [device.major, device.minor],
        'total_mib': device.total_memory / MIB, 'torch': str(torch.__version__),
        'cuda_runtime': torch.version.cuda, 'cudnn': torch.backends.cudnn.version(),
        'compiled_arches': torch.cuda.get_arch_list(), 'free_mib': torch.cuda.mem_get_info()[0] / MIB,
    }


def count_params(model):
    return sum(parameter.numel() for parameter in model.parameters())


def timed(operation):
    torch.cuda.synchronize()
    started = perf_counter()
    result = operation()
    torch.cuda.synchronize()
    return result, perf_counter() - started


def timing_summary(seconds):
    values = np.asarray(seconds, dtype=np.float64)
    return {
        'updates': len(values), 'total_s': float(values.sum()), 'mean_s': float(values.mean()),
        'p10_s': float(np.quantile(values, 0.10)), 'median_s': float(np.median(values)),
        'p90_s': float(np.quantile(values, 0.90)),
    }


def profile_batches(batches, make_steps, seed, update_weights, min_headroom_mib):
    trials = []
    for batch in batches:
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        free_before = torch.cuda.mem_get_info()[0] / MIB
        trial = {'batch': batch, 'free_before_mib': free_before}
        steps = None
        operation = None
        try:
            torch.manual_seed(seed)
            steps = make_steps(batch)
            phases = {}
            for phase, operation in steps.items():
                for _ in range(2):
                    operation()
                phases[phase] = timing_summary([timed(operation)[1] for _ in range(3)])
            reserved = torch.cuda.max_memory_reserved() / MIB
            free_after = torch.cuda.mem_get_info()[0] / MIB
            headroom = min(free_after, free_before - reserved)
            seconds = sum(phases[phase]['mean_s'] * weight for phase, weight in update_weights.items())
            trial.update(
                status='ok', timing=phases, peak_mib=torch.cuda.max_memory_allocated() / MIB,
                peak_reserved_mib=reserved, headroom_mib=headroom,
                safe=headroom >= min_headroom_mib, weighted_s_per_sample=seconds / batch,
            )
        except torch.cuda.OutOfMemoryError:
            trial.update(status='out_of_memory', safe=False)
        finally:
            steps = None
            operation = None
        trials.append(trial)
        print(json.dumps({'batch_trial': trial}), flush=True)
    gc.collect()
    torch.cuda.empty_cache()
    valid = [trial for trial in trials if trial['safe']]
    chosen = min(valid, key=lambda trial: trial['weighted_s_per_sample'])['batch'] if valid else None
    torch.manual_seed(seed)
    return chosen, trials


@torch.inference_mode()
def predict(model, noisy, scale):
    model.eval()
    started = perf_counter()
    tensors = torch.from_numpy(noisy[:, None] / scale).to('cuda')
    for _ in range(3):
        model(tensors[:1])
    estimates = []
    seconds = []
    for window in tensors.split(1):
        result, elapsed = timed(lambda: model(window))
        estimates.append(result)
        seconds.append(elapsed)
    predictions = torch.cat(estimates)[:, 0].cpu().numpy() * scale
    latency = timing_summary(seconds)
    return predictions, 1000 * latency['mean_s'], latency, perf_counter() - started


def save_checkpoint(path, states, metadata):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp')
    torch.save({'states': states, 'metadata': metadata}, temporary)
    temporary.replace(path)


def debug_metadata(model_id, scale, config, hardware):
    return {
        'model_id': model_id, 'version': 'v0_debug', 'eval_split': 'val',
        'source_tag': SOURCE_PAPER, 'amplitude_scale': scale,
        'manifest_sha256': manifest_hash(), 'train_recordings': list(DEBUG_RECORDINGS['train']),
        'val_recordings': list(DEBUG_RECORDINGS['val']), 'config': config, 'hardware': hardware,
    }


def validate_and_export(model, noisy, clean, rows, metadata, path, train_params):
    estimate, infer_ms, timing, wall_s = predict(model, noisy, metadata['amplitude_scale'])
    mae, rmse = paired_error(estimate, clean)
    save_prediction(path, rows, estimate, {
        **{key: metadata[key] for key in ('model_id', 'version', 'eval_split', 'source_tag', 'amplitude_scale', 'manifest_sha256')},
        'infer_ms_per_window': infer_ms, 'params_count': count_params(model), 'train_params_count': train_params,
        'infer_device': torch.cuda.get_device_name(0),
    })
    return {'mae': mae, 'rmse': rmse, 'infer_ms_per_window': infer_ms, 'timing': timing, 'wall_s': wall_s}


def save_prediction(path, rows, estimate, metadata):
    data = dict(mat_index(rows), **metadata, prediction=np.moveaxis(estimate, 0, -1))
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp')
    savemat(temporary, data, appendmat=False, do_compression=True)
    temporary.replace(path)
