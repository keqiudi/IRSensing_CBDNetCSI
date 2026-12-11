"""Validate exchanged MATLAB artifacts and compute paired amplitude metrics."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.io import loadmat

from stage1_data import WINDOW_SHAPE, debug_windows, manifest_hash, mat_index, read_windows, select_windows


SOURCE_PAPER = '原论文最小适配复现'
SOURCE_ADAPTED = '参考原论文自研改进'
SOURCE_BASELINE = '传统基线'
SOURCE_ABLATION = '原论文最小适配复现-消融'
A1_ABLATION = 'A1_no_noise_map'
B1_ABLATION = 'B1_no_gan'
PAPER_ORDER = ('raw', 'wavelet', 'A1', 'B1')
ABLATION_ORDER = (A1_ABLATION, B1_ABLATION)
METHOD_SOURCE = {
    'A1': SOURCE_PAPER, 'B1': SOURCE_PAPER, 'raw': SOURCE_BASELINE, 'wavelet': SOURCE_BASELINE,
    'A2': SOURCE_ADAPTED, 'A3': SOURCE_PAPER, 'B2': SOURCE_ADAPTED, 'B3': SOURCE_ADAPTED,
    A1_ABLATION: SOURCE_ABLATION, B1_ABLATION: SOURCE_ABLATION,
}
SUMMARY_FIELDS = (
    'model_id', 'version', 'source_tag', 'sinr_db', 'eval_split', 'num_test_recordings',
    'num_eval_recordings', 'num_eval_windows', 'mae_noisy', 'mae_denoised', 'rmse_noisy',
    'rmse_denoised', 'params_count', 'train_params_count', 'infer_ms_per_window', 'infer_device',
    'cls_acc', 'cls_macro_f1',
)


def paired_error(estimate, reference):
    if estimate.shape != reference.shape or not np.isfinite(estimate).all():
        raise ValueError('Prediction must be finite and have the reference shape.')
    residual = np.subtract(estimate, reference, dtype=np.float64)
    return float(np.mean(np.abs(residual))), float(np.sqrt(np.mean(np.square(residual))))


def write_summary(path, rows):
    temporary = path.with_suffix(path.suffix + '.tmp')
    with temporary.open('w', encoding='utf-8-sig', newline='') as target:
        writer = csv.DictWriter(target, fieldnames=SUMMARY_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def load_prediction(path, rows, split, version):
    data = loadmat(path, simplify_cells=True)
    model = data['model_id']
    if (model not in METHOD_SOURCE or data['version'] != version or data['eval_split'] != split
            or data['source_tag'] != METHOD_SOURCE[model] or data['manifest_sha256'] != manifest_hash()):
        raise ValueError(f'Unexpected provenance, cohort, or manifest hash in {path}.')
    for field, expected in mat_index(rows).items():
        if not np.array_equal(np.asarray(data[field]).reshape(expected.shape), expected):
            raise ValueError(f'MATLAB field {field} does not match the frozen manifest in {path}.')
    prediction = np.asarray(data['prediction'])
    expected_shape = (*WINDOW_SHAPE, len(rows))
    if prediction.shape != expected_shape or prediction.dtype != np.float32 or not np.isfinite(prediction).all():
        raise ValueError(f'Expected finite single prediction of shape {expected_shape} in {path}.')
    if not (np.isfinite(data['amplitude_scale']) and data['amplitude_scale'] > 0):
        raise ValueError(f'Invalid training-only amplitude scale in {path}.')
    if version == 'v1_paper':
        if data['source_tag'] != SOURCE_BASELINE and np.any(prediction < 0):
            raise ValueError(f'Formal model predictions must be clipped to zero in {path}.')
        if not (0 <= data['params_count'] <= data['train_params_count']
                and np.isfinite(data['infer_ms_per_window']) and data['infer_ms_per_window'] >= 0
                and data['infer_device']):
            raise ValueError(f'Invalid formal timing or parameter metadata in {path}.')
    return data, np.moveaxis(prediction, -1, 0)


def accepted_paper_rows(path, raw_mae, raw_rmse, recordings, windows):
    with path.open(encoding='utf-8-sig', newline='') as source:
        reader = csv.DictReader(source)
        if tuple(reader.fieldnames or ()) != SUMMARY_FIELDS:
            raise ValueError('Existing summary.csv differs from the approved formal schema.')
        rows = list(reader)
    order = [row['model_id'] for row in rows]
    if order not in (list(PAPER_ORDER), list(PAPER_ORDER + ABLATION_ORDER)):
        raise ValueError('Existing summary must have all four approved M3-b rows in order.')
    for row in rows[:len(PAPER_ORDER)]:
        if (row['version'] != 'v1_paper' or row['eval_split'] != 'test' or row['sinr_db'] != '10'
                or row['source_tag'] != METHOD_SOURCE[row['model_id']] or int(row['num_eval_windows']) != windows
                or int(row['num_test_recordings']) != recordings or int(row['num_eval_recordings']) != recordings
                or float(row['mae_noisy']) != raw_mae or float(row['rmse_noisy']) != raw_rmse):
            raise ValueError('Existing formal rows differ from the frozen reference cohort.')
    return rows[:len(PAPER_ORDER)]


def result_row(data, prediction, clean, raw_mae, raw_rmse, recordings, split, version):
    mae, rmse = paired_error(prediction, clean)
    classification = 'N/A' if version == 'v1_paper' else ''
    return {
        'model_id': data['model_id'], 'version': version, 'source_tag': data['source_tag'],
        'sinr_db': 10, 'eval_split': split, 'num_test_recordings': recordings if split == 'test' else 0,
        'num_eval_recordings': recordings, 'num_eval_windows': len(clean), 'mae_noisy': raw_mae,
        'rmse_noisy': raw_rmse, 'mae_denoised': mae, 'rmse_denoised': rmse,
        'params_count': data['params_count'], 'train_params_count': data['train_params_count'],
        'infer_ms_per_window': data['infer_ms_per_window'], 'infer_device': data.get('infer_device', ''),
        'cls_acc': classification, 'cls_macro_f1': classification,
    }


def evaluate(paths, version, output, append_ablations_to=None):
    if append_ablations_to is not None and version != 'v1_paper':
        raise ValueError('Ablations must use the formal v1_paper protocol.')
    split = 'val' if version == 'v0_debug' else 'test'
    rows = debug_windows(split) if version == 'v0_debug' else select_windows(split)
    noisy, clean = read_windows(rows)
    raw_mae, raw_rmse = paired_error(noisy, clean)
    recordings = len({row.recording_id for row in rows})
    results = []
    seen_models = set()
    shared_scale = None
    for path in paths:
        data, prediction = load_prediction(path, rows, split, version)
        model = data['model_id']
        if model in seen_models:
            raise ValueError(f'Duplicate prediction for {model}.')
        seen_models.add(model)
        if model == 'raw' and not np.array_equal(prediction, noisy):
            raise ValueError('The raw baseline must be identical to the frozen noisy windows.')
        if data['source_tag'] != SOURCE_BASELINE:
            if shared_scale is not None and data['amplitude_scale'] != shared_scale:
                raise ValueError('Compared models do not share the training normalization scale.')
            shared_scale = data['amplitude_scale']
        results.append(result_row(data, prediction, clean, raw_mae, raw_rmse, recordings, split, version))
    if version == 'v1_paper':
        order = ABLATION_ORDER if append_ablations_to is not None else PAPER_ORDER
        if seen_models != set(order):
            raise ValueError(f'Expected formal predictions for {", ".join(order)}.')
        results.sort(key=lambda row: order.index(row['model_id']))
        if append_ablations_to is not None:
            results = accepted_paper_rows(append_ablations_to, raw_mae, raw_rmse, recordings, len(rows)) + results
    write_summary(output, results)
    print(json.dumps(results, indent=2, ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--version', choices=['v0_debug', 'v1_paper'], default='v0_debug')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--append-ablations-to', type=Path, metavar='EXISTING_SUMMARY')
    parser.add_argument('predictions', nargs='+', type=Path)
    args = parser.parse_args()
    evaluate(args.predictions, args.version, args.output, args.append_ablations_to)


if __name__ == '__main__':
    main()
