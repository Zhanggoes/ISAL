"""Train and evaluate only the complete main method on the eight paper datasets."""
from pathlib import Path
import argparse
import csv
import json
import os
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def save_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def checkpoint_config_compatible(saved, current):
    """Ignore only retired inference options and result-description metadata.

    Training, data, model, and all active inference settings must still match.
    This allows an existing model to use the revised final-assignment rule.
    """
    def active_config(config):
        result = dict(config)
        result.pop('expected_main_metrics', None)
        result.pop('inference_revision', None)
        result.pop('reference_checkpoint_sha256', None)
        inference = dict(result.get('inference', {}))
        inference.pop('confidence_preserving', None)
        inference.pop('confidence_margin', None)
        result['inference'] = inference
        return result
    return active_config(saved) == active_config(current)


def train_model(dataset, config, seed, epochs, device, log_path):
    import torch
    from torch.utils.data import DataLoader
    from method.amv import amv
    from method.bone import BONE
    from utils.seed_util import set_seed
    from utils.training import MultiViewDataset, make_optimizer, set_epoch_lr

    set_seed(seed)
    print(f'{config["dataset"]}: initializing AMV anchors from features...', flush=True)
    anchors = amv(dataset, m=config['model']['a'], ret_anchor=True,
                  max_iter=config['amv_iterations'], info=False, info_iter=False, seed=seed,
                  scratch_dir=Path(log_path).parent)
    loader = DataLoader(MultiViewDataset(dataset.data, dataset.label, device=device),
                        batch_size=min(config['batch_size'], dataset.n), shuffle=True,
                        drop_last=False, num_workers=0, generator=torch.Generator().manual_seed(seed))
    model_config = dict(config['model'], seed=seed)
    model = BONE(**model_config, anchor_init=anchors, device=device).to(device)
    optimizer = make_optimizer(model, **config['optimizer'])
    rates = [group['lr'] for group in optimizer.param_groups]
    with Path(log_path).open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=['epoch', 'loss', 'base_lr', 'gate_lr'])
        writer.writeheader()
        for epoch_index in range(epochs):
            set_epoch_lr(optimizer, rates, epoch_index + 1)
            model.train()
            losses = []
            for views, _ in loader:
                optimizer.zero_grad(set_to_none=True)
                result = model(views, test=False, epoch=epoch_index)
                loss = result['loss']
                if not torch.isfinite(loss):
                    raise FloatingPointError(f'Non-finite training loss at epoch {epoch_index + 1}.')
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
                optimizer.step()
                losses.append(float(loss.detach()))
                del result, loss
            if not losses:
                raise RuntimeError('The training DataLoader produced no batches.')
            writer.writerow(dict(epoch=epoch_index + 1, loss=sum(losses) / len(losses),
                                 base_lr=optimizer.param_groups[0]['lr'], gate_lr=optimizer.param_groups[1]['lr']))
            stream.flush()
            if epoch_index == 0 or (epoch_index + 1) % 10 == 0 or epoch_index + 1 == epochs:
                print(f'{config["dataset"]}: epoch {epoch_index + 1}/{epochs}, loss={sum(losses)/len(losses):.6f}', flush=True)
    return model, model_config


def run_dataset(name, args):
    import numpy as np
    import torch
    from sklearn import config_context
    from threadpoolctl import threadpool_limits
    from method.bone import BONE
    from method.inference import infer_model
    from utils.data import load_dataset, file_sha256
    from utils.metrics import measures

    config = read_json(ROOT / f'configs/{name}.json')
    checkpoint_payload = None
    if args.checkpoint:
        checkpoint_payload = torch.load(Path(args.checkpoint).expanduser().resolve(), map_location='cpu', weights_only=True)
        if checkpoint_payload['config']['dataset'] != name:
            raise ValueError('Checkpoint dataset and --dataset differ.')
        if not checkpoint_config_compatible(checkpoint_payload['config'], config):
            raise ValueError('Checkpoint training, data, or active inference settings differ.')
        expected_model = dict(config['model'], seed=checkpoint_payload['seed'])
        if checkpoint_payload['model_config'] != expected_model:
            raise ValueError('Checkpoint model configuration differs from the fixed settings.')
    seed = checkpoint_payload['seed'] if checkpoint_payload else args.seed
    epochs = checkpoint_payload['epochs'] if checkpoint_payload else args.epochs
    output = Path(args.output_dir).expanduser().resolve() / name / f'seed{seed}'
    output.mkdir(parents=True, exist_ok=True)
    # Keep previous experiments reviewable; choose a new output directory to rerun.
    if any((output / filename).exists() for filename in ('metrics.json', 'model.pt', 'training.csv')):
        raise FileExistsError(f'Output already contains a run: {output}. Choose another --output-dir.')
    started = time.perf_counter()
    torch.set_num_threads(4)
    with threadpool_limits(limits=8, user_api='blas'), config_context(working_memory=32):
        dataset, data_hash = load_dataset(config, args.data_dir)
        if data_hash != config['data_sha256']:
            print(f'{name}: data bytes differ from the paper input; this will be recorded in metrics.json.', flush=True)
        if checkpoint_payload:
            if checkpoint_payload['data_sha256'] != data_hash:
                raise ValueError('Checkpoint was trained with a different dataset file.')
            model_config = checkpoint_payload['model_config']
            anchors = [torch.zeros(d, model_config['a'] * model_config['k']) for d in model_config['m_list']]
            model = BONE(**model_config, anchor_init=anchors, device='cpu')
            model.load_state_dict(checkpoint_payload['state_dict'], strict=True)
        else:
            device = torch.device(args.device)
            if device.type == 'cuda' and not torch.cuda.is_available():
                raise RuntimeError('CUDA is unavailable; use --device cpu.')
            model, model_config = train_model(dataset, config, seed, epochs, device, output / 'training.csv')
        model.to('cpu')
        model.device = torch.device('cpu')
        if not checkpoint_payload:
            torch.save(dict(state_dict=model.state_dict(), model_config=model_config, config=config,
                            seed=seed, epochs=epochs, data_sha256=data_hash), output / 'model.pt')
        torch.set_num_threads(1)
        print(f'{name}: estimating response quality and running complete inference...', flush=True)
        with threadpool_limits(limits=1):
            inputs = dataset.get_tensor(device='cpu')
            scores, diagnostics, quality = infer_model(model, inputs, config, epoch_index=epochs - 1)
        prediction = scores.argmax(axis=1).astype(np.int32)
        metrics = measures(dataset.label, prediction)
        # The model is evaluated on the final epoch only. No epoch/configuration
        # is selected using these labels or the reference result table.
        np.savez_compressed(output / 'predictions.npz', ground_truth=dataset.label, prediction=prediction, scores=scores)
        np.savez_compressed(output / 'response_quality.npz', **quality)
        import scipy, sklearn, threadpoolctl
        report = dict(dataset=name, method='Ours', seed=seed, epochs=epochs,
                      metrics=metrics, metrics_percent={key: value * 100 for key, value in metrics.items()},
                      config=config, model_config=model_config, data_sha256=data_hash,
                      matches_paper_data=data_hash == config['data_sha256'], inference=diagnostics,
                      loaded_checkpoint=bool(checkpoint_payload), training_device=args.device if not checkpoint_payload else None,
                      inference_device='cpu', seconds=time.perf_counter() - started,
                      environment=dict(python=sys.version.split()[0], torch=torch.__version__, numpy=np.__version__,
                          scipy=scipy.__version__, scikit_learn=sklearn.__version__, threadpoolctl=threadpoolctl.__version__))
        if args.checkpoint:
            report['loaded_checkpoint_sha256'] = file_sha256(args.checkpoint)
        save_json(output / 'metrics.json', report)
        print(f'{name}: ACC={100*metrics["acc"]:.4f}  NMI={100*metrics["nmi"]:.4f}  Purity={100*metrics["purity"]:.4f}', flush=True)
        return dict(dataset=name, method='Ours', seed=seed, epochs=epochs,
                    **{key: value * 100 for key, value in metrics.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', default='all', help='all, one dataset, or comma-separated dataset names.')
    parser.add_argument('--data-dir', default=str(ROOT / 'data'), help='Directory containing the eight .mat feature files.')
    parser.add_argument('--output-dir', default=str(ROOT / 'runs'), help='Results directory; existing runs are never overwritten.')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cpu', help='Training device. Final inference uses CPU.')
    parser.add_argument('--checkpoint', help='Evaluate a model.pt previously saved by this runner; skips training.')
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error('--epochs must be positive.')
    names = read_json(ROOT / 'configs/datasets.json')
    lookup = {name.lower(): name for name in names}
    try:
        selected = names if args.dataset.lower() == 'all' else [lookup[item.strip().lower()] for item in args.dataset.split(',')]
    except KeyError as exc:
        parser.error(f'Unknown dataset {exc}. Available: {", ".join(names)}.')
    if len(selected) != len(set(selected)):
        parser.error('Duplicate datasets are not allowed.')
    if args.checkpoint and len(selected) != 1:
        parser.error('--checkpoint requires exactly one --dataset.')
    # Set before importing numerical libraries. Keep the original CPU protocol.
    for key, value in (('OMP_NUM_THREADS', '4'), ('OPENBLAS_NUM_THREADS', '8'), ('MKL_NUM_THREADS', '8')):
        os.environ[key] = value
    if len(selected) > 1:
        # Release numerical-library caches between datasets. This keeps an
        # eight-dataset run from accumulating the memory of prior datasets.
        for name in selected:
            command = [sys.executable, '-B', '-u', str(ROOT / 'run.py'),
                       '--dataset', name, '--data-dir', args.data_dir,
                       '--output-dir', args.output_dir, '--seed', str(args.seed),
                       '--epochs', str(args.epochs), '--device', args.device]
            subprocess.run(command, check=True)
        return
    rows = []
    summary = Path(args.output_dir).expanduser().resolve() / 'main_results.csv'
    if summary.exists():
        with summary.open(encoding='utf-8-sig', newline='') as stream:
            rows.extend(csv.DictReader(stream))
    for name in selected:
        row = run_dataset(name, args)
        rows = [previous for previous in rows if not (previous['dataset'] == name and str(previous['seed']) == str(row['seed']))]
        rows.append(row)
        with summary.open('w', encoding='utf-8-sig', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=['dataset', 'method', 'seed', 'epochs', 'acc', 'nmi', 'purity', 'ari'])
            writer.writeheader()
            writer.writerows(rows)


if __name__ == '__main__':
    main()
