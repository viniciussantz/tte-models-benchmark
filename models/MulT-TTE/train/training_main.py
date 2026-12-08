import csv
import os
import random
import sys
from tqdm import tqdm

import torch
from torch import optim
import numpy as np

from train.train_model import train_model
from utils.prepare import create_model, create_loss
from utils.prepare import load_datadict, load_datadoct_pre
from utils.metric import calculate_metrics
from utils.util import to_var
import time


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def test_model(model, data_loader, args):
    model.eval()
    predictions = list()
    targets = list()
    inds = list()
    tqdm_loader = tqdm(data_loader)
    with torch.no_grad():
        for step, (features, truth_data) in enumerate(tqdm_loader):
            if isinstance(features, dict) and 'inds' in features.keys():
                inds.append(features['inds'])
            features = to_var(features, args.device)
            truth_data = to_var(truth_data, args.device)

            outputs, _ = model(features, args)

            targets.append(truth_data.cpu().numpy())
            predictions.append(outputs.cpu().detach().numpy())
    pre2 = np.concatenate(predictions).reshape(-1).astype(np.float64)
    tar2 = np.concatenate(targets).reshape(-1).astype(np.float64)
    if len(inds) > 0:
        print(f"test size: {len(inds)}")
        print(f"test traj ids of a batch: {inds[0]}")
        inds = np.concatenate(inds).reshape(-1).astype(np.int64)
        assert len(inds) == len(tar2) == len(pre2), f"Length mismatch: {len(inds)} vs {len(tar2)} vs {len(pre2)}"
    else:
        inds = None
    metric = calculate_metrics(pre2, tar2, args, plot=True, inds=inds)
    print(metric)
    os.makedirs(f'{args.absPath}/data', exist_ok=True)
    os.makedirs(args.model_folder, exist_ok=True)
    with open(f'{args.absPath}/data/result_{args.model}.txt', 'a') as f:
        f.write(time.strftime("%m/%d %H:%M:%S",time.localtime(time.time())))
        f.write(f"epoch:{args.epochs} lr:{args.lr}\ndataset:{args.dataset} identify:{args.identify}\nloss:{args.loss}\n")
        f.write(f"{args.model_config}\n")
        f.write(f"{args.data_config}\n")
        f.write(f"{metric}\n\n")

    if inds is not None:
        pred_csv = os.path.join(args.model_folder, "predictions_test.csv")
        with open(pred_csv, "w", newline="", encoding="utf-8") as fout:
            writer = csv.writer(fout)
            writer.writerow(["trip_id", "y_true_s", "y_pred_s"])
            for tid, yt, yp in zip(inds.tolist(), tar2.tolist(), pre2.tolist()):
                writer.writerow([tid, f"{yt:.6f}", f"{yp:.6f}"])


def train_main(args):
    if args.model == 'None':
        print('No chosen model')
        sys.exit(0)
    _set_seed(int(getattr(args, 'seed', 42)))
    print(f"{args.mode} {args.model}_{args.identify} on {args.dataset}")
    load_datadoct_pre(args)
    data_loaders, scaler = load_datadict(args)

    args.scaler = scaler
    model = create_model(args)
    loss_func = create_loss(args)

    model_folder = getattr(args, 'save_dir', None) or f'{args.absPath}/data/save_models/{args.model}_{args.identify}_{args.dataset}'
    args.model_folder = model_folder
    model = model.to(args.device)
    print(f'loss function: {args.loss}')
    print(f'model config: {args.model_config}')
    print(f'data config: {args.data_config}')
    print(f'arg: {args}')
    print(model)
    # 训练
    if args.mode == 'train':
        os.makedirs(model_folder, exist_ok=True)
        for stale in ('best_model.pkl', 'final_model.pkl', 'output.txt', 'predictions_test.csv'):
            sp = os.path.join(model_folder, stale)
            if os.path.exists(sp):
                os.remove(sp)

        if args.optim == "Adam":
            optimizer = optim.Adam(model.parameters(), lr=args.lr)
        else:
            raise NotImplementedError()

        train_model(model=model, data_loaders=data_loaders,
                    loss_func=loss_func, optimizer=optimizer,
                    model_folder=model_folder, args=args)
    elif args.mode == 'resume':
        if args.optim == "Adam":
            optimizer = optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        else:
            raise NotImplementedError()
        final_model = torch.load(os.path.join(model_folder, 'final_model.pkl'), map_location=args.device, weights_only=False)
        start_epoch = final_model['epoch']
        model.load_state_dict(final_model['model_state_dict'], strict=False)
        optimizer.load_state_dict(final_model['optimizer_state_dict'])
        train_model(model=model, data_loaders=data_loaders,
                    loss_func=loss_func, optimizer=optimizer,
                    model_folder=model_folder, args=args, start_epoch=start_epoch)
    print(args.loss)
    print(args.model_config)
    print(args.data_config)
    print(model_folder)
    model.load_state_dict(torch.load(os.path.join(model_folder, 'best_model.pkl'), map_location=args.device, weights_only=False)['model_state_dict'], strict=False)
    test_model(model, data_loaders['test'], args)

