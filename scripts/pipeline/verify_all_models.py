"""End-to-end 4-city x 4-model parity and 1-batch forward/loss verification."""
import argparse
import gc
import json
import os
import sys
import numpy as np


def verify_pytorch_models(cities):
    import torch
    import torch.nn.functional as F

    root = os.getcwd()
    results = {}

    for city in cities:
        cdir = os.path.join(root, "datasets/ready", city)
        manifest_path = os.path.join(cdir, "canonical/manifest.json")
        if not os.path.exists(manifest_path):
            print(f"[SKIP] {city}: missing {manifest_path}")
            continue
        with open(manifest_path, "r") as f:
            manifest = json.load(f)
        canon = manifest["canonical_counts"]
        results[city] = {"canonical": canon}

        # 1. DeepTTE
        deep_dir = os.path.join(root, "models/DeepTTE")
        sys.path.insert(0, deep_dir)
        os.chdir(deep_dir)
        import importlib
        import utils as deep_utils
        import data_loader as deep_dl
        import models as deep_models

        deep_cfg_path = os.path.join(cdir, "DeepTTE/config.json")
        cfg = deep_utils.reload_config(deep_cfg_path)
        tr_cnt = sum(sum(1 for _ in open(os.path.join(cfg["data_dir"], fn))) for fn in cfg["train_set"])
        va_cnt = sum(sum(1 for _ in open(os.path.join(cfg["data_dir"], fn))) for fn in cfg["eval_set"])
        te_cnt = sum(sum(1 for _ in open(os.path.join(cfg["data_dir"], fn))) for fn in cfg["test_set"])
        assert (tr_cnt, va_cnt, te_cnt) == (canon["train"], canon["val"], canon["test"]), f"DeepTTE count mismatch: {(tr_cnt, va_cnt, te_cnt)} vs {canon}"

        dmodel = deep_models.DeepTTE.Net(kernel_size=3, pooling_method="attention", alpha=0.3)
        if torch.cuda.is_available():
            dmodel = dmodel.cuda()
        dmodel.train()
        attr, traj = next(iter(deep_dl.get_loader(cfg["train_set"][0], 8)))
        attr, traj = deep_utils.to_var(attr), deep_utils.to_var(traj)
        _, d_tr_loss = dmodel.eval_on_batch(attr, traj, cfg)
        assert torch.isfinite(d_tr_loss), f"Non-finite DeepTTE train loss on {city}"
        dmodel.eval()
        attr, traj = next(iter(deep_dl.get_loader(cfg["test_set"][0], 8)))
        attr, traj = deep_utils.to_var(attr), deep_utils.to_var(traj)
        with torch.no_grad():
            _, d_te_loss = dmodel.eval_on_batch(attr, traj, cfg)
        assert torch.isfinite(d_te_loss), f"Non-finite DeepTTE test loss on {city}"
        results[city]["DeepTTE"] = {"train_loss": float(d_tr_loss.item()), "test_loss": float(d_te_loss.item())}
        del dmodel, attr, traj, d_tr_loss, d_te_loss
        gc.collect()
        torch.cuda.empty_cache()
        sys.path.remove(deep_dir)
        for mod in list(sys.modules.keys()):
            if mod in ("utils", "data_loader", "models", "logger") or mod.startswith("models.") or mod.startswith("utils."):
                sys.modules.pop(mod, None)
        os.chdir(root)

        # 2. MulT-TTE
        mult_dir = os.path.join(root, "models/MulT-TTE")
        sys.path.insert(0, mult_dir)
        os.chdir(mult_dir)
        from types import SimpleNamespace
        from utils.prepare import load_datadoct_pre, load_datadict, create_model, create_loss
        from utils.util import to_var as mult_to_var

        ds_key = f"{city.lower()}_MulT_TTE"
        margs = SimpleNamespace(
            model="MulT_TTE",
            dataset=ds_key,
            mode="train",
            loss="smoothL1",
            loss_val=300.0,
            mask_rate=0.4,
            device="cuda:0" if torch.cuda.is_available() else "cpu",
            absPath=mult_dir,
        )
        load_datadoct_pre(margs)
        if torch.cuda.is_available():
            margs.data_config["batch_size"] = min(int(margs.data_config.get("batch_size", 8)), 8)
        loaders, mscaler = load_datadict(margs)
        margs.scaler = mscaler
        assert (len(loaders["train"].dataset), len(loaders["val"].dataset), len(loaders["test"].dataset)) == (
            canon["train"], canon["val"], canon["test"]
        ), f"MulT-TTE count mismatch on {city}"
        mmodel = create_model(margs).to(margs.device)
        mloss_fn = create_loss(margs)
        mmodel.train()
        feats, truth = next(iter(loaders["train"]))
        feats = mult_to_var(feats, margs.device)
        truth = mult_to_var(truth, margs.device)
        out, l1 = mmodel(feats, margs)
        l2 = mloss_fn(truth=truth, predict=out)
        assert torch.isfinite(l1) and torch.isfinite(l2), f"Non-finite MulT-TTE train loss on {city}"
        mmodel.eval()
        feats, truth = next(iter(loaders["test"]))
        feats = mult_to_var(feats, margs.device)
        truth = mult_to_var(truth, margs.device)
        with torch.no_grad():
            out_t, l1_t = mmodel(feats, margs)
            l2_t = mloss_fn(truth=truth, predict=out_t)
        assert torch.isfinite(l2_t), f"Non-finite MulT-TTE test loss on {city}"
        results[city]["MulT-TTE"] = {"train_loss": float(l2.item()), "test_loss": float(l2_t.item())}
        del mmodel, loaders, feats, truth, out, l1, l2, out_t, l1_t, l2_t
        gc.collect()
        torch.cuda.empty_cache()
        sys.path.remove(mult_dir)
        for mod in list(sys.modules.keys()):
            if mod in ("utils", "models", "train") or mod.startswith("models.") or mod.startswith("utils.") or mod.startswith("train."):
                sys.modules.pop(mod, None)
        os.chdir(root)

        # 3. ProbETA
        prob_dir = os.path.join(root, "models/ProbETA/Model/ProbETA")
        sys.path.insert(0, prob_dir)
        os.chdir(prob_dir)
        import data_utils as pdu
        import model as pmodel_mod

        p_data_dir = os.path.join(cdir, "ProbETA")
        with open(os.path.join(p_data_dir, "stats.json"), "r") as f:
            pstats = json.load(f)
        pdl, tr_sizes, te_sizes = pdu.load_data(True, p_data_dir, 1, 71)
        va_cnt_p = sum(s.ntrips for s in pdl.slotdata_pool_val)
        assert (int(tr_sizes.sum()), int(va_cnt_p), int(te_sizes.sum())) == (
            canon["train"], canon["val"], canon["test"]
        ), f"ProbETA count mismatch on {city}: {(tr_sizes.sum(), va_cnt_p, te_sizes.sum())} vs {canon}"

        pdev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        pmodel = pmodel_mod.ProbE(pstats["num_roads"], 64, pdev).to(pdev)
        pmodel.train()
        batch_tr, _ = pdl.order_emit_train(16, 16)
        t_mean, t_cov = pmodel(batch_tr.trips.to(pdev), batch_tr.devid.to(pdev))
        p_tr_loss = pdu.multivariate_gaussian_nll_loss(t_mean.squeeze(-1), t_cov, batch_tr.times.to(pdev))
        assert torch.isfinite(p_tr_loss), f"Non-finite ProbETA train loss on {city}"
        pmodel.eval()
        batch_te, _ = pdl.order_emit_test(16, 16)
        with torch.no_grad():
            t_mean_t, t_cov_t = pmodel(batch_te.trips.to(pdev), batch_te.devid.to(pdev))
            p_te_loss = F.l1_loss(t_mean_t.squeeze(-1), batch_te.times.to(pdev))
        assert torch.isfinite(p_te_loss), f"Non-finite ProbETA test MAE on {city}"
        results[city]["ProbETA"] = {"train_nll": float(p_tr_loss.item()), "test_mae_min": float(p_te_loss.item())}
        del pmodel, pdl, batch_tr, t_mean, t_cov, p_tr_loss, batch_te, t_mean_t, t_cov_t, p_te_loss
        gc.collect()
        torch.cuda.empty_cache()
        sys.path.remove(prob_dir)
        for mod in list(sys.modules.keys()):
            if mod in ("data_utils", "model", "train"):
                sys.modules.pop(mod, None)
        os.chdir(root)
        print(f"[PyTorch OK] {city}: {results[city]}")

    print(json.dumps(results, indent=2))
    return results


def verify_metatte(cities):
    import configparser
    import tensorflow as tf

    root = os.getcwd()
    meta_dir = os.path.join(root, "models/MetaTTE")
    sys.path.insert(0, meta_dir)
    os.chdir(meta_dir)
    import my_config
    import dataloaders
    import models as meta_models
    from base_utils import masked_mae_tf

    results = {}
    for city in cities:
        cdir = os.path.join(root, "datasets/ready", city)
        manifest_path = os.path.join(cdir, "canonical/manifest.json")
        if not os.path.exists(manifest_path):
            continue
        with open(manifest_path, "r") as f:
            canon = json.load(f)["canonical_counts"]

        conf_path = os.path.join(cdir, "MetaTTE/single_city_gru.conf")
        cfg = configparser.ConfigParser()
        cfg.read(conf_path)
        my_config.general_config = cfg["General"]
        my_config.model_config = cfg["Model"]
        my_config.statistics_config = cfg["Statistics"]

        dl = getattr(dataloaders, my_config.model_config["dataloader"])(my_config)
        assert (dl.train_lens[0], dl.val_lens[0], dl.test_lens[0]) == (
            canon["train"], canon["val"], canon["test"]
        ), f"MetaTTE count mismatch on {city}: {(dl.train_lens[0], dl.val_lens[0], dl.test_lens[0])} vs {canon}"

        mmodel = getattr(meta_models, my_config.model_config["model"])()
        x_tr, y_tr = dl.train_datasets[0][1].batch()
        out_tr = mmodel(x_tr)
        loss_tr = masked_mae_tf(y_tr, out_tr)
        x_te, y_te = dl.test_datasets[0][1].batch()
        out_te = mmodel(x_te)
        loss_te = masked_mae_tf(y_te, out_te)
        assert np.isfinite(loss_tr.numpy()) and np.isfinite(loss_te.numpy()), f"Non-finite MetaTTE loss on {city}"
        results[city] = {"train_loss": float(loss_tr.numpy()), "test_loss": float(loss_te.numpy()), "counts": canon}
        print(f"[MetaTTE OK] {city}: {results[city]}")
        del dl, mmodel
        tf.keras.backend.clear_session()
        gc.collect()
    os.chdir(root)
    print(json.dumps(results, indent=2))
    return results
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", choices=["pytorch", "metatte"], required=True)
    parser.add_argument("--cities", nargs="+", default=["Chengdu", "Xian", "Porto", "Harbin"])
    parser.add_argument("--out-json", default="datasets/ready/verification_summary.json")
    args = parser.parse_args()
    if args.backend == "pytorch":
        res = verify_pytorch_models(args.cities)
    else:
        res = verify_metatte(args.cities)
    if args.out_json:
        os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
        existing = {}
        if os.path.exists(args.out_json):
            with open(args.out_json, "r") as f:
                existing = json.load(f)
        for city, vals in res.items():
            if args.backend == "pytorch":
                existing.setdefault(city, {}).update(vals)
            else:
                existing.setdefault(city, {})["MetaTTE"] = vals
        with open(args.out_json, "w") as f:
            json.dump(existing, f, indent=2)
