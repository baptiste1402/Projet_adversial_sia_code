# Modified file from https://github.com/Mrzhouqifei/DBA

import torch
from sklearn.metrics import roc_auc_score, average_precision_score
from torchvision.models.feature_extraction import create_feature_extractor

from .adversary.fgsm import Attack
import torchvision
import torch.nn.functional as F
import torch.utils.data as Data
from .models.mlp import MLP

import json
import time
from pathlib import Path

import torch
import numpy as np
from torch.utils.data import DataLoader, TensorDataset

from ibda.models.model_dispatcher import dispatcher as model_dispatcher
from ibda.models.utils import set_model_weights, predict, get_last_ckpt
from ibda.utils.config_manager import ConfigManager


ATTACKS_TO_CONSIDER = ['elastic', 'fgsm', 'cw', 'jsma', 'bound_attack', 'square']

DATA_FOLDER = 'server_data'
RESULTS_FOLDER = 'results_server'

# The hyper-parameter selection is based on the paper (see Table 2)
epsilon_dataset = {
    'mnist': 0.1,
    'fmnist': 0.1,
    'cifar10': 4/255
}

def emb_reshaping(embedding):
    if len(embedding.shape) == 4:
        embedding = embedding.view(embedding.shape[0], -1, embedding.shape[-1])
        # embedding = torch.mean(embedding, axis=1)
    elif len(embedding.shape) == 2:
        pass  # leave as is
    else:
        raise AssertionError('Expecting size of 2 or 4 but got {}'.format(embedding.shape))
    if len(embedding.shape) > 2:
        embedding = embedding.reshape(embedding.shape[0], -1)
    return embedding


def run_dba(dba_train_data,
            dba_test_data,
            model,
            feature_layer,
            batch_size,
            device,
            ):

    model = model.to(device)

    undercover_gradient_attacker = Attack(model, F.cross_entropy)

    dba_trainloader = DataLoader(dba_train_data, batch_size=batch_size, shuffle=True, num_workers=0)
    dba_testloader = Data.DataLoader(dba_test_data, batch_size=batch_size, shuffle=False, num_workers=0)

    embedder = create_feature_extractor(model, [feature_layer])

    X_tmp, _ = next(iter(dba_trainloader))
    X_tmp = X_tmp.to(device)

    in_features = emb_reshaping(embedder(X_tmp)[feature_layer]).shape[1]

    mlp = MLP(4 * in_features).to(device)
    criterion = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(mlp.parameters(), lr=1e-3, momentum=0.9, weight_decay=5e-4)
    # ----------------test---------------------


    # train the mlp
    epochs = 10
    for i in range(epochs):
        for X, y in dba_trainloader:
            optimizer.zero_grad()
            X, y = X.to(device), y.to(device)
            V1 = emb_reshaping(embedder(X)[feature_layer])
            undercover_adv = undercover_gradient_attacker.fgsm(X, y, False, 1 / 255)
            V2 = emb_reshaping(embedder(undercover_adv)[feature_layer])
            V = torch.cat([V1, V2, V1 - V2, V1 * V2], axis=-1)
            y_pred = mlp(V)
            loss = criterion(y_pred, y)
            loss.backward()
            optimizer.step()

    y_pred_arr = []
    for X, y in dba_testloader:
        X, y = X.to(device), y.to(device)
        V1 = emb_reshaping(embedder(X)[feature_layer])
        undercover_adv = undercover_gradient_attacker.fgsm(X, y, False, 1 / 255)
        V2 = emb_reshaping(embedder(undercover_adv)[feature_layer])
        V = torch.cat([V1, V2, V1 - V2, V1 * V2], axis=-1)
        y_pred = mlp(V)
        y_pred_arr.extend(torch.softmax(y_pred, dim=1)[:, 1].detach().numpy().tolist())
        # total += y.size(0)
        # correct += y_pred.eq(y).sum().item()
    y_true = dba_test_data.tensors[1].detach().numpy()
    auc = roc_auc_score(y_true, y_pred_arr)
    avep = average_precision_score(y_true, y_pred_arr)
    print('AUC', auc)
    print('AVEP', avep)
    return {
        'auc': auc,
        'avep': avep
    }


def prepare_adv_data(model, adv_samples, clean_adv_labels):
    assert isinstance(adv_samples, TensorDataset)
    labels, _, _ = predict(model, adv_samples)
    if isinstance(adv_samples, torch.Tensor):
        adv_samples = adv_samples.detach().numpy()
    valid_positions = np.where(labels != clean_adv_labels)[0]
    return TensorDataset(*adv_samples[valid_positions]), valid_positions

def preprocess_data(data):
    assert isinstance(data, TensorDataset)
    X = data.tensors[0]
    channels = X.shape[1]
    X_aug = X.clone()
    if channels < 3:
        X_aug = torch.cat([X, X, X], dim=1)
    return TensorDataset(X_aug, data.tensors[1])


if __name__ == '__main__':

    subsets = set([f'subset_id{i}_r0.1' for i in range(5)])
    device = 'cpu'
    model_name = 'resnet20'

    for a in ATTACKS_TO_CONSIDER:
        for d in ['mnist', 'fmnist', 'cifar10']:
            print(a, d)
            for subset_focus in subsets:
                print('Subset', subset_focus)
                result_dir = f'{RESULTS_FOLDER}/{model_name}/{d}/{subset_focus}/dirty/{a}/dba'
                Path(result_dir).mkdir(parents=True, exist_ok=True)

                secondary_subsets = list(subsets.difference(subset_focus))[:2]
                if not isinstance(secondary_subsets, list):
                    secondary_subsets = [secondary_subsets]

                train_data_fp = f"{DATA_FOLDER}/clean/{d}/{subset_focus}/train.pt"
                clean_test_data_fp = f"{DATA_FOLDER}/clean/{d}/{subset_focus}/test.pt"
                dirty_test_data_dir = f"{DATA_FOLDER}/dirty/{a}/resnet20/{d}/{subset_focus}"

                train_data = torch.load(train_data_fp)
                train_data = preprocess_data(train_data)

                test_data = torch.load(clean_test_data_fp)
                test_data = preprocess_data(test_data)

                dirty_test_data = torch.load(Path(dirty_test_data_dir, 'test_dirty_y_pred.pt'))
                dirty_test_err_col = torch.load(Path(dirty_test_data_dir, 'is_adv.pt')).detach().numpy()
                dirty_test_data = preprocess_data(dirty_test_data)
                test_adv_ids = np.where(dirty_test_err_col == 1)[0]

                model_conf_fp = f"configs/resnet/resnet_{d}.json"

                model_ckpt_dir = f"{RESULTS_FOLDER}/resnet20/{d}/{subset_focus}/clean/ckpts"
                model_ckpt_fp = get_last_ckpt(model_ckpt_dir)

                conf_mger = ConfigManager(model_training_conf=model_conf_fp)
                model_seed = conf_mger.model_training.random_seed
                model_name = conf_mger.model_training.name

                num_classes = len(torch.unique(train_data.tensors[1]))
                input_shape = tuple(train_data.tensors[0].shape[1:])

                model = model_dispatcher[model_name](
                    num_classes=num_classes,
                    input_shape=input_shape,
                    seed=model_seed,
                    trainable_layers=conf_mger.model_training.trainable_layers,
                )

                model = set_model_weights(model, model_ckpt_fp)

                val_X_data = []
                val_y_data = []
                adv_val_labels_arr = []
                for secondary_s in secondary_subsets:
                    clean_val_data_fp = f"{DATA_FOLDER}/clean/{d}/{secondary_s}/test.pt"
                    dirty_val_data_dir = f"{DATA_FOLDER}/dirty/{a}/resnet20/{d}/{secondary_s}"
                    clean_val = torch.load(clean_val_data_fp)
                    clean_val = preprocess_data(clean_val)

                    dirty_val_data = torch.load(Path(dirty_val_data_dir, 'test_dirty_y_pred.pt'))
                    dirty_val_data = preprocess_data(dirty_val_data)
                    dirty_val_err_col = torch.load(Path(dirty_val_data_dir, 'is_adv.pt')).detach().numpy()
                    adv_ids = np.where(dirty_val_err_col == 1)[0]

                    clean_val = TensorDataset(*clean_val[adv_ids])
                    dirty_val_data = TensorDataset(*dirty_val_data[adv_ids])

                    adv_val_data, adv_ids = prepare_adv_data(model, dirty_val_data,
                                                             clean_val.tensors[1].detach().numpy())

                    val_X_final = torch.cat([clean_val[adv_ids][0], adv_val_data.tensors[0]])
                    val_y_final = torch.cat([clean_val[adv_ids][1], adv_val_data.tensors[1]])

                    adv_val_labels = np.zeros(2 * len(adv_ids), dtype=int)
                    adv_val_labels[int(len(adv_val_labels) / 2):] = 1

                    val_X_data.append(val_X_final)
                    val_y_data.append(val_y_final)
                    adv_val_labels_arr.extend(adv_val_labels.tolist())

                dba_train_data = TensorDataset(torch.cat(val_X_data), torch.tensor(adv_val_labels_arr))

                trainable_layers = [tl[tl.index('.') + 1:] for tl in model.trainable_layer_names()]
                model = model.get_model_instance()

                dba_test_data = TensorDataset(dirty_test_data.tensors[0], torch.tensor(dirty_test_err_col))

                exec_time = time.time()

                metrics = run_dba(
                    dba_train_data=dba_train_data,
                    dba_test_data=dba_test_data,
                    model=model,
                    feature_layer=trainable_layers[-2],
                    batch_size=512,
                    device=device,
                )

                exec_time = time.time() - exec_time

                info = {
                    'exec_time': exec_time,
                    'dba': metrics
                }

                with open(Path(result_dir, f'{subset_focus}.json'), 'w') as f:
                    json.dump(info, f, indent=2)

