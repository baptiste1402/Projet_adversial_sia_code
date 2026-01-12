import json
from pathlib import Path

import time
import torch
from oodeel.methods import Mahalanobis
from sklearn.metrics import roc_auc_score, average_precision_score
from torch.utils.data import DataLoader, TensorDataset

from ibda.models.utils import get_last_ckpt, set_model_weights
from ibda.utils.config_manager import ConfigManager

from ibda.models.model_dispatcher import dispatcher as model_dispatcher

attack_choices = ["elastic", "square", "fgsm", "cw", "bound_attack", "jsma"]
datasets = ['mnist', 'fmnist', 'cifar10']

RESULTS_FOLDER = 'results_server'
DATA_FOLDER = 'server_data'


def compute_mahal(model, clean_train_data, test_data, test_error_labels, batch_size=256):
	print('Computing Mahal')
	train_dl = DataLoader(clean_train_data, batch_size, shuffle=True)
	test_dl = DataLoader(test_data, batch_size, shuffle=False)
	mahalanobis = Mahalanobis(eps=0.002)
	mahalanobis.fit(model, feature_layers_id=[-2], fit_dataset=train_dl)
	scores_test, _ = mahalanobis.score(test_dl)
	auc = roc_auc_score(test_error_labels, scores_test)
	avep = average_precision_score(test_error_labels, scores_test)
	print('AUC', auc)
	print('AVEP', avep)
	return {
		'auc': auc,
		'avep': avep
	}

def preprocess_data(data):
	assert isinstance(data, TensorDataset)
	X = data.tensors[0]
	channels = X.shape[1]
	X_aug = X.clone()
	if channels < 3:
		X_aug = torch.cat([X, X, X], dim=1)
	return TensorDataset(X_aug, data.tensors[1])


if __name__ == '__main__':
	model_name = 'resnet20'
	device = 'cpu'

	subset_ids = [f'subset_id{i}_r0.1' for i in range(5)]

	for a in attack_choices:
		for d in datasets:
			for subset_id in subset_ids:
				result_dir = f'{RESULTS_FOLDER}/{model_name}/{d}/{subset_id}/dirty/{a}/mahal'
				Path(result_dir).mkdir(parents=True, exist_ok=True)

				default_ckpt_dir = f"{RESULTS_FOLDER}/{model_name}/{d}/{subset_id}/clean/ckpts/"
				model_ckpt_fp = get_last_ckpt(default_ckpt_dir)
				train_data_fp = f"{DATA_FOLDER}/clean/{d}/{subset_id}/train.pt"

				clean_test_data_fp = f"{DATA_FOLDER}/clean/{d}/{subset_id}/test.pt"

				dirty_test_data_dir = (
					f"{DATA_FOLDER}/dirty/{a}/{model_name}/{d}/{subset_id}"
				)

				print(a,d,subset_id)

				model_conf_fp = f"configs/resnet/resnet_{d}.json"

				conf_mger = ConfigManager(model_training_conf=model_conf_fp)

				model_seed = conf_mger.model_training.random_seed
				model_name = conf_mger.model_training.name

				# Initialization

				train_data = preprocess_data(torch.load(train_data_fp))

				num_classes = len(torch.unique(train_data.tensors[1]))
				input_shape = tuple(train_data.tensors[0].shape[1:])

				model = model_dispatcher[model_name](
					num_classes=num_classes,
					input_shape=input_shape,
					seed=model_seed,
					trainable_layers=conf_mger.model_training.trainable_layers,
				)

				model = set_model_weights(model, model_ckpt_fp)
				model = model.to(device)

				dirty_test_data_y_pred = torch.load(Path(dirty_test_data_dir, 'test_dirty_y_pred.pt'))
				dirty_test_data_y_pred = preprocess_data(dirty_test_data_y_pred)
				error_col = torch.load(Path(dirty_test_data_dir, 'is_adv.pt')).detach().numpy()

				exec_time = time.time()

				metrics = compute_mahal(
					model=model.get_model_instance(),
					clean_train_data=train_data,
					test_data=dirty_test_data_y_pred,
					test_error_labels=error_col,
				)

				exec_time = time.time() - exec_time

				info = {
					'exec_time': exec_time,
					'mahal': metrics
				}

				with open(Path(result_dir, f'{subset_id}.json'), 'w') as f:
					json.dump(info, f, indent=2)
