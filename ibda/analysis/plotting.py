import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pathlib import Path

# from test_adversarials_influence import attack_choices

RESULTS_FOLDER = 'results_server'

signals = ['SI', 'ACNI^*']

columns = ['method', 'avep', 'auc', 'exec_time', 'attack', 'dataset', 'model']

attacks_to_consider = ["fgsm", "cw", "jsma", "elastic", "square", "bound_attack"] # "elastic"

def read_inf_sigs(res_dict, a, d, m):
	method_res = []
	for sig in signals:
		if sig == 'SI':
			time = res_dict['self_inf_time']
		else:
			time = res_dict['train_test_inf_time']
		method_res.append([sig, res_dict[sig]['avep'], res_dict[sig]['auc'], time, a, d, m])
	return method_res

def read_nnif(res_dict, a, d, m):
	return ['nnif', res_dict['nnif']['avep'], res_dict['nnif']['auc'], res_dict['exec_time'], a, d, m]

def read_dba(res_dict, a, d, m):
	return ['dba', res_dict['dba']['avep'], res_dict['dba']['auc'], res_dict['exec_time'], a, d, m]

def read_mahal(res_dict, a, d, m):
	return ['mahal', res_dict['mahal']['avep'], res_dict['mahal']['auc'], res_dict['exec_time'], a, d, m]

def read_dknn(res_dict, a, d, m):
	return ['dknn', res_dict['dknn']['avep'], res_dict['dknn']['auc'], res_dict['exec_time'], a, d, m]


methods_res_reader = {
	'nnif': read_nnif,
	"dba": read_dba,
	"mahal": read_mahal,
	"dknn": read_dknn,
	'tracin': read_inf_sigs
}

def plot_comparison(data_res, metric, data_name):
	mean_auc = data_res.pivot_table(index='attack', columns='method', values=metric, aggfunc='mean')
	std_auc = data_res.pivot_table(index='attack', columns='method', values=metric, aggfunc='std')
	mean_auc = mean_auc.loc[attacks_to_consider,:]
	std_auc = std_auc.loc[attacks_to_consider, :]
	stderr_auc = std_auc / np.sqrt(5)
	new_col_names = []
	for c in mean_auc.columns:
		if c in signals:
			c = '$' + c + '$ (ours)'
		else:
			c = '$' + c + '$'
		new_col_names.append(c)
	mean_auc.columns = new_col_names
	stderr_auc.columns = new_col_names
	mean_auc.plot.bar(rot=0, yerr=stderr_auc)
	title = data_res['model'][0] + ' on ' + data_res['dataset'][0]
	plt.title(title, fontsize=16)
	plt.ylabel(f'Attack detection on test set ({metric})', fontsize=14)
	plt.legend(loc='best', ncols=3)
	plt.tight_layout()
	plt.ylim((0,1))
	plt.savefig(f'figures/{data_name}.pdf')


def plot_exec_time(data_res):
	mean_exec_time = data_res.pivot_table(index='dataset', columns='method', values='exec_time', aggfunc='mean')
	std_exec_time = data_res.pivot_table(index='dataset', columns='method', values='exec_time', aggfunc='std')
	stderr_exec_time = std_exec_time / np.sqrt(5)
	new_col_names = []
	for c in mean_exec_time.columns:
		if c in signals:
			c = '$' + c + '$ (ours)'
		else:
			c = '$' + c + '$'
		new_col_names.append(c)
	mean_exec_time.columns = new_col_names
	stderr_exec_time.columns = new_col_names
	mean_exec_time.mean().plot(kind='bar', rot=0, yerr=stderr_exec_time)
	plt.ylabel('Execution Time (sec)', fontsize=14)
	plt.xlabel('Detection Method', fontsize=14)
	plt.tight_layout()
	# plt.show()
	plt.savefig('figures/time.pdf')
	print()

def read_results(model_name, d):
	print(d)
	total_res = []
	for f in Path(RESULTS_FOLDER).rglob('*.json'):
		if 'clean' in str(f) or '/' + d not in str(f) or model_name not in str(f):
			continue
		attack = [a for a in attacks_to_consider if a in str(f)]
		if len(attack) == 0:
			print(f'Attack inb {str(f)} is not considered.')
			continue
		else:
			attack = attack[0]
		print(f)
		for method, read_fn in methods_res_reader.items():
			if method not in str(f):
				continue
			with open(str(f), 'r') as f:
				res_dict = json.load(f)
			method_res = read_fn(res_dict=res_dict, a=attack, d=d, m=model_name)
			if len(method_res) < len(columns):
				total_res.extend(method_res)
			else:
				total_res.append(method_res)
	return pd.DataFrame(total_res, columns=columns)


if __name__ == '__main__':

	model_name = 'resnet20'

	data_res_df = pd.DataFrame()

	metric = 'avep'

	for d in ['mnist', 'fmnist', 'cifar10']:
		data_res = read_results(model_name, d)
		data_res_df = pd.concat([data_res_df, data_res])
		plot_comparison(data_res, metric=metric, data_name=d)

	plot_exec_time(data_res_df)
	print()