import os
import yaml
import time
from pathlib import Path
from utils.modelnames import models
from utils.io import load_yaml


def hyper_parameter_tuning(train, validation, test, params, dataset,
                           seed=0, gpu_on=True, metric='NDCG', is_topK=True):
    table_path = load_yaml('config/global.yml', key='path')['tables']
    
    if not os.path.exists(table_path):
        os.makedirs(table_path)

    for algorithm in params.keys():
        print('begin model: {}'.format(algorithm))
        trials, best_params = models[algorithm](train,
                                              validation,
                                              test,
                                              iteration=params[algorithm]['iter'],
                                              seed=seed,
                                              metric=metric,
                                              is_topK=is_topK,
                                              gpu_on=gpu_on,
                                              problem=dataset,
                                              searcher='optuna',
                                              unlearning_num=params[algorithm]['unlearning_num'])
        save_path = dataset + 'tune_' + algorithm + '_params.csv'
        if not os.path.exists(table_path + save_path):
            if not os.path.exists(table_path + dataset):
                os.makedirs(table_path + dataset)

        trials.to_csv(table_path + save_path)

        if Path(table_path + dataset + 'tune_op_hyper_params' + '.yml').exists():
            pass
        else:
            if dataset == 'Movielens100K/':  #'JD/'
                yaml.dump(dict(Movielens100K=dict()), open(table_path + dataset + 'tune_op_hyper_params' + '.yml', 'w'),
                          default_flow_style=False)
            else:
                yaml.dump(dict(Movielens100K=dict()), open(table_path + dataset + 'tune_op_hyper_params' + '.yml', 'w'),
                          default_flow_style=False)
        time.sleep(0.5)
        hyper_params_dict = yaml.safe_load(open(table_path + dataset + 'tune_op_hyper_params' + '.yml', 'r'))

        hyper_params_dict[dataset.replace('/', '')][algorithm] = best_params
        yaml.dump(hyper_params_dict, open(table_path + dataset + 'tune_op_hyper_params' + '.yml', 'w'),
                  default_flow_style=False)
