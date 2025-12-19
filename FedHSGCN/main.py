import os
import pickle
# os.environ["CUDA_VISIBLE_DEVICES"] = "2"

import time
import yaml
import timeit
import argparse
import numpy as np
import pandas as pd
from utils.modelnames import models
from experiment.execute import execute
from utils.argcheck import check_int_positive
from utils.io import load_numpy, save_dataframe_csv, load_yaml, load_txt, rec_time


def main(args):
    table_path = load_yaml('config/global.yml', key='path')['tables']
    result_path = load_yaml('config/global.yml', key='path')['results']
    train = load_txt(path=args.path, name=args.problem + args.train)
    valid = load_txt(path=args.path, name=args.problem + args.valid)
    test = load_txt(path=args.path, name=args.problem + args.test)

    print("train.shape is ", train.shape)
    print("valid.shape is ", valid.shape)
    print("test.shape is ", test.shape)
    n, m = train.shape
    topK = [5, 10, 20, 50]
    parameters_dict = yaml.safe_load(
        open(table_path+args.problem+'op_hyper_params'+'.yml', 'r'))[args.problem.replace('/', '')]
    model_list = parameters_dict.keys()
    frame = []
    i = 1
    for model in model_list:
        init_row = {'model': model, 'rank': 50, 'iter': 500, 'lambda': 0.01,
                    'learning_rate': 0.001, 'neg_ratio': 0.5, 'u_batch_size': 100, 'i_batch_size': 2000,
                    'num_users': 943, 'num_items': 1674}
        row = init_row.copy()
        row.update(parameters_dict[model])
        start = timeit.default_timer()
        row['metric'] = ['NDCG', 'Precision', 'Recall']
        row['topK'] = topK
        row['i_batch_size'] = m
        row['num_users'] = n
        row['num_items'] = m
        row['model'] = parameters_dict[model]['model']

        result = execute(train, valid, test, row, models[row['model']], problem=args.problem,
                            seed=args.seed, gpu_on=args.gpu, folder=args.model_folder + args.problem,
                            is_topK=args.topK, metric=args.main_metric)
        stop = timeit.default_timer()
        print('Time: ', stop - start)
        info = [model, args.train, stop - start]
        rec_time(info)
        frame.append(result)

    results = pd.concat(frame)
    save_dataframe_csv(results, result_path, args.problem + '' + args.train + time.strftime('_%Y_%m_%d_%H_%M', time.localtime()) + args.table_name)


if __name__ == "__main__":
    # Commandline arguments
    parser = argparse.ArgumentParser(description="Reproduce")
    parser.add_argument('-tb', dest='table_name', default="op_final_result.csv")
    parser.add_argument('-p', dest='path', default="datasets/")
    parser.add_argument('-tk', dest='topK', action='store_false', default=True)
    #
    # parser.add_argument('-d', dest='problem', default="ML1M/")  # or "coat/" "JD/"
    # parser.add_argument('-t', dest='train', default='ML1M-copy1-train')
    # parser.add_argument('-v', dest='valid', default='ML1M-copy1-valid')
    # parser.add_argument('-te', dest='test', default='ML1M-copy1-test')

    # parser.add_argument('-d', dest='problem', default="Netflix5K5K/")  # or "coat/" "JD/"
    # parser.add_argument('-t', dest='train', default='NF5kUsers5kItemsHalfHalf-copy1-train')
    # parser.add_argument('-v', dest='valid', default='NF5kUsers5kItemsHalfHalf-copy1-valid')
    # parser.add_argument('-te', dest='test', default='NF5kUsers5kItemsHalfHalf-copy1-test')

    # parser.add_argument('-d', dest='problem', default="Amazon-KS/")  # or "coat/" "JD/"
    # parser.add_argument('-t', dest='train', default='Amazon_Kindle_Store-copy1-train')
    # parser.add_argument('-v', dest='valid', default='Amazon_Kindle_Store-copy1-valid')
    # parser.add_argument('-te', dest='test', default='Amazon_Kindle_Store-copy1-test')

    parser.add_argument('-d', dest='problem', default="XING5K5K/")  # or "coat/" "JD/"
    parser.add_argument('-t', dest='train', default='copy2.train')
    parser.add_argument('-v', dest='valid', default='copy2.valid')
    parser.add_argument('-te', dest='test', default='copy2.test')

    parser.add_argument('-m', dest='main_metric', default='NDCG')
    parser.add_argument('-mf', dest='model_folder', default='latent/')  # Model saving folder
    parser.add_argument('-s', dest='seed', type=check_int_positive, default=0)
    parser.add_argument('-gpu', dest='gpu', action='store_false', default=False)

    args = parser.parse_args()

    main(args)

