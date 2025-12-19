import os
import math
import numpy as np
import pandas as pd
from evaluation.metrics import evaluate
from utils.progress import WorkSplitter
from scipy.sparse import lil_matrix, csr_matrix


def execute(train, validation, test, params, model, problem=None, seed=0,
            gpu_on=True, analytical=False, folder='latent', metric='NDCG', is_topK=True):
    progress = WorkSplitter()

    columns = ['model', 'rank', 'lambda1', 'lambda2', 'alpha', 'iter', 'neg_ratio',
               'learning_rate', 'u_batch_size']

    progress.section("\n".join([":".join((str(k), str(params[k]))) for k in columns]))

    df = pd.DataFrame(columns=columns)

    if not os.path.exists(folder):
        os.makedirs(folder)
    if False:
    # if os.path.isfile('{2}/topk_{0}_{1}_{3}_{4}_{5}_{6}.npy'.format(params['model'], params['rank'], folder,
    #                                                                 params['u_batch_size'], params['i_batch_size'],
    #                                                                 params['lambda'], params['learning_rate'])):

        topk_prediction = np.load('{2}/topk_{0}_{1}_{3}_{4}.npy'.format(params['model'], params['rank'], folder,
                                                                                params['lambda'], params['learning_rate'], params['u_batch_size']))
        test_rating_prediction = np.load(
            '{2}/rating_{0}_{1}_{3}_{4}.npy'.format(params['model'], params['rank'], folder,
                                                            params['lambda'], params['learning_rate'], params['u_batch_size']))

    else:
        valid_result, topk_prediction, _, test_rating_prediction, _, _ = model(train,
                                                                          validation,
                                                                          test,
                                                                          u_batch_size=params['u_batch_size'],
                                                                          i_batch_size=params['i_batch_size'],
                                                                          model_name=params['model'],
                                                                          iteration=params['iter'],
                                                                          neg_ratio=params['neg_ratio'],
                                                                          rank=params['rank'],
                                                                          lr=params['learning_rate'],
                                                                          lam1=params['lambda1'],
                                                                          lam2=params['lambda2'],
                                                                          alpha=params['alpha'],
                                                                          seed=seed,
                                                                          problem=problem,
                                                                          gpu_on=gpu_on,
                                                                          metric=metric,
                                                                          topK=params['topK'][-1],
                                                                          is_topK=is_topK,
                                                                          num_users=params['num_users'],
                                                                          num_items=params['num_items'])

        # np.save('{2}/topk_{0}_{1}_{3}_{4}_{5}_{6}'.format(params['model'], params['rank'], folder,
        #                                            params['u_batch_size'], params['i_batch_size'], params['lambda'],
        #                                            params['learning_rate']), topk_prediction)
        # np.save('{2}/rating_{0}_{1}_{3}_{4}_{5}_{6}'.format(params['model'], params['rank'], folder,
        #                                            params['u_batch_size'], params['i_batch_size'], params['lambda'],
        #                                            params['learning_rate']), test_rating_prediction)

    progress.subsection("Evaluation")

    if params['model'] == 'WM-NCF':
        m, n = test.shape
        vir_num_users = int(0.5 * m)
        vir_num_items = int(0.5 * n)
        rows, cols = test.shape
        rows += vir_num_users
        cols += vir_num_items
        temp_matrix = csr_matrix((rows, cols))
        temp_matrix[test.nonzero()] = 1
        test = temp_matrix

    result = evaluate(test_rating_prediction, topk_prediction, test, params['metric'], params['topK'],
                      analytical=analytical, is_topK=True)
    #
    atK = params['topK']
    for k in atK:
        NDCG_result = evaluate(test_rating_prediction, topk_prediction[:, :k], test, ['NDCG'], [k], is_topK=True)
        result['NDCG@{0}'.format(k)] = NDCG_result['NDCG']

    if analytical:
        return result, epoch_para, epoch_users
    else:
        result_dict = params

        for name in result.keys():
            # result_dict[name] = [round(result[name][0], 4), round(result[name][1], 4)]
            result_dict[name] = round(result[name][0], 8)
        result_dict['valid'] = round(valid_result, 8)
        df = df.append(result_dict, ignore_index=True)

        return df

