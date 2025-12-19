import os
import yaml
import stat
import pickle
import numpy as np
import pandas as pd
from os import listdir
from ast import literal_eval
from os.path import isfile, join
from scipy.sparse import csr_matrix
from scipy.sparse import save_npz, load_npz
import torch

def chunked_matmul(A, B, chunk_size=512):
    m, n = A.shape
    _, p = B.shape
    result = torch.zeros((m, p), device=A.device)
    for i in range(0, m, chunk_size):
        for j in range(0, p, chunk_size):
            chunk_A = A[i:i+chunk_size, :]
            chunk_B = B[:, j:j+chunk_size]
            result[i:i+chunk_size, j:j+chunk_size] = torch.mm(chunk_A, chunk_B)
    return result

def matrix_mul(A, B):
    m, n = A.shape
    _, p = B.shape
    result = torch.zeros((m, p), device=A.device)
    for i in range(0,m):
        A_i = A[i, :]
        for j in range(0,p):
            B_j = B[j, :]
            tmp = torch.sum(torch.mul(A_i, B_j), dim=1)
            result[i,j] = tmp
    return result

def load_pandas(path, name, sep, df_name, value_name, shape=None):
    df = pd.read_csv(path + name, sep=sep)
    rows = df[df_name[0]]
    cols = df[df_name[1]]
    if value_name is not None:
        values = df[value_name]
    else:
        values = [1]*len(rows)

    if shape:
        return csr_matrix((values, (rows, cols)), shape=shape)
    else:
        return csr_matrix((values, (rows, cols)), shape=(rows.max() + 1, cols.max() + 1))


def load_pandas_without_names(path, name, sep, df_name, value_name, shape=None):
    df = pd.read_csv(path + name, sep=sep, header=None, names=df_name)
    rows = df[df_name[0]]
    cols = df[df_name[1]]
    if value_name is not None:
        values = df[value_name]
    else:
        values = [1]*len(rows)

    if shape:
        return csr_matrix((values, (rows, cols)), shape=shape)
    else:
        return csr_matrix((values, (rows, cols)), shape=(rows.max() + 1, cols.max() + 1))


def save_numpy(matrix, path, model):
    save_npz('{0}{1}'.format(path, model), matrix)


def save_array(array, path, model):
    np.save('{0}{1}'.format(path, model), array)


def load_numpy(path, name):
    return load_npz(path+name).tocsr()

def  get_folder():
    return './logs/results/'

def write_info(info=''):
    file_name = './logs/results/reproduce_epoch_tune.txt'
    with open(file_name, "a") as f:
        f.write(f"{info}\n")
        f.close()

def save_ndcg(model_name, epoch, ndcg):
    file_name = './logs/results/reproduce_epoch_tune.txt'
    with open(file_name, "a") as f:
        f.write(f"Info:\t{model_name}\tEpoch: \t{epoch}\tNDCG50: \t{str(ndcg)}\n")
        f.close()


def rec_time(info):
    file_name = './logs/time.txt'
    model, dataset, t = info
    with open(file_name, "a") as f:
        f.write(f"model name is {model}\t dataset is {dataset}\ttime {t}\n")
        f.close()
def load_txt(path, name):
    data = np.loadtxt(path + name, dtype=int, delimiter=' ')
    num_user = np.max(data[:, 0])
    num_item = np.max(data[:, 1])
    # num_user = 943
    # num_item = 1674
    csr = csr_matrix((num_user, num_item), dtype=int)
    uids, iids = zip(*data)
    uids = np.array(uids) - 1
    iids = np.array(iids) - 1
    csr[uids, iids] = 1
    return csr
def get_n_m(problem):
    if problem[:-1] == 'Movielens100K':
        train = 'ML100K-copy1-train'
    if problem[:-1] == 'ML1M':
        train = 'ML1M-copy1-train'
    if problem[:-1] == 'Netflix2K2K':
        train = 'Netflix-copy1-train'
    filepath = 'datax/' + problem + train
    data = np.loadtxt(filepath, dtype=int, delimiter=' ')
    n = np.max(data[:, 0])
    m = np.max(data[:, 1])
    return n, m


def load_txt1(path, name, num_user, num_item):
    data = np.loadtxt(path + name, dtype=int, delimiter=' ')
    csr = csr_matrix((num_user, num_item), dtype=int)
    uids, iids = zip(*data)
    uids = np.array(uids) - 1
    iids = np.array(iids) - 1
    csr[uids, iids] = 1
    return csr


def load_dataframe_csv(path, name):
    return pd.read_csv(path+name)


def save_dataframe_csv(df, path, name):
    df.to_csv(path+name, index=False)
# , mode='a'

def find_best_hyperparameters(folder_path, meatric, scene='r'):
    csv_files = [join(folder_path, f) for f in listdir(folder_path)
                 if isfile(join(folder_path, f)) and f.endswith('tuning_'+scene+'.csv') and not f.startswith('final')]
    best_settings = []
    for record in csv_files:
        df = pd.read_csv(record)
        df[meatric+'_Score'] = df[meatric].map(lambda x: literal_eval(x)[0])
        best_settings.append(df.loc[df[meatric+'_Score'].idxmax()].to_dict())

    df = pd.DataFrame(best_settings).drop(meatric+'_Score', axis=1)

    return df


def find_single_best_hyperparameters(folder_path, meatric):
    df = pd.read_csv(folder_path)
    df[meatric + '_Score'] = df[meatric].map(lambda x: literal_eval(x)[0])
    best_settings = df.loc[df[meatric + '_Score'].idxmax()].to_dict()

    return best_settings


def save_dataframe_latex(df, path, model):
    with open('{0}{1}_parameter_tuning.tex'.format(path, model), 'w') as handle:
        handle.write(df.to_latex(index=False))


def load_csv(path, name, shape=(1010000, 2262292)):
    data = np.genfromtxt(path + name, delimiter=',')
    matrix = csr_matrix((data[:, 2], (data[:, 0], data[:, 1])), shape=shape)
    save_npz(path + "rating.npz", matrix)
    return matrix


def save_pickle(path, name, data):
    with open('{0}/{1}.pickle'.format(path, name), 'wb') as handle:
        pickle.dump(data, handle, protocol=pickle.HIGHEST_PROTOCOL)


def load_pickle(path, name):
    with open('{0}/{1}.pickle'.format(path, name), 'rb') as handle:
        data = pickle.load(handle)

    return data


def load_yaml(path, key='parameters'):
    with open(path, 'r') as stream:
        try:
            return yaml.safe_load(stream)[key]
        except yaml.YAMLError as exc:
            print(exc)


def get_file_names(folder_path, extension='.yml'):
    return [f for f in listdir(folder_path) if isfile(join(folder_path, f)) and f.endswith(extension)]


def write_file(folder_path, file_name, content, exe=False):
    full_path = folder_path+'/'+file_name
    with open(full_path, 'w') as the_file:
        the_file.write(content)

    if exe:
        st = os.stat(full_path)
        os.chmod(full_path, st.st_mode | stat.S_IEXEC)


def sparse_mx_to_torch_sparse_tensor(sparse_mx):
    """Convert a scipy sparse matrix to a torch sparse tensor."""
    sparse_mx = sparse_mx.tocoo()
    indices = torch.from_numpy(
        np.vstack((sparse_mx.row, sparse_mx.col)).astype(np.int64))
    values = torch.from_numpy(sparse_mx.data)
    shape = torch.Size(sparse_mx.shape)
    return torch.sparse.FloatTensor(indices, values, shape)
