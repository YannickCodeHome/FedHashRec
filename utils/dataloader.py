import copy
import random
from scipy.sparse import csr_matrix
import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np


class Loader_list(Dataset): 
    def __init__(self, lst):
        self.lst = lst
    
    def __getitem__(self, index):
        return self.lst[index]

    def __len__(self):
        return len(self.lst)


class Block:
    def __init__(self, model, mat, matrix_train, u_batch_size=1000, i_batch_size=1000, device='cuda'):
        u_batch_size = int(u_batch_size)
        i_batch_size = int(i_batch_size)
        self.mat = mat
        self.matrix_train = matrix_train

        self.User_loader = DataLoader(Loader_list(torch.arange(model.num_users).to(device)), batch_size=u_batch_size,
                                      shuffle=True, num_workers=0)
        # self.User_loader = DataLoader(Loader_list(torch.tensor(pos_users).to(device)), batch_size=u_batch_size,
        #                               shuffle=True, num_workers=0)
        # self.Item_loader = DataLoader(Loader_list(torch.arange(self.n_items).to(device)), batch_size=i_batch_size,
        #                               shuffle=True, num_workers=0)


    def get_batch(self, batch_user, batch_item, device='cuda'):
        index_row = np.isin(self.mat._indices()[0].cpu().numpy(), batch_user.cpu().numpy())
        index_col = np.isin(self.mat._indices()[1].cpu().numpy(), batch_item.cpu().numpy())
        index = torch.tensor(np.where(index_row * index_col)[0]).to(device)
        return self.mat._indices()[0][index], self.mat._indices()[1][index], self.mat._values()[index]

    def get_batch_3(self, batch_user, batch_item, neg_ratio=0.5, device='cuda', emb=None):
        index_row = np.isin(self.mat._indices()[0].cpu().numpy(), batch_user.cpu().numpy())
        index_col = np.isin(self.mat._indices()[1].cpu().numpy(), batch_item.cpu().numpy())
        index = torch.tensor(np.where(index_row * index_col)[0]).to(device)
        users_train = self.mat._indices()[0][index].tolist()
        items_train = self.mat._indices()[1][index].tolist()
        y_train = self.mat._values()[index].tolist()
        # negative sample
        # neg_ratio = 0.5
        batch_pos_len = len(users_train)
        # N is the original size of negative samples for each user in the traditional negative sampling methods
        N = self.n_items - batch_pos_len
        neg_num_batch2 = max(int(neg_ratio * batch_pos_len), 5) * 5
        pool_num = max(int(neg_ratio * N * 0.1), 20)
        item_emb = emb['item_embedding.weight']
        pos_vec = torch.sum(torch.stack([item_emb[i] for i in items_train]), dim=0) / len(items_train)
        pos_vec = pos_vec.unsqueeze(0)
        sim_scores = torch.nn.functional.cosine_similarity(item_emb, pos_vec)
        sorted_indexes = torch.argsort(sim_scores, descending=True)
        sorted_indexes = sorted_indexes.tolist()
        negative_items = [x for x in sorted_indexes if x not in items_train][:neg_num_batch2]
        # negative_items = [x for x in sorted_indexes if x not in items_train][:4*pool_num]
        flag = True
        if len(negative_items) > pool_num:
            flag = False
        neg_item_ii = np.random.choice(negative_items, size=pool_num, replace=flag).tolist()
        user_emb = emb['user_embedding.weight'][users_train[0]].unsqueeze(0)
        sim_scores = torch.nn.functional.cosine_similarity(item_emb, user_emb)
        sorted_indexes = torch.argsort(sim_scores, descending=True)
        sorted_indexes = sorted_indexes.tolist()
        negative_items = [x for x in sorted_indexes if x not in items_train][:neg_num_batch2]
        # negative_items = [x for x in sorted_indexes if x not in items_train][:4 * pool_num]
        flag = True
        if len(negative_items) > pool_num:
            flag = False
        neg_item_ui = np.random.choice(negative_items, size=pool_num, replace=flag).tolist()
        neg_item = list(set(neg_item_ii) | set(neg_item_ui))
        flag = True
        if len(neg_item) > pool_num:
            flag = False
        neg_item = np.random.choice(neg_item, size=pool_num, replace=flag).tolist()
        sample_size = len(users_train) + len(neg_item)

        users_train = np.random.choice(batch_user.cpu().numpy(), size=sample_size)
        items_train.extend(neg_item)
        neg_y_train = [0] * len(neg_item)
        y_train.extend(neg_y_train)

        users_train = torch.tensor(users_train).to(device)
        items_train = torch.tensor(items_train).to(device)
        y_train = torch.tensor(y_train).to(device)

        # csr_neg_matrix = csr_matrix((neg_y_train, (neg_users_train, neg_items_train)))

        return users_train, items_train, y_train

    def get_batch_2(self, batch_user, batch_item, neg_ratio=0.5, device='cuda'):
        index_row = np.isin(self.mat._indices()[0].cpu().numpy(), batch_user.cpu().numpy())
        index_col = np.isin(self.mat._indices()[1].cpu().numpy(), batch_item.cpu().numpy())
        index = torch.tensor(np.where(index_row * index_col)[0]).to(device)
        users_train = self.mat._indices()[0][index].tolist()
        items_train = self.mat._indices()[1][index].tolist()
        y_train = self.mat._values()[index].tolist()
        # negative sample
        batch_pos_len = len(users_train)

        neg_num = max(int(neg_ratio * batch_pos_len), 1)
        neg_users_train = np.random.choice(batch_user.cpu().numpy(), size=neg_num * 5)
        neg_items_train = np.random.choice(batch_item.cpu().numpy(), size=neg_num * 5)
        tmp = np.array(self.matrix_train[neg_users_train, neg_items_train])
        # The index of the element with a score of 0 in tmp
        tmp2 = np.where(tmp == 0)[1]
        # If the negative sample index meets the conditions, select the first neg_num number in tmp2
        neg_index = tmp2[: min(len(tmp2), neg_num)]

        neg_users_train = neg_users_train[neg_index]
        neg_items_train = neg_items_train[neg_index]
        neg_y_train = tmp.reshape(-1)[neg_index]

        # users_train.extend(neg_users_train)
        # items_train.extend(neg_items_train)
        # y_train.extend(neg_y_train)

        users_train = torch.tensor(users_train).to(device)
        items_train = torch.tensor(items_train).to(device)
        y_train = torch.tensor(y_train).to(device)
        neg_users_train = torch.tensor(neg_users_train).to(device)
        neg_items_train = torch.tensor(neg_items_train).to(device)
        neg_y_train = torch.tensor(neg_y_train).to(device)

        # csr_neg_matrix = csr_matrix((neg_y_train, (neg_users_train, neg_items_train)))

        return users_train, items_train, y_train, neg_users_train, neg_items_train, neg_y_train

    def get_batch_4(self, batch_user, batch_item, neg_ratio=0.5, device='cuda'):
        index_row = np.isin(self.mat._indices()[0].cpu().numpy(), batch_user.cpu().numpy())
        index_col = np.isin(self.mat._indices()[1].cpu().numpy(), batch_item.cpu().numpy())
        index = torch.tensor(np.where(index_row * index_col)[0]).to(device)
        users_train = self.mat._indices()[0][index].tolist()
        items_train = self.mat._indices()[1][index].tolist()
        y_train = self.mat._values()[index].tolist()
        # negative sample
        batch_pos_len = len(users_train)

        neg_num = max(int(neg_ratio * batch_pos_len), 1)
        neg_users_train = np.random.choice(batch_user.cpu().numpy(), size=neg_num * 5)
        neg_items_train = np.random.choice(batch_item.cpu().numpy(), size=neg_num * 5)
        tmp = np.array(self.matrix_train[neg_users_train, neg_items_train])
        # The index of the element with a score of 0 in tmp
        tmp2 = np.where(tmp == 0)[1]
        # If the negative sample index meets the conditions, select the first neg_num number in tmp2
        neg_index = tmp2[: min(len(tmp2), neg_num)]

        neg_users_train = neg_users_train[neg_index]
        neg_items_train = neg_items_train[neg_index]
        neg_y_train = tmp.reshape(-1)[neg_index]

        users_train.extend(neg_users_train)
        items_train.extend(neg_items_train)
        y_train.extend(neg_y_train)

        users_train = torch.tensor(users_train).to(device)
        items_train = torch.tensor(items_train).to(device)
        y_train = torch.tensor(y_train).to(device)
        # neg_users_train = torch.tensor(neg_users_train).to(device)
        # neg_items_train = torch.tensor(neg_items_train).to(device)
        # neg_y_train = torch.tensor(neg_y_train).to(device)

        # csr_neg_matrix = csr_matrix((neg_y_train, (neg_users_train, neg_items_train)))

        return users_train, items_train, y_train

