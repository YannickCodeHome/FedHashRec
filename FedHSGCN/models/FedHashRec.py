import torch
import random
import numpy as np
from tqdm import tqdm
import torch.nn as nn
from scipy.sparse import lil_matrix, csr_matrix

from utils.dataloader import Block
from utils.progress import WorkSplitter
from evaluation.metrics import evaluate
from utils.io import sparse_mx_to_torch_sparse_tensor
import torch.nn.functional as F
from torch_geometric.nn import MessagePassing
from torch_geometric.utils import add_self_loops, degree
from torch_geometric.data import Data
import torch.utils.data as D


class HashRec(MessagePassing):
    def __init__(self):
        super(HashRec, self).__init__(aggr='add')
        self.sign = LBSign.apply


    def forward(self, x, edge_index):
        m = self.propagate(edge_index, x=x)
        counts = torch.bincount(edge_index[0], minlength=x.size()[0])
        counts = counts.unsqueeze(-1)

        p = m / (counts + 1e-12)
        d = (1 + torch.abs(p)) / 2
        sign_m = torch.clamp(m, -1, 1)
        out = torch.mul(d, sign_m)
        out = self.sign(out)
        return out


class LBSign(torch.autograd.Function):
    @staticmethod
    def forward(ctx, input):
        ctx.save_for_backward(input)
        return torch.sign(input)

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output.clamp_(-1, 1)


class Net(torch.nn.Module):
    def __init__(self, num_users, num_items, embed_dim, lamb1=0.01, lamb2=0.01, learning_rate=1e-3, neg_ratio=0, u_batch_size=0, i_batch_size=0, dropout=0, init=None):
        super(Net, self).__init__()
        self.conv1 = HashRec()
        self.conv2 = HashRec()
        self.sign = LBSign.apply
        self.num_users = num_users
        self.num_items = num_items
        self.embed_dim = embed_dim
        self.u_batch_size = u_batch_size
        self.i_batch_size = i_batch_size
        self.lamb1 = lamb1
        self.lamb2 = lamb2
        self.lr = learning_rate
        self.dropout = nn.Dropout(p=dropout)
        self.neg_ratio = neg_ratio
    def forward(self, data, beta=1, trainning=True):
        x, edge_index = data.x, data.edge_index
        h_0 = x
        h = self.sign(x)
        h_1 = self.conv1(h, edge_index)
        h_2 = self.conv2(h_1, edge_index)
        return h_0, h_2

    @staticmethod
    def get_all_batches(num_users, num_items, device):
        r0 = np.arange(num_users)
        r1 = np.arange(num_items)

        out = np.empty((num_users, num_items, 2), dtype=np.dtype(np.int32))
        out[:, :, 0] = r0[:, None]
        out[:, :, 1] = r1

        all_pairs = out.reshape(-1, 2)

        batches = []

        for i in range(int(len(all_pairs) / num_items)):
            ui_pairs = all_pairs[i * num_items: (i + 1) * num_items, :]
            ui_pairs = ui_pairs.astype('int32')

            batches.append(torch.tensor([ui_pairs[:, 0], ui_pairs[:, 1]]).to(device))

        return batches

def fit(matrix_train, matrix_valid, matrix_test, edge_index, num_epoch=500, metric='NDCG', topK=50, is_topK=True, seed=0,
        device=None, gpu_on=True, net_para=[]):
    setup_seed(seed)
    user_num, item_num, rank, lam1, lam2, lr, neg_ratio, u_batch_size, i_batch_size, alpha = net_para
    model = Net(user_num, item_num, rank, lam1, lam2, lr, neg_ratio, u_batch_size, i_batch_size).to(device)
    # optimizer = torch.optim.Adam(self.parameters(), lr=self.lr, weight_decay=self.lamb)
    x = torch.tensor(np.random.normal(scale=1, size=[model.num_users + model.num_items, model.embed_dim]),
                     dtype=torch.float).to(device)
    x.requires_grad = True
    optimizer = torch.optim.Adam([{'params': model.parameters()},
                                  {'params': x}],
                                 lr=model.lr, weight_decay=0)#1e-7
    edge_index = torch.tensor(edge_index, dtype=torch.long)
    data = Data(x=x, edge_index=edge_index.contiguous()).to(device)
    temp_matrix_train = csr_matrix(matrix_train.shape)
    temp_matrix_train[matrix_train.nonzero()] = 1

    valid_user_item_matrix = lil_matrix(matrix_valid)
    valid_user_item_pairs = np.asarray(valid_user_item_matrix.nonzero()).T.astype('int32')
    valid_user_item_pairs = torch.tensor(valid_user_item_pairs).to(device)

    test_user_item_matrix = lil_matrix(matrix_test)
    test_user_item_pairs = np.asarray(test_user_item_matrix.nonzero()).T.astype('int32')
    test_user_item_pairs = torch.tensor(test_user_item_pairs).to(device)

    matrix_train_torch = sparse_mx_to_torch_sparse_tensor(matrix_train).to(device)

    # Build data_loader (block matrix data loader)
    train_loader = Block(model, matrix_train_torch, matrix_train, u_batch_size=model.u_batch_size,
                         i_batch_size=model.i_batch_size, device=device)
    best_result, early_stop, best_topk_prediction, best_rating_prediction, best_test_rating_prediction = 0, 0, None, None, None
    all_batches = model.get_all_batches(model.num_users, model.num_items, device)
    print(model.u_batch_size, model.i_batch_size)
    model.train()
    # Training
    h0 = None
    emb = None
    best_result, early_stop, best_topk_prediction, best_rating_prediction, best_test_rating_prediction = 0, 0, None, None, None
    step_threshold = u_batch_size # 多少个步打印一次loss
    for epoch in tqdm(range(num_epoch)):
        running_loss = 0.0
        # get_train_instances
        for u_batch_idx, users in enumerate(train_loader.User_loader):
            items = torch.arange(model.num_items).to(device)
            pos_and_neg = csr_matrix((model.num_users, model.num_items), dtype=int)
            item_grad = torch.zeros((item_num, rank)).to(device) # the sum of item_grad
            # clients training_process
            for u in users:
                user = int(u)
                user_t = torch.tensor([user]).to(device)
                users_train, items_train, y_train, neg_users_train, neg_items_train, neg_y_train = train_loader.get_batch_2(
                    user_t, items,
                    neg_ratio=model.neg_ratio,
                    device=device)
                # get the pos and neg matrix. we can get the interaction record.
                if users_train.size() == (0,):
                    continue
                pos_neg_user = torch.cat((users_train, neg_users_train),dim=0)
                pos_neg_item = torch.cat((items_train, neg_items_train),dim=0)
                pos_neg_y = torch.cat((y_train, neg_y_train),dim=0)
                pos_and_neg[list(pos_neg_user.cpu().numpy()), list(pos_neg_item.cpu().numpy())] = list(
                    pos_neg_y.cpu().numpy())
                # user begins training
                y_train = y_train.float()
                y_train = torch.clamp(y_train, min=0.0)
                neg_y_train = neg_y_train.float()
                neg_y_train = torch.clamp(neg_y_train, min=0.0)
                # train model
                h0, emb = model(data)
                emb_pos_user = emb[users_train, :]
                emb_neg_user = emb[neg_users_train, :]
                emb_pos_i = emb[items_train + user_num, :]
                emb_neg_i = emb[neg_items_train + user_num, :]
                pre_posui = torch.sum(torch.mul(emb_pos_user, emb_pos_i), dim=1)
                pre_negui = torch.sum(torch.mul(emb_neg_user, emb_neg_i), dim=1)
                prediction = torch.cat((pre_posui, pre_negui))
                label = torch.cat((y_train.float(), neg_y_train.float()), dim=0)
                bce_loss = F.binary_cross_entropy_with_logits(prediction, label)

                h0 = torch.abs(h0)
                uni_users_train = torch.unique(users_train)
                uni_items_train = torch.unique(items_train)
                uni_neg_items_train = torch.unique(neg_items_train)
                h0_user = h0[uni_users_train, :]
                h0_pos_i = h0[uni_items_train + user_num, :]
                h0_neg_i = h0[uni_neg_items_train + user_num, :]
                sign_loss = (1 / 2) * (torch.norm(1 - h0_user) ** 2 + torch.norm(
                    1 - h0_pos_i) ** 2 + torch.norm(1 - h0_neg_i) ** 2) / float(len(users))

                rank_loss = torch.mean(F.relu(torch.sigmoid(pre_negui) - torch.sigmoid(pre_posui) + alpha))
                loss = bce_loss + lam1 * rank_loss + lam2 * sign_loss
                optimizer.zero_grad()
                loss.backward()
                item_grad += x.grad[user_num:].detach().clone()# item_grad不更新
                x.grad[user_num:].zero_()
                optimizer.step() # 只更新user

            item2user = np.array((pos_and_neg != 0).sum(axis=0))[0]
            item2user = torch.tensor(item2user).to(device)
            non_zero_indices = torch.nonzero(item2user).squeeze()
            selected_grad = item_grad[non_zero_indices].clone()
            non_zero_counts = item2user[non_zero_indices].float()
            adjusted_grad = selected_grad / non_zero_counts.view(-1, 1)
            item_grad[non_zero_indices] = adjusted_grad
            x.grad[user_num:] = item_grad
            x.grad[:user_num].zero_()
            optimizer.step() #更新item


        model.eval()
        # Evaluate
        _, emb = model(data, trainning=False)
        # get valid test prediction
        valid_prediction = torch.sum(torch.mul(emb[valid_user_item_pairs[:, 0], :], emb[valid_user_item_pairs[:, 1] + user_num, :]), dim=1)
        if device.type == 'cpu':
            valid_prediction = valid_prediction.detach().numpy()
        else:
            valid_prediction = valid_prediction.detach().cpu().numpy()

        all_prediction = []
        for step in range(len(all_batches)):
            vector_predict = torch.mm(emb[all_batches[step][0][0], :].unsqueeze(1).t(), emb[all_batches[step][1] + user_num, :].t())
            vector_predict = vector_predict.squeeze()
            if device.type == 'cpu':
                vector_predict = vector_predict.detach().numpy()
            else:
                vector_predict = vector_predict.detach().cpu().numpy()
            all_prediction.append(vector_predict)

        all_prediction = np.vstack(all_prediction) + -99999. * temp_matrix_train
        all_prediction = torch.tensor(all_prediction).to(device)
        _, topk_prediction = torch.topk(all_prediction, topK, largest=True, sorted=True)
        if device.type == 'cpu':
            topk_prediction = topk_prediction.detach().numpy()
        else:
            topk_prediction = topk_prediction.detach().cpu().numpy()

        valid_result = evaluate(valid_prediction, topk_prediction, matrix_valid, [metric], [topK], is_topK=is_topK)
        test_rating_prediction = torch.sum(torch.mul(emb[test_user_item_pairs[:, 0], :], emb[test_user_item_pairs[:, 1] + user_num, :]), dim=1)
        if device.type == 'cpu':
            test_rating_prediction = test_rating_prediction.detach().numpy()
        else:
            test_rating_prediction = test_rating_prediction.detach().cpu().numpy()

        print('valid NDCG ' + str(valid_result[metric][0]))
        if valid_result[metric][0] > best_result:
            best_result = valid_result[metric][0]
            best_topk_prediction, best_rating_prediction, best_test_rating_prediction = topk_prediction, valid_prediction, test_rating_prediction
            best_h0, best_emb = h0, emb
            print("best time\n")
            early_stop = 0

        else:
            early_stop += 1
            if early_stop > 50:
                break
    return best_result, best_topk_prediction, best_rating_prediction, best_test_rating_prediction, best_h0, best_emb

def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True

def get_edge_index_from_csr(csr, offset=0):
    row, col = csr.nonzero()
    edge_index = np.vstack((row, col + offset))
    return edge_index

def add_neg_samples(interaction_matrix_csr, p):
    positive_count = interaction_matrix_csr.nnz

    negative_count = int(positive_count * p)

    rows, cols = interaction_matrix_csr.shape
    all_indices = np.arange(rows * cols)
    nonzero_positions = interaction_matrix_csr.nonzero()
    zero_mask = np.ones(rows * cols, dtype=bool)
    zero_mask[np.ravel_multi_index(nonzero_positions, interaction_matrix_csr.shape)] = False
    zero_positions = np.unravel_index(all_indices[zero_mask], interaction_matrix_csr.shape)

    negative_indices = np.random.choice(all_indices[zero_mask], size=negative_count, replace=False)
    negative_positions = np.unravel_index(negative_indices, interaction_matrix_csr.shape)

    updated_matrix = interaction_matrix_csr.copy()
    updated_matrix[negative_positions] = 1

    return updated_matrix

def add_negative_samples_per_user(interaction_matrix_csr, p):
    rows, cols = interaction_matrix_csr.shape
    updated_matrix = interaction_matrix_csr.copy()

    for user_id in range(rows):
        positive_items = interaction_matrix_csr[user_id].nonzero()[1]
        positive_count = len(positive_items)

        if positive_count == 0:
            continue 

        negative_count = int(positive_count * p)

        all_items = set(range(cols))
        interacted_items = set(positive_items)
        non_interacted_items = list(all_items - interacted_items)

        if len(non_interacted_items) < negative_count:
            selected_negatives = non_interacted_items
        else:
            selected_negatives = np.random.choice(non_interacted_items, size=negative_count, replace=False)

        updated_matrix[user_id, list(selected_negatives)] = 1

    return updated_matrix

def fedhsgcn(matrix_train, matrix_valid, matrix_test, iteration=500, seed=0, metric='NDCG',
    topK=50, is_topK=True, n_trials=100, gpu_on=True, problem=None, searcher='grid', rank=50, u_batch_size=100,
    i_batch_size=2000, lam1=0.01, lam2=0.01, alpha=0, lr=0.001, neg_ratio=0.5, **unused):
    progress = WorkSplitter()

    progress.section("FedHSGCN: Set the random seed")
    setup_seed(seed)

    progress.section("FedHSGCN: Training") 0.5)
    user_num, item_num = matrix_input.shape

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    train_edge_index = get_edge_index_from_csr(matrix_train, user_num)
    train_edge_index = np.hstack((train_edge_index, train_edge_index[[1, 0], :]))



    net_para = [user_num, item_num, rank, lam1, lam2, lr, neg_ratio, u_batch_size, i_batch_size, alpha]

    valid_result, topk_prediction, rating_prediction, test_rating_prediction, h0, emb = fit(
        matrix_train=matrix_input,
        matrix_valid=matrix_valid,
        matrix_test=matrix_test,
        edge_index=train_edge_index,
        num_epoch=iteration,
        metric=metric,
        topK=topK,
        is_topK=is_topK,
        seed=seed,
        device=device,
        gpu_on=gpu_on,
        net_para=net_para)

    return valid_result, topk_prediction, rating_prediction, test_rating_prediction, h0, emb
