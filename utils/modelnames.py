from models.HSGCN import hsgcn
from models.HSGCN_h import hsgcn_h
from models.FedHSGCN import fedhsgcn
from models.same_HSGCN import samehsgcn
# from models.HSGCN_t1 import hsgcn_t1
# from models.HSGCN_t2 import hsgcn_t2
from models.HSGCN_Probability import hsgcn_prob
from models.HSGCN_Probability_F import hsgcn_prob_f
# from models.HSGCN_similarity import hsgcn_similarity
from models.LightGCN import lightgcn
from models.HashRec import hashrec
from models.HashRec_E import hashrec_e
from models.HashRec_noL import hashrec_nol
from models.de_HSGCN import de_hsgcn
from models.MF import mf
from models.DCF import dcf
from models.LSH import lsh
# from models.LightGCN_t1 import lightgcn_t1
# from models.LightGCN_t2 import lightgcn_t2
# from models.LightGCN_t3 import lightgcn_t3
# from models.LightGCN_t4 import lightgcn_t4

models = {
    "HSGCN": hsgcn,
    "HSGCN_h": hsgcn_h,
    "FedHSGCN": fedhsgcn,
    "sameHSGCN": samehsgcn,
    # "HSGCN_t1": hsgcn_t1,
    # "HSGCN_t2": hsgcn_t2,
    "DCF": dcf,
    "LSH": lsh,
    "HashRec_E": hashrec_e,
    "HashRec": hashrec,
    "de_HashRec": de_hsgcn,
    "HashRec_noL": hashrec_nol,
    # "HSGCN_similarity": hsgcn_similarity,
    "LightGCN": lightgcn,
    "MF": mf,
    # "LightGCN_t1": lightgcn_t1,
    # "LightGCN_t2": lightgcn_t2,
    # "LightGCN_t3": lightgcn_t3,
    # "LightGCN_t4": lightgcn_t4,
}

