## clustering twice to get the init prototype

import numpy as np
import pandas as pd
import argparse
import os
import torch
import time
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

from utils.utils import *
from datasets.dataset_generic_npy import get_split_loader, Generic_MIL_Dataset

os.environ["CUDA_VISIBLE_DEVICES"] = "3"

# testing = args.testing, weighted = args.weighted_sample

parser = argparse.ArgumentParser(description='Configurations for WSI Training')
parser.add_argument('--data_root_dir', type=str, default=None, 
                    help='data directory')
parser.add_argument('--label_frac', type=float, default=1.0,
                    help='fraction of training labels (default: 1.0)')
parser.add_argument('--seed', type=int, default=1, 
                    help='random seed for reproducible experiment (default: 1)')
parser.add_argument('--k', type=int, default=10, help='number of folds (default: 10)')
# parser.add_argument('--results_dir', default='./results', 
#                     help='results directory (default: ./results), load the checkpoint from result directory')
parser.add_argument('--split_dir', type=str, default=None, 
                    help='manually specify the set of splits to use, ' 
                    +'instead of infering from the task and label_frac argument (default: None)')
parser.add_argument('--model_type', type=str, choices=['wsod', 'wsod_nic','wsod_nic_single','nicwss',
'clam_sb', 'clam_mb', 'pmil', 'opmil', 'PAMIL'], 
                    default='wsod_nic', 
                    help='type of model (default: clam_sb, clam w/ single attention branch)')
parser.add_argument('--weighted_sample', action='store_true', default=False, help='enable weighted sampling')
parser.add_argument('--testing', action='store_true', default=False, help='debugging tool')
# parser.add_argument('--exp_code', type=str, help='experiment code for saving results')
parser.add_argument('--task', type=str)
parser.add_argument('--fea_dim', type=int, default=1024,
                    help='the original dimensions of patch embedding')
parser.add_argument('--k_start', type=int, default=-1, help='start fold (default: -1, last fold)')
parser.add_argument('--k_end', type=int, default=-1, help='end fold (default: -1, first fold)')
parser.add_argument('--subtyping', action='store_true', default=False, 
                    help='subtyping problem')

# special for Clustering
parser.add_argument('--num_clusters', type=int, default=8,
                    help='the number of clusters')
parser.add_argument('--num_protos', type=int, default=8, help='the number of protos')


### Class balancing arguments 
parser.add_argument('--balance_classes', action='store_true', default=False,
                    help='Enable class balancing to achieve specified sample counts for each class')
parser.add_argument('--target_ratio_0', type=float, default=0.5,
                    help='Target ratio for class 0 (default: 0.5 for 1:1 balanced)')
parser.add_argument('--target_ratio_1', type=float, default=0.5,
                    help='Target ratio for class 1 (default: 0.5 for 1:1 balanced)')
parser.add_argument('--target_samples_0', type=int, default=None,
                    help='Fixed number of samples for class 0 (overrides ratio if specified)')
parser.add_argument('--target_samples_1', type=int, default=None,
                    help='Fixed number of samples for class 1 (overrides ratio if specified)')
parser.add_argument('--target_samples_2', type=int, default=None,
                    help='Fixed number of samples for class 2 (overrides ratio if specified)')
parser.add_argument('--target_samples_3', type=int, default=None,
                    help='Fixed number of samples for class 3 (overrides ratio if specified)')

### Label-based class balancing arguments (more intuitive)
parser.add_argument('--target_samples_nilm', type=int, default=None,
                    help='Fixed number of samples for NILM class (cervical dataset)')
parser.add_argument('--target_samples_hsil', type=int, default=None,
                    help='Fixed number of samples for HSIL class (cervical dataset)')
parser.add_argument('--target_samples_lsil', type=int, default=None,
                    help='Fixed number of samples for LSIL class (cervical dataset)')
parser.add_argument('--target_samples_scc', type=int, default=None,
                    help='Fixed number of samples for SCC class (cervical dataset)')
parser.add_argument('--target_samples_abnormal', type=int, default=None,
                    help='Fixed number of samples for abnormal class (cervical_nilm_binary)')
parser.add_argument('--target_samples_normal', type=int, default=None,
                    help='Fixed number of samples for normal class (cervical_nilm_binary)')

### Multi-Head Attention specific
parser.add_argument('--use_multihead', action='store_true', default=False,
                    help='Use Multi-Head Attention instead of single-head attention')
parser.add_argument('--n_heads', type=int, default=4,
                    help='Number of attention heads for Multi-Head Attention (default: 4)')
parser.add_argument('--head_specialization', type=str, 
                    choices=['global', 'local', 'mixed', 'custom', 'pathology', 'spatial', 'diagnostic'], 
                    default=None,
                    help='Head specialization strategy: pathology (nuclear/cytoplasm/boundary/tissue), spatial (fine/neighbor/medium/global), diagnostic (abnormal/chromatin/density/background)')
parser.add_argument('--head_temperatures', nargs='+', type=float, default=None,
                    help='Temperature per head (controls attention sharpness). Example: --head_temperatures 1.0 0.5 2.0 1.5')

args = parser.parse_args()
device=torch.device("cuda" if torch.cuda.is_available() else "cpu")



# creat split dir
if args.split_dir is None:
    args.split_dir = os.path.join('splits', args.task+'_{}'.format(int(args.label_frac*100)))
else:
    args.split_dir = os.path.join('splits', args.split_dir)

print('split_dir: ', args.split_dir)
os.makedirs(args.split_dir, exist_ok=True)
assert os.path.isdir(args.split_dir)

# # create result dir
# args.results_dir = os.path.join(args.results_dir, str(args.exp_code) + '_s{}'.format(args.seed))
# if not os.path.isdir(args.results_dir):
#     os.mkdir(args.results_dir)

def seed_torch(seed=42):
    import random
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device.type == 'cuda':
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed) # if you are using multi-GPU.
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

def preprocess_features(npdata, pca):
    """Preprocess an array of features.
    Args:
        npdata (np.array N * ndim): features to preprocess
        pca (int): dim of output
    Returns:
        np.array of dim N * pca: data PCA-reduced, whitened and L2-normalized
    """
    _, ndim = npdata.shape
    if npdata.dtype != np.float32:
        npdata = npdata.astype(np.float32, copy=False)

    if np.any(np.isnan(npdata)):
        raise Exception("nan occurs")
    if pca not in (-1, None) and pca > 0 and pca < ndim:
        print("\nPCA from dim {} to dim {}".format(ndim, pca))
        pca_model = PCA(n_components=pca, whiten=True, random_state=0)
        npdata = pca_model.fit_transform(npdata)
        npdata = np.asarray(npdata, dtype=np.float32)
    if np.any(np.isnan(npdata)):
        percent = np.isnan(npdata).sum().item() / float(np.size(npdata)) * 100
        if percent > 0.1:
            raise Exception(
                "More than 0.1% nan occurs after pca, percent: {}%".format(
                    percent))
        else:
            npdata[np.isnan(npdata)] = 0.
    # L2 normalization
    row_sums = np.linalg.norm(npdata, axis=1)

    npdata = npdata / (row_sums[:, np.newaxis] + 1e-10)

    return npdata

def run_kmeans(x, nmb_clusters, verbose=False, seed=None):
    """Runs k-means clustering using sklearn.
    Args:
        x: data
        nmb_clusters (int): number of clusters
    Returns:
        list: ids of data in each cluster
    """
    # sklearn implementation of k-means
    kmeans = KMeans(
        n_clusters=nmb_clusters,
        n_init=10,
        max_iter=300,
        random_state=seed if seed is not None else np.random.randint(1234),
        verbose=1 if verbose else 0,
    )
    labels = kmeans.fit_predict(x)
    return labels.tolist()

class Kmeans:

    def __init__(self, k, pca_dim=256):
        self.k = k
        self.pca_dim = pca_dim

    def cluster(self, feat, verbose=False, seed=None):
        """Performs k-means clustering.
            Args:
                x_data (np.array N * dim): data to cluster
        """
        end = time.time()

        # PCA-reducing, whitening and L2-normalization
        xb = preprocess_features(feat, self.pca_dim)

        # cluster the data
        I = run_kmeans(xb, self.k, verbose, seed)
        self.labels = np.array(I)
        if verbose:
            print('k-means time: {0:.0f} s'.format(time.time() - end))

    
def reduce(args, bag_feats, k, cur):
    '''
    feats:bag feature tensor,[N,D]
    k: number of clusters
    shift: number of cov interpolation
    '''
    bag_prototypes = None
    for c in range(args.n_classes):
        prototypes = []
        semantic_shifts = []
        feats = bag_feats[c].cpu().numpy()
        
        kmeans = Kmeans(k=k, pca_dim=-1)
        kmeans.cluster(feats, seed=66)  # for reproducibility
        assignments = kmeans.labels.astype(np.int64)
        # compute the centroids for each cluster
        centroids = np.array([np.mean(feats[assignments == i], axis=0)
                            for i in range(k)])

        # compute covariance matrix for each cluster
        covariance = np.array([np.cov(feats[assignments == i].T)
                            for i in range(k)])

        prototypes.append(centroids)
        prototypes = np.array(prototypes)
        prototypes =  prototypes.reshape(-1, args.bag_fea_dim)
        print(prototypes.shape)
        prototypes = np.expand_dims(prototypes, axis=0)
        if bag_prototypes is None:
            bag_prototypes = prototypes
        else:
            bag_prototypes = np.concatenate((bag_prototypes, prototypes), axis=0)
            
    os.makedirs(f'datasets_deconf/{args.task}_{cur}', exist_ok=True)
    print(f'datasets_deconf/{args.task}_{cur}/train_bag_cls_agnostic_feats_proto_{k}.npy')
    np.save(f'datasets_deconf/{args.task}_{cur}/train_bag_cls_agnostic_feats_proto_{k}.npy', bag_prototypes)

    del feats



def main(args):
    # define dataset
    print('Define the dataset...', end=' ')
    if args.task == 'renal_subtype_yfy':
        args.n_classes=3
        if args.model_type in ['PAMIL']:
            dataset = Generic_MIL_Dataset(csv_path = 'dataset_csv/renal_subtyping_yfy_npy.csv',
                data_dir = os.path.join(args.data_root_dir),
                data_mag = '0_1024',
                shuffle = False, 
                seed = 10, 
                print_info = True,
                label_dict = {'ccrcc':0, 'prcc':1, 'chrcc':2},
                patient_strat= False,
                ignore=[])
    elif args.task == 'renal_subtype':
        args.n_classes=3
        if args.model_type in ['PAMIL']:
            dataset = Generic_MIL_Dataset(csv_path = 'dataset_csv/renal_subtyping_npy.csv',
                data_dir = os.path.join(args.data_root_dir),
                data_mag = '1_512',
                shuffle = False, 
                seed = 10, 
                print_info = True,
                label_dict = {'ccrcc':0, 'prcc':1, 'chrcc':2},
                patient_strat= False,
                ignore=[])
                
    elif args.task == 'lung_subtype':
        args.n_classes=2
        if args.model_type in ['PAMIL']:
            dataset = Generic_MIL_Dataset(csv_path = 'dataset_csv/lung_subtyping_npy.csv',
                data_dir = os.path.join(args.data_root_dir),
                data_mag = '1_512',
                shuffle = False, 
                seed = 10, 
                print_info = True,
                label_dict = {'luad':0, 'lusc':1},
                patient_strat= False,
                ignore=[])
    elif args.task == 'cervical_subtype':
        args.n_classes=4  # 4クラス分類に変更
        if args.model_type in ['PAMIL']:
            # Set up target samples or ratio for 4-class balancing if balance_classes is enabled
            target_ratio = None
            target_samples = None
            
            if args.balance_classes:
                # Check label-based arguments first (more intuitive)
                if any([args.target_samples_nilm is not None, args.target_samples_hsil is not None, 
                       args.target_samples_lsil is not None, args.target_samples_scc is not None]):
                    target_samples = {}
                    if args.target_samples_nilm is not None:
                        target_samples[0] = args.target_samples_nilm  # NILM -> class 0
                        print(f"Using fixed sample count for NILM: {args.target_samples_nilm}")
                    if args.target_samples_hsil is not None:
                        target_samples[1] = args.target_samples_hsil  # HSIL -> class 1
                        print(f"Using fixed sample count for HSIL: {args.target_samples_hsil}")
                    if args.target_samples_lsil is not None:
                        target_samples[2] = args.target_samples_lsil  # LSIL -> class 2
                        print(f"Using fixed sample count for LSIL: {args.target_samples_lsil}")
                    if args.target_samples_scc is not None:
                        target_samples[3] = args.target_samples_scc  # SCC -> class 3
                        print(f"Using fixed sample count for SCC: {args.target_samples_scc}")
                # Fallback to class number-based arguments
                elif any([args.target_samples_0 is not None, args.target_samples_1 is not None, 
                         args.target_samples_2 is not None, args.target_samples_3 is not None]):
                    target_samples = {}
                    if args.target_samples_0 is not None:
                        target_samples[0] = args.target_samples_0
                        print(f"Using fixed sample count for class 0 (NILM): {args.target_samples_0}")
                    if args.target_samples_1 is not None:
                        target_samples[1] = args.target_samples_1
                        print(f"Using fixed sample count for class 1 (HSIL): {args.target_samples_1}")
                    if args.target_samples_2 is not None:
                        target_samples[2] = args.target_samples_2
                        print(f"Using fixed sample count for class 2 (LSIL): {args.target_samples_2}")
                    if args.target_samples_3 is not None:
                        target_samples[3] = args.target_samples_3
                        print(f"Using fixed sample count for class 3 (SCC): {args.target_samples_3}")
                else:
                    # Use equal distribution for 4 classes
                    target_ratio = {0: 1/4, 1: 1/4, 2: 1/4, 3: 1/4}
                    print(f"Using class balancing with equal distribution: {target_ratio}")
                    
            dataset = Generic_MIL_Dataset(csv_path = 'dataset_csv/cervical_subtyping_npy.csv',
                data_dir = os.path.join(args.data_root_dir, 'patch_features'),  # patch_featuresディレクトリを追加
                data_mag = '20x',  # 実際のファイル名に合わせて変更
                shuffle = False, 
                seed = 10, 
                print_info = True,
                label_dict = {0:0, 1:1, 2:2, 3:3},  # 4クラス対応: 0=NILM, 1=HSIL, 2=LSIL, 3=SCC
                patient_strat= False,
                ignore=[],
                balance_classes = args.balance_classes,
                target_ratio = target_ratio,
                target_samples = target_samples)
    elif args.task == 'cervical_nilm_binary':
        args.n_classes = 2
        if args.model_type in ['PAMIL']:
            # Set up target ratio for 1:1 balancing if balance_classes is enabled
            target_ratio = None
            target_samples = None
            
            if args.balance_classes:
                # Check label-based arguments first (more intuitive)
                if any([args.target_samples_normal is not None, args.target_samples_abnormal is not None]):
                    target_samples = {}
                    if args.target_samples_normal is not None:
                        target_samples[0] = args.target_samples_normal  # Normal (NILM) -> class 0
                        print(f"Using fixed sample count for Normal/NILM: {args.target_samples_normal}")
                    if args.target_samples_abnormal is not None:
                        target_samples[1] = args.target_samples_abnormal  # Abnormal (HSIL+LSIL) -> class 1
                        print(f"Using fixed sample count for Abnormal (HSIL+LSIL): {args.target_samples_abnormal}")
                # Fallback to class number-based arguments
                elif any([args.target_samples_0 is not None, args.target_samples_1 is not None, 
                         args.target_samples_2 is not None, args.target_samples_3 is not None]):
                    target_samples = {}
                    if args.target_samples_0 is not None:
                        target_samples[0] = args.target_samples_0
                        print(f"Using fixed sample count for class 0 (NILM): {args.target_samples_0}")
                    
                    # 異常クラス（1,2,3）の合計を計算
                    abnormal_total = 0
                    abnormal_parts = []
                    if args.target_samples_1 is not None:
                        abnormal_total += args.target_samples_1
                        abnormal_parts.append(f"HSIL:{args.target_samples_1}")
                    if args.target_samples_2 is not None:
                        abnormal_total += args.target_samples_2
                        abnormal_parts.append(f"LSIL:{args.target_samples_2}")
                    if args.target_samples_3 is not None:
                        abnormal_total += args.target_samples_3
                        abnormal_parts.append(f"SCC:{args.target_samples_3}")
                    
                    if abnormal_total > 0:
                        target_samples[1] = abnormal_total
                        print(f"Using fixed sample count for class 1 (異常あり): {abnormal_total} ({' + '.join(abnormal_parts)})")
                else:
                    # Use ratio-based balancing
                    target_ratio = {0: args.target_ratio_0, 1: args.target_ratio_1}
                    if args.target_ratio_0 + args.target_ratio_1 != 1.0:
                        print(f"Warning: Target ratios sum to {args.target_ratio_0 + args.target_ratio_1}, adjusting to sum to 1.0")
                        total_ratio = args.target_ratio_0 + args.target_ratio_1
                        target_ratio = {0: args.target_ratio_0/total_ratio, 1: args.target_ratio_1/total_ratio}
                    print(f"Using class balancing with target ratio: {target_ratio}")
                
            dataset = Generic_MIL_Dataset(csv_path = 'dataset_csv/cervical_subtyping_npy.csv',
                data_dir = os.path.join(args.data_root_dir, 'patch_features'),
                data_mag = '20x',
                shuffle = False,
                seed = 10,
                print_info = True,
                label_dict = {0:0, 1:1, 2:1, 3:1},  # 0=NILM, 1/2/3=非NILM
                patient_strat = False,
                ignore=[],
                balance_classes = args.balance_classes,
                target_ratio = target_ratio,
                target_samples = target_samples)

    else:
        raise NotImplementedError
    
    # --- Try to detect feature_dim from a representative .npy saved by the extractor ---
    try:
        data_dir = getattr(dataset, 'data_dir', None)
        if data_dir and os.path.isdir(data_dir):
            npy_files = [f for f in os.listdir(data_dir) if f.endswith('.npy')]
            if len(npy_files) > 0:
                sample_path = os.path.join(data_dir, npy_files[0])
                try:
                    rec = np.load(sample_path, allow_pickle=True)
                    # record may be array-like with dict at rec[()]
                    rec_dict = rec[()] if isinstance(rec, np.ndarray) else rec
                    meta = None
                    if isinstance(rec_dict, dict):
                        meta = rec_dict.get('meta', None)
                    if meta is not None and 'feature_dim' in meta:
                        args.fea_dim = int(meta['feature_dim'])
                        # keep a copy for bag-level usage
                        args.bag_fea_dim = args.fea_dim
                        print(f"[INFO] Detected feature_dim from {npy_files[0]}: {args.fea_dim}")
                except Exception as _e:
                    print(f"[WARN] Could not read sample npy {sample_path}: {_e}")
    except Exception as e:
        print(f"[WARN] Feature-dim auto-detect failed: {e}")

    print('Done!')
    
    # define the dataloader
    if args.k_start == -1:
        start = 0
    else:
        start = args.k_start
    if args.k_end == -1:
        end = args.k
    else:
        end = args.k_end
    
    folds = np.arange(start, end)
    for cur in folds:
        print('\nInit Loaders...', end=' ')
        seed_torch(args.seed)
        # データ分布を確認して動的に調整
        if hasattr(dataset, 'df') and dataset.df is not None:
            class_counts_series = dataset.df['label'].value_counts().sort_index()
            class_counts = {int(k): int(v) for k, v in class_counts_series.items()}
            print(f"Available samples per class: {class_counts}")

            if len(class_counts) > 0:
                min_samples = min(class_counts.values())
            else:
                min_samples = 0

            # 各クラスの最小サンプル数に基づいて調整（最小の15%を上限5まで、最低1）
            safe_val_test_per_class = 0
            if min_samples > 0:
                safe_val_test_per_class = max(1, min(5, int(min_samples * 0.15)))

            val_num_list = []
            test_num_list = []
            for c in range(args.n_classes):
                available = class_counts.get(c, 0)
                if available == 0 or safe_val_test_per_class == 0:
                    # このクラスにサンプルが無い／極端に少ない場合は val/test を 0 にしてスキップ
                    val_c = 0
                    test_c = 0
                else:
                    # 少なくとも 1 枚は train に残すように上限を制約
                    max_for_val = max(0, available - 1)
                    val_c = min(safe_val_test_per_class, max_for_val)
                    remaining = max(0, available - val_c)
                    max_for_test = max(0, remaining - 1)
                    test_c = min(safe_val_test_per_class, max_for_test)

                val_num_list.append(val_c)
                test_num_list.append(test_c)

            val_num = tuple(val_num_list)
            test_num = tuple(test_num_list)
            print(f"Using per-class val_num={val_num}, test_num={test_num}")
        else:
            # フォールバック（従来の固定値）
            if args.n_classes == 2:
                val_num = (25, 25)
                test_num = (10, 10)
            elif args.n_classes == 3:
                val_num = (10,10,10)
                test_num = (10,10,10)
            else:  # args.n_classes == 4
                val_num = (10,10,10,10)
                test_num = (10,10,10,10)
        out_csv = f'{args.split_dir}/splits_{cur}.csv'
        if os.path.exists(out_csv):
            print(f'split file {out_csv} exists — loading without overwriting')
            train_dataset, val_dataset, test_dataset = dataset.return_splits(from_id=False,
                csv_path=out_csv)
        else:
            dataset.create_splits(k=args.k, val_num=val_num, test_num=test_num)
            dataset.set_splits(start_from=cur)
            dataset.save_split(out_csv)
            train_dataset, val_dataset, test_dataset = dataset.return_splits(from_id=True,
                csv_path=out_csv)

        train_loader = get_split_loader(train_dataset, training=True, testing = args.testing, weighted = args.weighted_sample)
        
        # get the features
        print('\nClustering...', end=' ')
        cluster_centers = []
        with torch.no_grad():
            for batch_idx, (data, label, cors, inst_label, slide_id) in enumerate(train_loader):
                print(f"Batch {batch_idx}: data.shape = {data.shape}")
                data_np = data.numpy()
                if data_np.shape[0] >= args.num_clusters:
                    kmeans = KMeans(n_clusters=args.num_clusters)
                    kmeans.fit(data_np)
                    batch_cluster_centers = kmeans.cluster_centers_
                    cluster_centers.append(batch_cluster_centers)
                else:
                    print(f"⚠️ Skipped batch {batch_idx}: only {data_np.shape[0]} samples")
            print("Done!")
            cluster_centers = np.concatenate(cluster_centers, axis=0)
            final_kmeans = KMeans(n_clusters=args.num_protos)
            final_kmeans.fit(cluster_centers)
            
            # 获取整个数据集每个聚类中心的聚类标签
            final_cluster_labels = final_kmeans.labels_

            # 打印每个聚类中心的标签
            for center_index, cluster_label in enumerate(final_cluster_labels):
                print(f"Cluster Center {center_index}: Cluster {cluster_label}")
            protos = final_kmeans.cluster_centers_
            os.makedirs(f'datasets_proto/{args.task}_{args.num_protos}_{cur}', exist_ok=True)
            np.save(f'datasets_proto/{args.task}_{args.num_protos}_{cur}/train_instance_feats_proto.npy', protos)
            # np.save(f'datasets_deconf/{args.task}_{cur}/train_bag_cls_agnostic_feats_proto_{k}.npy', protos)
            print('Done!')
        print("データ数:", len(train_loader.dataset))
        print("バッチ数:", len(train_loader))
        print("1バッチあたりのクラスタ数:", args.num_clusters)
        print("理論上のクラスタ中心数:", len(train_loader) * args.num_clusters)
        
if __name__ == '__main__':
    main(args)