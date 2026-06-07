from __future__ import print_function, division
import os
import torch
import numpy as np
import pandas as pd
import math
import re
import pdb
import pickle
from scipy import stats

from torch.utils.data import Dataset
import h5py
from torch.utils.data import DataLoader, Sampler, WeightedRandomSampler, RandomSampler, SequentialSampler, sampler
from utils.utils import generate_split, nth, make_weights_for_balanced_classes_split, SubsetSequentialSampler

device=torch.device("cuda" if torch.cuda.is_available() else "cpu")

def save_splits(split_datasets, column_keys, filename, boolean_style=False):
    splits = [split_datasets[i].slide_data['slide_id'] for i in range(len(split_datasets))]
    # print(f'splits is {splits}')  # for test
    if not boolean_style:
        df = pd.concat(splits, ignore_index=True, axis=1)
        df.columns = column_keys
    else:
        df = pd.concat(splits, ignore_index = True, axis=0)
        index = df.values.tolist()
        one_hot = np.eye(len(split_datasets)).astype(bool)
        bool_array = np.repeat(one_hot, [len(dset) for dset in split_datasets], axis=0)
        df = pd.DataFrame(bool_array, index=index, columns = ['train', 'val', 'test'])

    df.to_csv(filename)
    print()

def create_sample_csv(file_list, labels, output_path, include_case_id=True):
    """
    Create a sample CSV file for the dataset.
    
    Args:
        file_list (list): List of slide/file names
        labels (list): List of corresponding labels
        output_path (str): Path to save the CSV file
        include_case_id (bool): Whether to include case_id column (default: True)
    """
    data = {
        'slide_id': file_list,
        'label': labels
    }
    
    if include_case_id:
        data['case_id'] = file_list  # Use slide_id as case_id by default
    
    df = pd.DataFrame(data)
    df.to_csv(output_path, index=False)
    print(f"Sample CSV created at: {output_path}")
    return df

class Generic_WSI_Classification_Dataset(Dataset):
    def __init__(self,
        csv_path = 'dataset_csv/ccrcc_clean.csv',
        shuffle = False, 
        seed = 7, 
        print_info = True,
        label_dict = {},
        filter_dict = {},
        ignore=[],
        patient_strat=False,
        label_col = None,
        patient_voting = 'max',
        balance_classes = False,
        target_ratio = None,
        target_samples = None
        ):
        """
        Args:
            csv_file (string): Path to the csv file with annotations.
            shuffle (boolean): Whether to shuffle
            seed (int): random seed for shuffling the data
            print_info (boolean): Whether to print a summary of the dataset
            label_dict (dict): Dictionary with key, value pairs for converting str labels to int
            ignore (list): List containing class labels to ignore
            balance_classes (boolean): Whether to balance class distributions
            target_ratio (dict): Target ratio for class balancing (e.g., {0: 0.5, 1: 0.5})
            target_samples (dict): Fixed number of samples per class (e.g., {0: 30, 1: 30, 2: 25})
        """
        self.label_dict = label_dict
        self.num_classes = len(set(self.label_dict.values()))
        self.seed = seed
        self.print_info = print_info
        self.patient_strat = patient_strat
        self.balance_classes = balance_classes
        self.target_ratio = target_ratio
        self.target_samples = target_samples
        self.train_ids, self.val_ids, self.test_ids  = (None, None, None)
        self.data_dir = None
        
        # Read CSV file first
        slide_data = pd.read_csv(csv_path)
        
        if not label_col:
            # Try to find label column automatically
            label_candidates = ['label', 'class', 'target', 'y', 'category']
            for candidate in label_candidates:
                if candidate in slide_data.columns:
                    label_col = candidate
                    break
            
            if not label_col:
                # If no standard label column found, use the last column
                label_col = slide_data.columns[-1]
                if print_info:
                    print(f"No standard label column found. Using '{label_col}' as label.")
        
        self.label_col = label_col
        
        # Flexible column naming - try to find slide identifier column
        slide_id_candidates = ['slide_id', 'filename', 'file_name', 'slide_name', 'image_id']
        slide_id_col = None
        for candidate in slide_id_candidates:
            if candidate in slide_data.columns:
                slide_id_col = candidate
                break
        
        if slide_id_col is None:
            # If no standard column found, use the first column as slide_id
            slide_id_col = slide_data.columns[0]
            if print_info:
                print(f"No standard slide ID column found. Using '{slide_id_col}' as slide_id.")
        
        # Rename to standard slide_id if necessary
        if slide_id_col != 'slide_id':
            slide_data = slide_data.rename(columns={slide_id_col: 'slide_id'})
            if print_info:
                print(f"Renamed column '{slide_id_col}' to 'slide_id'.")
        
        # Ensure slide_id is string type
        slide_data['slide_id'] = slide_data['slide_id'].astype(str)
        
        # If case_id doesn't exist, create it from slide_id
        if 'case_id' not in slide_data.columns:
            if print_info:
                print("case_id column not found. Using slide_id as case_id.")
            slide_data['case_id'] = slide_data['slide_id'].copy()
        else:
            slide_data['case_id'] = slide_data['case_id'].astype(str)
        
        slide_data = self.filter_df(slide_data, filter_dict)
        slide_data = self.df_prep(slide_data, self.label_dict, ignore, self.label_col)

        # Apply class balancing if requested
        if self.balance_classes:
            slide_data = self.balance_dataset(slide_data)

        ###shuffle data
        if shuffle:
            np.random.seed(seed)
            np.random.shuffle(slide_data.values)

        self.slide_data = slide_data

        self.patient_data_prep(patient_voting)
        self.cls_ids_prep()

        if print_info:
            self.summarize()

    def balance_dataset(self, data):
        """Balance dataset according to target_samples or target_ratio"""
        if self.print_info:
            print("Class distribution before balancing:")
            print(data['label'].value_counts().sort_index())
        
        # Priority: target_samples > target_ratio > default equal balancing
        if self.target_samples is not None:
            # Use fixed sample counts
            balanced_data = []
            
            for class_label, target_count in self.target_samples.items():
                if class_label in data['label'].values:
                    class_data = data[data['label'] == class_label]
                    available_samples = len(class_data)
                    
                    if available_samples >= target_count:
                        # Downsample to target count
                        np.random.seed(self.seed)
                        sampled_data = class_data.sample(n=target_count, random_state=self.seed)
                        balanced_data.append(sampled_data)
                        if self.print_info:
                            print(f"Class {class_label}: {available_samples} → {target_count} samples (downsampled)")
                    else:
                        # Use all available samples (no upsampling)
                        balanced_data.append(class_data)
                        if self.print_info:
                            print(f"Warning: Class {class_label} has only {available_samples} samples, target was {target_count}")
                else:
                    if self.print_info:
                        print(f"Warning: Class {class_label} not found in data")
            
            # Add classes not specified in target_samples (use all available)
            specified_classes = set(self.target_samples.keys())
            all_classes = set(data['label'].unique())
            unspecified_classes = all_classes - specified_classes
            
            for class_label in unspecified_classes:
                class_data = data[data['label'] == class_label]
                balanced_data.append(class_data)
                if self.print_info:
                    print(f"Class {class_label}: {len(class_data)} samples (not specified, using all)")
            
            balanced_data = pd.concat(balanced_data, ignore_index=True)
            
        elif self.target_ratio is not None:
            # Use specified target ratio
            total_samples = len(data)
            balanced_data = []
            
            for class_label, ratio in self.target_ratio.items():
                if class_label in data['label'].values:
                    target_samples = int(total_samples * ratio)
                    class_data = data[data['label'] == class_label]
                    
                    if len(class_data) > target_samples:
                        # Downsample
                        np.random.seed(self.seed)
                        sampled_data = class_data.sample(n=target_samples, random_state=self.seed)
                        balanced_data.append(sampled_data)
                    else:
                        # Use all available samples (no upsampling to avoid overfitting)
                        balanced_data.append(class_data)
                        if self.print_info:
                            print(f"Warning: Class {class_label} has only {len(class_data)} samples, target was {target_samples}")
            
            balanced_data = pd.concat(balanced_data, ignore_index=True)
        else:
            # Default: balance to equal numbers for each class
            min_samples = data['label'].value_counts().min()
            balanced_data = []
            
            for class_label in sorted(data['label'].unique()):
                class_data = data[data['label'] == class_label]
                if len(class_data) > min_samples:
                    # Randomly sample to match minimum class size
                    np.random.seed(self.seed)
                    sampled_data = class_data.sample(n=min_samples, random_state=self.seed)
                    balanced_data.append(sampled_data)
                else:
                    balanced_data.append(class_data)
            
            balanced_data = pd.concat(balanced_data, ignore_index=True)
        
        if self.print_info:
            print("Class distribution after balancing:")
            print(balanced_data['label'].value_counts().sort_index())
        
        return balanced_data.reset_index(drop=True)

    def cls_ids_prep(self):
        # store ids corresponding each class at the patient or case level
        self.patient_cls_ids = [[] for i in range(self.num_classes)]		
        for i in range(self.num_classes):
            self.patient_cls_ids[i] = np.where(self.patient_data['label'] == i)[0]

        # store ids corresponding each class at the slide level
        self.slide_cls_ids = [[] for i in range(self.num_classes)]
        for i in range(self.num_classes):
            self.slide_cls_ids[i] = np.where(self.slide_data['label'] == i)[0]

    def patient_data_prep(self, patient_voting='max'):
        patients = np.unique(np.array(self.slide_data['case_id'])) # get unique patients
        patient_labels = []

        for p in patients:
            locations = self.slide_data[self.slide_data['case_id'] == p].index.tolist()
            assert len(locations) > 0
            label = self.slide_data['label'][locations].values
            if patient_voting == 'max':
                label = label.max() # get patient label (MIL convention)
            elif patient_voting == 'maj':
                label = stats.mode(label)[0]
            else:
                raise NotImplementedError
            patient_labels.append(label)

        self.patient_data = {'case_id':patients, 'label':np.array(patient_labels)}

    @staticmethod
    def df_prep(data, label_dict, ignore, label_col):
        print(f"DEBUG: label_dict = {label_dict}")
        print(f"DEBUG: unique labels in data = {data['label'].unique()}")
        if label_col != 'label':
            data['label'] = data[label_col].copy()
        
        mask = data['label'].isin(ignore)
        data = data[~mask]
        data.reset_index(drop=True, inplace=True)
        for i in data.index:
            key = data.loc[i, 'label']
            # 数値または数値文字列の場合、整数に変換してからlabel_dictで検索
            try:
                key = int(key)
            except (ValueError, TypeError):
                # 文字列ラベルの場合はそのまま
                pass
            
            if key not in label_dict:
                print(f"DEBUG: Key '{key}' (type: {type(key)}) not found in label_dict {label_dict}")
                raise KeyError(f"Key '{key}' not found in label_dict")
            data.at[i, 'label'] = label_dict[key]

        return data

    def filter_df(self, df, filter_dict={}):
        if len(filter_dict) > 0:
            filter_mask = np.full(len(df), True, bool)
            # assert 'label' not in filter_dict.keys()
            for key, val in filter_dict.items():
                mask = df[key].isin(val)
                filter_mask = np.logical_and(filter_mask, mask)
            df = df[filter_mask]
        return df

    def __len__(self):
        if self.patient_strat:
            return len(self.patient_data['case_id'])

        else:
            return len(self.slide_data)

    def summarize(self):
        print("label column: {}".format(self.label_col))
        print("label dictionary: {}".format(self.label_dict))
        print("number of classes: {}".format(self.num_classes))
        print("slide-level counts: ", '\n', self.slide_data['label'].value_counts(sort = False))
        for i in range(self.num_classes):
            print('Patient-LVL; Number of samples registered in class %d: %d' % (i, self.patient_cls_ids[i].shape[0]))
            print('Slide-LVL; Number of samples registered in class %d: %d' % (i, self.slide_cls_ids[i].shape[0]))

    def create_splits(self, k = 10, val_num = (10, 10), test_num = (10, 10), label_frac = 1.0, custom_test_ids = None):
        settings = {
                    'n_splits' : k, 
                    'val_num' : val_num, 
                    'test_num': test_num,
                    'label_frac': label_frac,
                    'seed': self.seed,
                    'custom_test_ids': custom_test_ids
                    }

        if self.patient_strat:
            settings.update({'cls_ids' : self.patient_cls_ids, 'samples': len(self.patient_data['case_id'])})
        else:
            settings.update({'cls_ids' : self.slide_cls_ids, 'samples': len(self.slide_data)})

        self.split_gen = generate_split(**settings)

    def set_splits(self,start_from=None):
        if start_from:
            ids = nth(self.split_gen, start_from)

        else:
            ids = next(self.split_gen)

        if self.patient_strat:
            slide_ids = [[] for i in range(len(ids))] 

            for split in range(len(ids)): 
                for idx in ids[split]:
                    case_id = self.patient_data['case_id'][idx]
                    slide_indices = self.slide_data[self.slide_data['case_id'] == case_id].index.tolist()
                    slide_ids[split].extend(slide_indices)

            self.train_ids, self.val_ids, self.test_ids = slide_ids[0], slide_ids[1], slide_ids[2]

        else:
            self.train_ids, self.val_ids, self.test_ids = ids

    def get_split_from_df(self, all_splits, split_key='train'):
        split = all_splits[split_key]
        split = split.dropna().reset_index(drop=True)

        if len(split) > 0:
            mask = self.slide_data['slide_id'].isin(split.tolist())
            df_slice = self.slide_data[mask].reset_index(drop=True)
            split = Generic_Split(df_slice, data_dir=self.data_dir, data_mag=self.data_mag, num_classes=self.num_classes)
        else:
            split = None

        return split

    def get_merged_split_from_df(self, all_splits, split_keys=['train']):
        merged_split = []
        for split_key in split_keys:
            split = all_splits[split_key]
            split = split.dropna().reset_index(drop=True).tolist()
            merged_split.extend(split)

        if len(split) > 0:
            mask = self.slide_data['slide_id'].isin(merged_split)
            df_slice = self.slide_data[mask].reset_index(drop=True)
            split = Generic_Split(df_slice, data_dir=self.data_dir, num_classes=self.num_classes)
        else:
            split = None

        return split


    def return_splits(self, from_id=True, csv_path=None):


        if from_id:
            if len(self.train_ids) > 0:
                train_data = self.slide_data.loc[self.train_ids].reset_index(drop=True)
                train_split = Generic_Split(train_data, data_dir=self.data_dir, data_mag=self.data_mag, num_classes=self.num_classes)

            else:
                train_split = None

            if len(self.val_ids) > 0:
                val_data = self.slide_data.loc[self.val_ids].reset_index(drop=True)
                val_split = Generic_Split(val_data, data_dir=self.data_dir, data_mag=self.data_mag, num_classes=self.num_classes)

            else:
                val_split = None

            if len(self.test_ids) > 0:
                test_data = self.slide_data.loc[self.test_ids].reset_index(drop=True)
                test_split = Generic_Split(test_data, data_dir=self.data_dir, data_mag=self.data_mag, num_classes=self.num_classes)

            else:
                test_split = None


        else:
            assert csv_path 
            all_splits = pd.read_csv(csv_path, dtype=self.slide_data['slide_id'].dtype)

            train_split = self.get_split_from_df(all_splits, 'train')
            val_split = self.get_split_from_df(all_splits, 'val')
            test_split = self.get_split_from_df(all_splits, 'test')

        return train_split, val_split, test_split

    def get_list(self, ids):
        return self.slide_data['slide_id'][ids]

    def getlabel(self, ids):
        return self.slide_data['label'][ids]

    def __getitem__(self, idx):
        return None

    def test_split_gen(self, return_descriptor=False):

        if return_descriptor:
            index = [list(self.label_dict.keys())[list(self.label_dict.values()).index(i)] for i in range(self.num_classes)]
            columns = ['train', 'val', 'test']
            df = pd.DataFrame(np.full((len(index), len(columns)), 0, dtype=np.int32), index= index,
                            columns= columns)

        count = len(self.train_ids)
        print('\nnumber of training samples: {}'.format(count))
        labels = self.getlabel(self.train_ids)
        unique, counts = np.unique(labels, return_counts=True)
        for u in range(len(unique)):
            print('number of samples in cls {}: {}'.format(unique[u], counts[u]))
            if return_descriptor:
                df.loc[index[u], 'train'] = counts[u]

        count = len(self.val_ids)
        print('\nnumber of val samples: {}'.format(count))
        labels = self.getlabel(self.val_ids)
        unique, counts = np.unique(labels, return_counts=True)
        for u in range(len(unique)):
            print('number of samples in cls {}: {}'.format(unique[u], counts[u]))
            if return_descriptor:
                df.loc[index[u], 'val'] = counts[u]

        count = len(self.test_ids)
        print('\nnumber of test samples: {}'.format(count))
        labels = self.getlabel(self.test_ids)
        unique, counts = np.unique(labels, return_counts=True)
        for u in range(len(unique)):
            print('number of samples in cls {}: {}'.format(unique[u], counts[u]))
            if return_descriptor:
                df.loc[index[u], 'test'] = counts[u]

        assert len(np.intersect1d(self.train_ids, self.test_ids)) == 0
        assert len(np.intersect1d(self.train_ids, self.val_ids)) == 0
        assert len(np.intersect1d(self.val_ids, self.test_ids)) == 0

        if return_descriptor:
            return df

    def save_split(self, filename):
        import re
        
        def normalize_slide_id(slide_id):
            """
            Remove suffixes like _1_0, _1_1, _2_0, etc. from slide_id
            to treat them as the same sample.
            Examples:
                'TCGA-BR-4191-01A-01-BS1_1_0' -> 'TCGA-BR-4191-01A-01-BS1'
                'sample_name_2_1' -> 'sample_name'
            """
            # Remove pattern: _数字_数字 at the end
            return re.sub(r'_\d+_\d+$', '', str(slide_id))
        
        train_split = self.get_list(self.train_ids)
        val_split = self.get_list(self.val_ids)
        test_split = self.get_list(self.test_ids)
        
        # Normalize slide_ids to remove _1_0, _1_1, etc. suffixes
        train_split = [normalize_slide_id(sid) for sid in train_split]
        val_split = [normalize_slide_id(sid) for sid in val_split]
        test_split = [normalize_slide_id(sid) for sid in test_split]
        
        df_tr = pd.DataFrame({'train': train_split})
        df_v = pd.DataFrame({'val': val_split})
        df_t = pd.DataFrame({'test': test_split})
        df = pd.concat([df_tr, df_v, df_t], axis=1) 
        df.to_csv(filename, index = False)


class Generic_MIL_Dataset(Generic_WSI_Classification_Dataset):
    def __init__(self,
        data_dir,
        data_mag,
        **kwargs):

        super(Generic_MIL_Dataset, self).__init__(**kwargs)
        
        self.data_dir = data_dir
        self.data_mag = data_mag
    
    # def translabel(self,label):
    #     label_dict_ = [[1, 1, 1, 0, 0, 0, 0], [1, 1, 0, 1, 0, 0, 0], [1, 1, 0, 0, 1, 0, 0], [1, 1, 0, 0, 0, 1, 0], [1, 1, 0, 0, 0, 0, 1], 
    #                    [1, 0, 1, 1, 0, 0, 0], [1, 0, 1, 0, 1, 0, 0], [1, 0, 1, 0, 0, 1, 0], [1, 0, 1, 0, 0, 0, 1], [1, 0, 0, 1, 1, 0, 0], 
    #                    [1, 0, 0, 1, 0, 1, 0], [1, 0, 0, 1, 0, 0, 1], [1, 0, 0, 0, 1, 1, 0], [1, 0, 0, 0, 1, 0, 1], [1, 0, 0, 0, 0, 1, 1], 
    #                    [0, 1, 1, 1, 0, 0, 0], [0, 1, 1, 0, 1, 0, 0], [0, 1, 1, 0, 0, 1, 0], [0, 1, 1, 0, 0, 0, 1], [0, 1, 0, 1, 1, 0, 0], 
    #                    [0, 1, 0, 1, 0, 1, 0], [0, 1, 0, 1, 0, 0, 1], [0, 1, 0, 0, 1, 1, 0], [0, 1, 0, 0, 1, 0, 1], [0, 1, 0, 0, 0, 1, 1], 
    #                    [0, 0, 1, 1, 1, 0, 0], [0, 0, 1, 1, 0, 1, 0], [0, 0, 1, 1, 0, 0, 1], [0, 0, 1, 0, 1, 1, 0], [0, 0, 1, 0, 1, 0, 1], 
    #                    [0, 0, 1, 0, 0, 1, 1], [0, 0, 0, 1, 1, 1, 0], [0, 0, 0, 1, 1, 0, 1], [0, 0, 0, 1, 0, 1, 1], [0, 0, 0, 0, 1, 1, 1]]
    #     return label_dict_[label]
    # def translabel(self, label):
    #     label_dict_ = [[1, 1, 1, 0, 0], [1, 1, 0, 1, 0], [1, 1, 0, 0, 1], [1, 0, 1, 1, 0], [1, 0, 1, 0, 1], 
    #                    [1, 0, 0, 1, 1], [0, 1, 1, 1, 0], [0, 1, 1, 0, 1], [0, 1, 0, 1, 1], [0, 0, 1, 1, 1]]
    #     return label_dict_[label]
    

    def __getitem__(self, idx):
        slide_id = self.slide_data['slide_id'][idx]
        label = self.slide_data['label'][idx]
        label = self.translabel(label)
        data_dir = self.data_dir

        # === 1. ファイルパス探索 ===
        # _512 や _1_512 などに対応するため、prefix一致で探索
        possible_files = [f for f in os.listdir(data_dir) if f.startswith(slide_id)]
        if not possible_files:
            raise FileNotFoundError(f"[ERROR] No file starts with {slide_id} in {data_dir}")
        full_path = os.path.join(data_dir, possible_files[0])  # 最初の一致ファイルを使用

        # === 2. 読み込みとチェック ===
        record = np.load(full_path, allow_pickle=True)
        inst_label = record[()]['inst_label']

        if inst_label.shape[0] == 0:
            raise ValueError(f"[SKIP] {slide_id} → inst_label is empty")

        features = torch.tensor(record[()]['feature']).float()  # ← Tensor化（あとでcatするなら）
        coords = record[()]['index']
        
        # if 'inst_label' in record[()].keys():
        #     inst_label = record[()]['inst_label']
        # else:
        #     inst_label = []

        return features, label, coords, inst_label, slide_id


class Generic_Split(Generic_MIL_Dataset): 
    def __init__(self, slide_data, data_dir=None, data_mag=None, num_classes=2):
        
        self.slide_data = slide_data
        self.data_dir = data_dir
        self.num_classes = num_classes
        self.data_mag = data_mag
        self.slide_cls_ids = [[] for i in range(self.num_classes)]
        for i in range(self.num_classes):
            self.slide_cls_ids[i] = np.where(self.slide_data['label'] == i)[0]
    
    def translabel(self, label):
        """Simple label translation - just return the label as is for multi-class classification"""
        # ラベルがnumpy配列やテンソルの場合、スカラー値に変換
        if isinstance(label, np.ndarray):
            return int(label.item()) if label.size == 1 else int(label)
        elif isinstance(label, torch.Tensor):
            return int(label.item())
        else:
            return int(label)

    def __len__(self):
        return len(self.slide_data)

def collate_MIL(batch):
    img = torch.cat([item[0] for item in batch], dim = 0)
    
    # ラベルの処理を改善（スカラー、配列、テンソルのいずれにも対応）
    labels = []
    for item in batch:
        label = item[1]
        # numpyの配列やテンソルの場合、スカラー値に変換
        if isinstance(label, np.ndarray):
            label = int(label.item()) if label.size == 1 else int(label)
        elif isinstance(label, torch.Tensor):
            label = int(label.item())
        else:
            label = int(label)
        labels.append(label)
    
    label = torch.LongTensor(labels)
    coords = [item[2] for item in batch]
    inst_label = [item[3] for item in batch]
    slide_id = [item[4] for item in batch]
    return [img, label, coords, inst_label, slide_id]

def get_split_loader(split_dataset, training = False, testing = False, weighted = False):
    """
		return either the validation loader or training loader 
	"""
    kwargs = {'num_workers': 4} if device.type == "cuda" else {}
    if testing:
        ids = np.random.choice(np.arange(len(split_dataset), int(len(split_dataset)*0.1)), replace = False)
        loader = DataLoader(split_dataset, batch_size=1, sampler = SubsetSequentialSampler(ids), collate_fn = collate_MIL, **kwargs )
    elif training:
        if weighted:
            weights = make_weights_for_balanced_classes_split(split_dataset)
            loader = DataLoader(split_dataset, batch_size=1, sampler = WeightedRandomSampler(weights, len(weights)), collate_fn = collate_MIL, **kwargs)	
        else:
            loader = DataLoader(split_dataset, batch_size=1, sampler = RandomSampler(split_dataset), collate_fn = collate_MIL, **kwargs)
    else:
        loader = DataLoader(split_dataset, batch_size=1, sampler = SequentialSampler(split_dataset), collate_fn = collate_MIL, **kwargs)

    return loader
