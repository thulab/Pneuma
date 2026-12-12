import os
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler
from utils.timefeatures import time_features
from utils.qar_labels import CLASS_LABELS
from data_provider.pneuma_files import pneuma_subset, qar_time_sort_key, qar_time_key_int
from data_provider.pneuma_tsfile import classification_protocol, read_pneuma
from data_provider.m4 import M4Dataset, M4Meta
from data_provider.uea import subsample, interpolate_missing, Normalizer
import warnings
from utils.augmentation import run_augmentation_single
from datasets import load_dataset
from huggingface_hub import hf_hub_download
warnings.filterwarnings('ignore')

HUGGINGFACE_REPO = "thuml/Time-Series-Library"


class Dataset_ETT_hour(Dataset):
    def __init__(self, args, root_path, flag='train', size=None,
                 features='S', data_path='ETTh1.csv',
                 target='OT', scale=True, timeenc=0, freq='h', seasonal_patterns=None):
        # size [seq_len, label_len, pred_len]
        self.args = args
        # info
        if size == None:
            self.seq_len = 24 * 4 * 4
            self.label_len = 24 * 4
            self.pred_len = 24 * 4
        else:
            self.seq_len = size[0]
            self.label_len = size[1]
            self.pred_len = size[2]
        # init
        assert flag in ['train', 'test', 'val']
        type_map = {'train': 0, 'val': 1, 'test': 2}
        self.set_type = type_map[flag]

        self.features = features
        self.target = target
        self.scale = scale
        self.timeenc = timeenc
        self.freq = freq

        self.root_path = root_path
        self.data_path = data_path
        self.__read_data__()

    def __read_data__(self):
        self.scaler = StandardScaler()

        local_fp = os.path.join(self.root_path, self.data_path)
        cfg_name = os.path.splitext(os.path.basename(self.data_path))[0]

        if os.path.exists(local_fp):
            df_raw = pd.read_csv(local_fp)
        else:
            ds = load_dataset(HUGGINGFACE_REPO, name=cfg_name)
            df_raw = ds["train"].to_pandas()
            
        border1s = [0, 12 * 30 * 24 - self.seq_len, 12 * 30 * 24 + 4 * 30 * 24 - self.seq_len]
        border2s = [12 * 30 * 24, 12 * 30 * 24 + 4 * 30 * 24, 12 * 30 * 24 + 8 * 30 * 24]
        border1 = border1s[self.set_type]
        border2 = border2s[self.set_type]

        if self.features == 'M' or self.features == 'MS':
            cols_data = df_raw.columns[1:]
            df_data = df_raw[cols_data]
        elif self.features == 'S':
            df_data = df_raw[[self.target]]

        if self.scale:
            train_data = df_data[border1s[0]:border2s[0]]
            self.scaler.fit(train_data.values)
            data = self.scaler.transform(df_data.values)
        else:
            data = df_data.values

        df_stamp = df_raw[['date']][border1:border2]
        df_stamp['date'] = pd.to_datetime(df_stamp.date)
        if self.timeenc == 0:
            df_stamp['month'] = df_stamp.date.apply(lambda row: row.month, 1)
            df_stamp['day'] = df_stamp.date.apply(lambda row: row.day, 1)
            df_stamp['weekday'] = df_stamp.date.apply(lambda row: row.weekday(), 1)
            df_stamp['hour'] = df_stamp.date.apply(lambda row: row.hour, 1)
            data_stamp = df_stamp.drop(['date'], 1).values
        elif self.timeenc == 1:
            data_stamp = time_features(pd.to_datetime(df_stamp['date'].values), freq=self.freq)
            data_stamp = data_stamp.transpose(1, 0) 

        self.data_x = data[border1:border2]
        self.data_y = data[border1:border2]

        if self.set_type == 0 and self.args.augmentation_ratio > 0:
            self.data_x, self.data_y, augmentation_tags = run_augmentation_single(self.data_x, self.data_y, self.args)

        self.data_stamp = data_stamp

    def __getitem__(self, index):
        s_begin = index
        s_end = s_begin + self.seq_len
        r_begin = s_end - self.label_len
        r_end = r_begin + self.label_len + self.pred_len

        seq_x = self.data_x[s_begin:s_end]
        seq_y = self.data_y[r_begin:r_end]
        seq_x_mark = self.data_stamp[s_begin:s_end]
        seq_y_mark = self.data_stamp[r_begin:r_end]

        return seq_x, seq_y, seq_x_mark, seq_y_mark

    def __len__(self):
        return len(self.data_x) - self.seq_len - self.pred_len + 1

    def inverse_transform(self, data):
        return self.scaler.inverse_transform(data)


class Dataset_ETT_minute(Dataset):
    def __init__(self, args, root_path, flag='train', size=None,
                 features='S', data_path='ETTm1.csv',
                 target='OT', scale=True, timeenc=0, freq='t', seasonal_patterns=None):
        # size [seq_len, label_len, pred_len]
        self.args = args
        # info
        if size == None:
            self.seq_len = 24 * 4 * 4
            self.label_len = 24 * 4
            self.pred_len = 24 * 4
        else:
            self.seq_len = size[0]
            self.label_len = size[1]
            self.pred_len = size[2]
        # init
        assert flag in ['train', 'test', 'val']
        type_map = {'train': 0, 'val': 1, 'test': 2}
        self.set_type = type_map[flag]

        self.features = features
        self.target = target
        self.scale = scale
        self.timeenc = timeenc
        self.freq = freq

        self.root_path = root_path
        self.data_path = data_path
        self.__read_data__()

    def __read_data__(self):
        self.scaler = StandardScaler()
        
        local_fp = os.path.join(self.root_path, self.data_path)
        cfg_name = os.path.splitext(os.path.basename(self.data_path))[0]

        if os.path.exists(local_fp):
            df_raw = pd.read_csv(local_fp)
        else:
            ds = load_dataset(HUGGINGFACE_REPO, name=cfg_name)
            df_raw = ds["train"].to_pandas()

        border1s = [0, 12 * 30 * 24 * 4 - self.seq_len, 12 * 30 * 24 * 4 + 4 * 30 * 24 * 4 - self.seq_len]
        border2s = [12 * 30 * 24 * 4, 12 * 30 * 24 * 4 + 4 * 30 * 24 * 4, 12 * 30 * 24 * 4 + 8 * 30 * 24 * 4]
        border1 = border1s[self.set_type]
        border2 = border2s[self.set_type]

        if self.features == 'M' or self.features == 'MS':
            cols_data = df_raw.columns[1:]
            df_data = df_raw[cols_data]
        elif self.features == 'S':
            df_data = df_raw[[self.target]]

        if self.scale:
            train_data = df_data[border1s[0]:border2s[0]]
            self.scaler.fit(train_data.values)
            data = self.scaler.transform(df_data.values)
        else:
            data = df_data.values

        df_stamp = df_raw[['date']][border1:border2]
        df_stamp['date'] = pd.to_datetime(df_stamp.date)
        if self.timeenc == 0:
            df_stamp['month'] = df_stamp.date.apply(lambda row: row.month, 1)
            df_stamp['day'] = df_stamp.date.apply(lambda row: row.day, 1)
            df_stamp['weekday'] = df_stamp.date.apply(lambda row: row.weekday(), 1)
            df_stamp['hour'] = df_stamp.date.apply(lambda row: row.hour, 1)
            df_stamp['minute'] = df_stamp.date.apply(lambda row: row.minute, 1)
            df_stamp['minute'] = df_stamp.minute.map(lambda x: x // 15)
            data_stamp = df_stamp.drop(['date'], 1).values
        elif self.timeenc == 1:
            data_stamp = time_features(pd.to_datetime(df_stamp['date'].values), freq=self.freq)
            data_stamp = data_stamp.transpose(1, 0)

        self.data_x = data[border1:border2]
        self.data_y = data[border1:border2]

        if self.set_type == 0 and self.args.augmentation_ratio > 0:
            self.data_x, self.data_y, augmentation_tags = run_augmentation_single(self.data_x, self.data_y, self.args)

        self.data_stamp = data_stamp

    def __getitem__(self, index):
        s_begin = index
        s_end = s_begin + self.seq_len
        r_begin = s_end - self.label_len
        r_end = r_begin + self.label_len + self.pred_len

        seq_x = self.data_x[s_begin:s_end]
        seq_y = self.data_y[r_begin:r_end]
        seq_x_mark = self.data_stamp[s_begin:s_end]
        seq_y_mark = self.data_stamp[r_begin:r_end]

        return seq_x, seq_y, seq_x_mark, seq_y_mark

    def __len__(self):
        return len(self.data_x) - self.seq_len - self.pred_len + 1

    def inverse_transform(self, data):
        return self.scaler.inverse_transform(data)


class Dataset_Custom(Dataset):
    def __init__(self, args, root_path, flag='train', size=None,
                 features='S', data_path='ETTh1.csv',
                 target='OT', scale=True, timeenc=0, freq='h', seasonal_patterns=None):
        # size [seq_len, label_len, pred_len]
        self.args = args
        # info
        if size == None:
            self.seq_len = 24 * 4 * 4
            self.label_len = 24 * 4
            self.pred_len = 24 * 4
        else:
            self.seq_len = size[0]
            self.label_len = size[1]
            self.pred_len = size[2]
        # init
        assert flag in ['train', 'test', 'val']
        type_map = {'train': 0, 'val': 1, 'test': 2}
        self.set_type = type_map[flag]

        self.features = features
        self.target = target
        self.scale = scale
        self.timeenc = timeenc
        self.freq = freq

        self.root_path = root_path
        self.data_path = data_path
        self.__read_data__()

    def __read_data__(self):
        self.scaler = StandardScaler()
        local_fp = os.path.join(self.root_path, self.data_path)
        cfg_name = os.path.splitext(os.path.basename(self.data_path))[0]

        if os.path.exists(local_fp):
            df_raw = pd.read_csv(local_fp)
        else:
            ds = load_dataset(HUGGINGFACE_REPO, name=cfg_name)
            split_name = "train" if "train" in ds else list(ds.keys())[0]
            df_raw = ds[split_name].to_pandas()

        '''
        df_raw.columns: ['date', ...(other features), target feature]
        '''
        cols = list(df_raw.columns)
        cols.remove(self.target)
        cols.remove('date')
        df_raw = df_raw[['date'] + cols + [self.target]]
        num_train = int(len(df_raw) * 0.7)
        num_test = int(len(df_raw) * 0.2)
        num_vali = len(df_raw) - num_train - num_test
        border1s = [0, num_train - self.seq_len, len(df_raw) - num_test - self.seq_len]
        border2s = [num_train, num_train + num_vali, len(df_raw)]
        border1 = border1s[self.set_type]
        border2 = border2s[self.set_type]

        if self.features == 'M' or self.features == 'MS':
            cols_data = df_raw.columns[1:]
            df_data = df_raw[cols_data]
        elif self.features == 'S':
            df_data = df_raw[[self.target]]

        if self.scale:
            train_data = df_data[border1s[0]:border2s[0]]
            self.scaler.fit(train_data.values)
            data = self.scaler.transform(df_data.values)
        else:
            data = df_data.values

        df_stamp = df_raw[['date']][border1:border2]
        df_stamp['date'] = pd.to_datetime(df_stamp.date)
        if self.timeenc == 0:
            df_stamp['month'] = df_stamp.date.apply(lambda row: row.month, 1)
            df_stamp['day'] = df_stamp.date.apply(lambda row: row.day, 1)
            df_stamp['weekday'] = df_stamp.date.apply(lambda row: row.weekday(), 1)
            df_stamp['hour'] = df_stamp.date.apply(lambda row: row.hour, 1)
            data_stamp = df_stamp.drop(['date'], 1).values
        elif self.timeenc == 1:
            data_stamp = time_features(pd.to_datetime(df_stamp['date'].values), freq=self.freq)
            data_stamp = data_stamp.transpose(1, 0)

        self.data_x = data[border1:border2]
        self.data_y = data[border1:border2]

        if self.set_type == 0 and self.args.augmentation_ratio > 0:
            self.data_x, self.data_y, augmentation_tags = run_augmentation_single(self.data_x, self.data_y, self.args)

        self.data_stamp = data_stamp

    def __getitem__(self, index):
        s_begin = index
        s_end = s_begin + self.seq_len
        r_begin = s_end - self.label_len
        r_end = r_begin + self.label_len + self.pred_len

        seq_x = self.data_x[s_begin:s_end]
        seq_y = self.data_y[r_begin:r_end]
        seq_x_mark = self.data_stamp[s_begin:s_end]
        seq_y_mark = self.data_stamp[r_begin:r_end]

        return seq_x, seq_y, seq_x_mark, seq_y_mark

    def __len__(self):
        return len(self.data_x) - self.seq_len - self.pred_len + 1

    def inverse_transform(self, data):
        return self.scaler.inverse_transform(data)


class Dataset_M4(Dataset):
    def __init__(self, args, root_path, flag='pred', size=None,
                 features='S', data_path='ETTh1.csv',
                 target='OT', scale=False, inverse=False, timeenc=0, freq='15min',
                 seasonal_patterns='Yearly'):
        # size [seq_len, label_len, pred_len]
        # init
        self.features = features
        self.target = target
        self.scale = scale
        self.inverse = inverse
        self.timeenc = timeenc
        self.root_path = root_path

        self.seq_len = size[0]
        self.label_len = size[1]
        self.pred_len = size[2]

        self.seasonal_patterns = seasonal_patterns
        self.history_size = M4Meta.history_size[seasonal_patterns]
        self.window_sampling_limit = int(self.history_size * self.pred_len)
        self.flag = flag

        self.__read_data__()

    def __read_data__(self):
        # M4Dataset.initialize()
        if self.flag == 'train':
            dataset = M4Dataset.load(training=True, dataset_file=self.root_path)
        else:
            dataset = M4Dataset.load(training=False, dataset_file=self.root_path)
        training_values = np.array(
            [v[~np.isnan(v)] for v in
             dataset.values[dataset.groups == self.seasonal_patterns]])  # split different frequencies
        self.ids = np.array([i for i in dataset.ids[dataset.groups == self.seasonal_patterns]])
        self.timeseries = [ts for ts in training_values]

    def __getitem__(self, index):
        insample = np.zeros((self.seq_len, 1))
        insample_mask = np.zeros((self.seq_len, 1))
        outsample = np.zeros((self.pred_len + self.label_len, 1))
        outsample_mask = np.zeros((self.pred_len + self.label_len, 1))  # m4 dataset

        sampled_timeseries = self.timeseries[index]
        cut_point = np.random.randint(low=max(1, len(sampled_timeseries) - self.window_sampling_limit),
                                      high=len(sampled_timeseries),
                                      size=1)[0]

        insample_window = sampled_timeseries[max(0, cut_point - self.seq_len):cut_point]
        insample[-len(insample_window):, 0] = insample_window
        insample_mask[-len(insample_window):, 0] = 1.0
        outsample_window = sampled_timeseries[
                           max(0, cut_point - self.label_len):min(len(sampled_timeseries), cut_point + self.pred_len)]
        outsample[:len(outsample_window), 0] = outsample_window
        outsample_mask[:len(outsample_window), 0] = 1.0
        return insample, outsample, insample_mask, outsample_mask

    def __len__(self):
        return len(self.timeseries)

    def inverse_transform(self, data):
        return self.scaler.inverse_transform(data)

    def last_insample_window(self):
        """
        The last window of insample size of all timeseries.
        This function does not support batching and does not reshuffle timeseries.

        :return: Last insample window of all timeseries. Shape "timeseries, insample size"
        """
        insample = np.zeros((len(self.timeseries), self.seq_len))
        insample_mask = np.zeros((len(self.timeseries), self.seq_len))
        for i, ts in enumerate(self.timeseries):
            ts_last_window = ts[-self.seq_len:]
            insample[i, -len(ts):] = ts_last_window
            insample_mask[i, -len(ts):] = 1.0
        return insample, insample_mask


class PSMSegLoader(Dataset):
    def __init__(self, args, root_path, win_size, step=1, flag="train"):
        self.flag = flag
        self.step = step
        self.win_size = win_size
        self.scaler = StandardScaler()
        train_path = os.path.join(root_path, "train.csv")
        test_path = os.path.join(root_path, "test.csv")
        label_path = os.path.join(root_path, "test_label.csv")

        if all(os.path.exists(p) for p in [train_path, test_path, label_path]):
            train_df      = pd.read_csv(train_path)
            test_df       = pd.read_csv(test_path)
            test_label_df = pd.read_csv(label_path)
        else:
            ds_data  = load_dataset(HUGGINGFACE_REPO, name="PSM-data")
            ds_label = load_dataset(HUGGINGFACE_REPO, name="PSM-label")
            train_df      = ds_data["train"].to_pandas()
            test_df       = ds_data["test"].to_pandas()
            test_label_df = ds_label[next(iter(ds_label))].to_pandas()

        data = train_df.values[:, 1:]
        data = np.nan_to_num(data)
        self.scaler.fit(data)
        data = self.scaler.transform(data)
        
        test_data = test_df.values[:, 1:]
        test_data = np.nan_to_num(test_data)
        self.test = self.scaler.transform(test_data)
        
        self.train = data
        data_len = len(self.train)
        self.val = self.train[(int)(data_len * 0.8):]
        self.test_labels = test_label_df.values[:, 1:]
        print("test:", self.test.shape)
        print("train:", self.train.shape)

    def __len__(self):
        if self.flag == "train":
            return (self.train.shape[0] - self.win_size) // self.step + 1
        elif (self.flag == 'val'):
            return (self.val.shape[0] - self.win_size) // self.step + 1
        elif (self.flag == 'test'):
            return (self.test.shape[0] - self.win_size) // self.step + 1
        else:
            return (self.test.shape[0] - self.win_size) // self.win_size + 1

    def __getitem__(self, index):
        index = index * self.step
        if self.flag == "train":
            return np.float32(self.train[index:index + self.win_size]), np.float32(self.test_labels[0:self.win_size])
        elif (self.flag == 'val'):
            return np.float32(self.val[index:index + self.win_size]), np.float32(self.test_labels[0:self.win_size])
        elif (self.flag == 'test'):
            return np.float32(self.test[index:index + self.win_size]), np.float32(
                self.test_labels[index:index + self.win_size])
        else:
            return np.float32(self.test[
                              index // self.step * self.win_size:index // self.step * self.win_size + self.win_size]), np.float32(
                self.test_labels[index // self.step * self.win_size:index // self.step * self.win_size + self.win_size])


class MSLSegLoader(Dataset):
    def __init__(self, args, root_path, win_size, step=1, flag="train"):
        self.flag = flag
        self.step = step
        self.win_size = win_size
        self.scaler = StandardScaler()
        
        train_path = os.path.join(root_path, "MSL_train.npy")
        test_path  = os.path.join(root_path, "MSL_test.npy")
        label_path = os.path.join(root_path, "MSL_test_label.npy")

        if all(os.path.exists(p) for p in [train_path, test_path, label_path]):
            train_data = np.load(train_path)
            test_data  = np.load(test_path)
            test_label = np.load(label_path)
        else:
            train_path = hf_hub_download(repo_id=HUGGINGFACE_REPO, filename="MSL/MSL_train.npy",repo_type="dataset")
            test_path  = hf_hub_download(repo_id=HUGGINGFACE_REPO, filename="MSL/MSL_test.npy",repo_type="dataset")
            label_path = hf_hub_download(repo_id=HUGGINGFACE_REPO, filename="MSL/MSL_test_label.npy",repo_type="dataset")

            train_data  = np.load(train_path)
            test_data   = np.load(test_path)
            test_label  = np.load(label_path)

        self.scaler.fit(train_data)
        train_data = self.scaler.transform(train_data)
        test_data  = self.scaler.transform(test_data)

        self.train = train_data
        self.test  = test_data
        self.test_labels = test_label

        data_len = len(self.train)
        self.val = self.train[int(data_len * 0.8):]

        print("test:", self.test.shape)
        print("train:", self.train.shape)

    def __len__(self):
        if self.flag == "train":
            return (self.train.shape[0] - self.win_size) // self.step + 1
        elif (self.flag == 'val'):
            return (self.val.shape[0] - self.win_size) // self.step + 1
        elif (self.flag == 'test'):
            return (self.test.shape[0] - self.win_size) // self.step + 1
        else:
            return (self.test.shape[0] - self.win_size) // self.win_size + 1

    def __getitem__(self, index):
        index = index * self.step
        if self.flag == "train":
            return np.float32(self.train[index:index + self.win_size]), np.float32(self.test_labels[0:self.win_size])
        elif (self.flag == 'val'):
            return np.float32(self.val[index:index + self.win_size]), np.float32(self.test_labels[0:self.win_size])
        elif (self.flag == 'test'):
            return np.float32(self.test[index:index + self.win_size]), np.float32(
                self.test_labels[index:index + self.win_size])
        else:
            return np.float32(self.test[
                              index // self.step * self.win_size:index // self.step * self.win_size + self.win_size]), np.float32(
                self.test_labels[index // self.step * self.win_size:index // self.step * self.win_size + self.win_size])


class SMAPSegLoader(Dataset):
    def __init__(self, args, root_path, win_size, step=1, flag="train"):
        self.flag = flag
        self.step = step
        self.win_size = win_size
        self.scaler = StandardScaler()
        
        train_path = os.path.join(root_path, "SMAP_train.npy")
        test_path  = os.path.join(root_path, "SMAP_test.npy")
        label_path = os.path.join(root_path, "SMAP_test_label.npy")

        if all(os.path.exists(p) for p in [train_path, test_path, label_path]):
            train_data = np.load(train_path)
            test_data  = np.load(test_path)
            test_label = np.load(label_path)
        else:
            train_path = hf_hub_download(repo_id=HUGGINGFACE_REPO, filename="SMAP/SMAP_train.npy",repo_type="dataset")
            test_path  = hf_hub_download(repo_id=HUGGINGFACE_REPO, filename="SMAP/SMAP_test.npy",repo_type="dataset")
            label_path = hf_hub_download(repo_id=HUGGINGFACE_REPO, filename="SMAP/SMAP_test_label.npy",repo_type="dataset")

            train_data  = np.load(train_path)
            test_data   = np.load(test_path)
            test_label = np.load(label_path)

        # 标准化
        self.scaler.fit(train_data)
        train_data = self.scaler.transform(train_data)
        test_data  = self.scaler.transform(test_data)

        self.train = train_data
        self.test  = test_data
        self.test_labels = test_label

        data_len = len(self.train)
        self.val = self.train[int(data_len * 0.8):]

        print("test:", self.test.shape)
        print("train:", self.train.shape)

    def __len__(self):

        if self.flag == "train":
            return (self.train.shape[0] - self.win_size) // self.step + 1
        elif (self.flag == 'val'):
            return (self.val.shape[0] - self.win_size) // self.step + 1
        elif (self.flag == 'test'):
            return (self.test.shape[0] - self.win_size) // self.step + 1
        else:
            return (self.test.shape[0] - self.win_size) // self.win_size + 1

    def __getitem__(self, index):
        index = index * self.step
        if self.flag == "train":
            return np.float32(self.train[index:index + self.win_size]), np.float32(self.test_labels[0:self.win_size])
        elif (self.flag == 'val'):
            return np.float32(self.val[index:index + self.win_size]), np.float32(self.test_labels[0:self.win_size])
        elif (self.flag == 'test'):
            return np.float32(self.test[index:index + self.win_size]), np.float32(
                self.test_labels[index:index + self.win_size])
        else:
            return np.float32(self.test[
                              index // self.step * self.win_size:index // self.step * self.win_size + self.win_size]), np.float32(
                self.test_labels[index // self.step * self.win_size:index // self.step * self.win_size + self.win_size])


class SMDSegLoader(Dataset):
    def __init__(self, args, root_path, win_size, step=100, flag="train"):
        self.flag = flag
        self.step = step
        self.win_size = win_size
        self.scaler = StandardScaler()
        
        train_path = os.path.join(root_path, "SMD_train.npy")
        test_path  = os.path.join(root_path, "SMD_test.npy")
        label_path = os.path.join(root_path, "SMD_test_label.npy")

        if all(os.path.exists(p) for p in [train_path, test_path, label_path]):
            train_data = np.load(train_path)
            test_data  = np.load(test_path)
            test_label = np.load(label_path)
        else:
            train_path = hf_hub_download(repo_id=HUGGINGFACE_REPO, filename="SMD/SMD_train.npy",repo_type="dataset")
            test_path  = hf_hub_download(repo_id=HUGGINGFACE_REPO, filename="SMD/SMD_test.npy",repo_type="dataset")
            label_path = hf_hub_download(repo_id=HUGGINGFACE_REPO, filename="SMD/SMD_test_label.npy",repo_type="dataset")

            train_data  = np.load(train_path)
            test_data   = np.load(test_path)
            test_label = np.load(label_path)
            
        self.scaler.fit(train_data)
        train_data = self.scaler.transform(train_data)
        test_data = self.scaler.transform(test_data)
        self.train = train_data
        self.test = test_data
        data_len = len(self.train)
        self.val = self.train[(int)(data_len * 0.8):]
        self.test_labels = test_label
        print("test:", self.test.shape)
        print("train:", self.train.shape)

    def __len__(self):
        if self.flag == "train":
            return (self.train.shape[0] - self.win_size) // self.step + 1
        elif (self.flag == 'val'):
            return (self.val.shape[0] - self.win_size) // self.step + 1
        elif (self.flag == 'test'):
            return (self.test.shape[0] - self.win_size) // self.step + 1
        else:
            return (self.test.shape[0] - self.win_size) // self.win_size + 1

    def __getitem__(self, index):
        index = index * self.step
        if self.flag == "train":
            return np.float32(self.train[index:index + self.win_size]), np.float32(self.test_labels[0:self.win_size])
        elif (self.flag == 'val'):
            return np.float32(self.val[index:index + self.win_size]), np.float32(self.test_labels[0:self.win_size])
        elif (self.flag == 'test'):
            return np.float32(self.test[index:index + self.win_size]), np.float32(
                self.test_labels[index:index + self.win_size])
        else:
            return np.float32(self.test[
                              index // self.step * self.win_size:index // self.step * self.win_size + self.win_size]), np.float32(
                self.test_labels[index // self.step * self.win_size:index // self.step * self.win_size + self.win_size])


class SWATSegLoader(Dataset):
    def __init__(self, args, root_path, win_size, step=1, flag="train"):
        self.flag = flag
        self.step = step
        self.win_size = win_size
        self.scaler = StandardScaler()

        train2_path = os.path.join(root_path, "swat_train2.csv")
        test_path   = os.path.join(root_path, "swat2.csv")
        if all(os.path.exists(p) for p in [train2_path, test_path]):
            train_data = pd.read_csv(train2_path)
            test_data   = pd.read_csv(test_path)
        else:
            ds = load_dataset(HUGGINGFACE_REPO, name="SWaT")
            train_data = ds["train"].to_pandas()
            test_data  = ds["test"].to_pandas()
        labels = test_data.values[:, -1:]
        train_data = train_data.values[:, :-1]
        test_data = test_data.values[:, :-1]

        self.scaler.fit(train_data)
        train_data = self.scaler.transform(train_data)
        test_data = self.scaler.transform(test_data)
        self.train = train_data
        self.test = test_data
        data_len = len(self.train)
        self.val = self.train[(int)(data_len * 0.8):]
        self.test_labels = labels
        print("test:", self.test.shape)
        print("train:", self.train.shape)

    def __len__(self):
        """
        Number of images in the object dataset.
        """
        if self.flag == "train":
            return (self.train.shape[0] - self.win_size) // self.step + 1
        elif (self.flag == 'val'):
            return (self.val.shape[0] - self.win_size) // self.step + 1
        elif (self.flag == 'test'):
            return (self.test.shape[0] - self.win_size) // self.step + 1
        else:
            return (self.test.shape[0] - self.win_size) // self.win_size + 1

    def __getitem__(self, index):
        index = index * self.step
        if self.flag == "train":
            return np.float32(self.train[index:index + self.win_size]), np.float32(self.test_labels[0:self.win_size])
        elif (self.flag == 'val'):
            return np.float32(self.val[index:index + self.win_size]), np.float32(self.test_labels[0:self.win_size])
        elif (self.flag == 'test'):
            return np.float32(self.test[index:index + self.win_size]), np.float32(
                self.test_labels[index:index + self.win_size])
        else:
            return np.float32(self.test[
                              index // self.step * self.win_size:index // self.step * self.win_size + self.win_size]), np.float32(
                self.test_labels[index // self.step * self.win_size:index // self.step * self.win_size + self.win_size])


class UEAloader(Dataset):
    """
    Dataset class for datasets included in:
        Time Series Classification Archive (www.timeseriesclassification.com)
    Argument:
        limit_size: float in (0, 1) for debug
    Attributes:
        all_df: (num_samples * seq_len, num_columns) dataframe indexed by integer indices, with multiple rows corresponding to the same index (sample).
            Each row is a time step; Each column contains either metadata (e.g. timestamp) or a feature.
        feature_df: (num_samples * seq_len, feat_dim) dataframe; contains the subset of columns of `all_df` which correspond to selected features
        feature_names: names of columns contained in `feature_df` (same as feature_df.columns)
        all_IDs: (num_samples,) series of IDs contained in `all_df`/`feature_df` (same as all_df.index.unique() )
        labels_df: (num_samples, num_labels) pd.DataFrame of label(s) for each sample
        max_seq_len: maximum sequence (time series) length. If None, script argument `max_seq_len` will be used.
            (Moreover, script argument overrides this attribute)
    """

    def __init__(self, args, root_path, file_list=None, limit_size=None, flag=None):
        self.args = args
        self.root_path = root_path
        self.flag = flag
        self.all_df, self.labels_df = self.load_all(root_path, file_list=file_list, flag=flag)
        self.all_IDs = self.all_df.index.unique()  # all sample IDs (integer indices 0 ... num_samples-1)

        if limit_size is not None:
            if limit_size > 1:
                limit_size = int(limit_size)
            else:  # interpret as proportion if in (0, 1]
                limit_size = int(limit_size * len(self.all_IDs))
            self.all_IDs = self.all_IDs[:limit_size]
            self.all_df = self.all_df.loc[self.all_IDs]

        # use all features
        self.feature_names = self.all_df.columns
        self.feature_df = self.all_df

        # pre_process
        normalizer = Normalizer()
        self.feature_df = normalizer.normalize(self.feature_df)
        print(len(self.all_IDs))

    def _resolve_ts_path(self, root_path, dataset_name, flag):
        split = "TRAIN" if "train" in str(flag).lower() else "TEST"
        fname = f"{dataset_name}_{split}.ts"
        local = os.path.join(root_path, fname)
        if os.path.exists(local):
            return local
        return hf_hub_download(HUGGINGFACE_REPO, filename=f"{dataset_name}/{fname}", repo_type="dataset")

    def load_all(self, root_path, file_list=None, flag=None):
        """
        Loads datasets from ts files contained in `root_path` into a dataframe, optionally choosing from `pattern`
        Args:
            root_path: directory containing all individual .ts files
            file_list: optionally, provide a list of file paths within `root_path` to consider.
                Otherwise, entire `root_path` contents will be used.
        Returns:
            all_df: a single (possibly concatenated) dataframe with all data corresponding to specified files
            labels_df: dataframe containing label(s) for each sample
        """
        # Select paths for training and evaluation
        dataset_name = self.args.model_id
        ts_path = self._resolve_ts_path(root_path, dataset_name, flag or "train")

        all_df, labels_df = self.load_single(ts_path)
        return all_df, labels_df

    def load_single(self, filepath):
        # UEA's text .ts format is separate from Apache's binary flight records.
        from aeon.datasets import load_from_ts_file

        series, labels = load_from_ts_file(filepath)
        df = pd.DataFrame([[pd.Series(channel) for channel in sample] for sample in series])
        labels = pd.Series(labels, dtype="category")
        self.class_names = labels.cat.categories
        labels_df = pd.DataFrame(labels.cat.codes,
                                 dtype=np.int8)  # int8-32 gives an error when using nn.CrossEntropyLoss

        lengths = df.applymap(
            lambda x: len(x)).values  # (num_samples, num_dimensions) array containing the length of each series

        horiz_diffs = np.abs(lengths - np.expand_dims(lengths[:, 0], -1))

        if np.sum(horiz_diffs) > 0:  # if any row (sample) has varying length across dimensions
            df = df.applymap(subsample)

        lengths = df.applymap(lambda x: len(x)).values
        vert_diffs = np.abs(lengths - np.expand_dims(lengths[0, :], 0))
        if np.sum(vert_diffs) > 0:  # if any column (dimension) has varying length across samples
            self.max_seq_len = int(np.max(lengths[:, 0]))
        else:
            self.max_seq_len = lengths[0, 0]

        # First create a (seq_len, feat_dim) dataframe for each sample, indexed by a single integer ("ID" of the sample)
        # Then concatenate into a (num_samples * seq_len, feat_dim) dataframe, with multiple rows corresponding to the
        # sample index (i.e. the same scheme as all datasets in this project)

        df = pd.concat((pd.DataFrame({col: df.loc[row, col] for col in df.columns}).reset_index(drop=True).set_index(
            pd.Series(lengths[row, 0] * [row])) for row in range(df.shape[0])), axis=0)

        # Replace NaN values
        grp = df.groupby(by=df.index)
        df = grp.transform(interpolate_missing)

        return df, labels_df

    def instance_norm(self, case):
        if self.root_path.count('EthanolConcentration') > 0:  # special process for numerical stability
            mean = case.mean(0, keepdim=True)
            case = case - mean
            stdev = torch.sqrt(torch.var(case, dim=1, keepdim=True, unbiased=False) + 1e-5)
            case /= stdev
            return case
        else:
            return case

    def __getitem__(self, ind):
        batch_x = self.feature_df.loc[self.all_IDs[ind]].values
        labels = self.labels_df.loc[self.all_IDs[ind]].values
        if self.flag == "TRAIN" and self.args.augmentation_ratio > 0:
            num_samples = len(self.all_IDs)
            num_columns = self.feature_df.shape[1]
            seq_len = int(self.feature_df.shape[0] / num_samples)
            batch_x = batch_x.reshape((1, seq_len, num_columns))
            batch_x, labels, augmentation_tags = run_augmentation_single(batch_x, labels, self.args)

            batch_x = batch_x.reshape((1 * seq_len, num_columns))

        return self.instance_norm(torch.from_numpy(batch_x)), \
               torch.from_numpy(labels)

    def __len__(self):
        return len(self.all_IDs)


def _pneuma_input(args, root_path, forecast=False, anchor=None, normal_only=False):
    subset = pneuma_subset(args, root_path)
    if not subset:
        raise ValueError("Specify --pneuma_subset for a Pneuma ZIP or a directory containing multiple subsets.")
    return read_pneuma(
        root_path, subset,
        anchor=getattr(args, 'pneuma_anchor', 'predict_2_3') if forecast else anchor,
        history=getattr(args, 'pneuma_history', 0) if forecast else 0,
        channel=getattr(args, 'pneuma_channel', None) if forecast else None,
        normal_history=getattr(args, 'pneuma_normal_history', False),
        max_per_class=getattr(args, 'pneuma_max_per_class', 0),
        selection=getattr(args, 'pneuma_selection', None),
        normal_only=normal_only,
    )


class QARFlightDataset(Dataset):
    """One transition-aligned Apache TsFile sequence and warning label per flight."""

    SPLIT_RATIOS = (0.7, 0.1, 0.2)

    @classmethod
    def _split_bounds(cls, n):
        boundary = os.environ.get('QAR_SPLIT_BOUNDARY', 'legacy_float')
        if boundary == 'integer':
            return n * 7 // 10, n * 8 // 10
        train_ratio, val_ratio, _ = cls.SPLIT_RATIOS
        train_end = int(n * train_ratio)
        if boundary == 'floor_sum':
            return train_end, train_end + int(n * val_ratio)
        return train_end, int(n * (train_ratio + val_ratio))

    @classmethod
    def _split_by_flag(cls, items, flag, key_fn=None):
        """Deterministic chronological TRAIN/VAL/TEST split."""
        flag = str(flag).upper()
        items = list(items)
        if key_fn is not None:
            items = sorted(items, key=key_fn)
        train_end, val_end = cls._split_bounds(len(items))
        if flag == 'TRAIN':
            return items[:train_end]
        if flag in ('VAL', 'VALI', 'VALID', 'VALIDATION'):
            return items[train_end:val_end]
        if flag == 'TEST':
            return items[val_end:]
        raise ValueError('Unsupported QAR split flag: {}'.format(flag))

    @classmethod
    def _split_bounds_keep_test(cls, n):
        """70/10/20 split bounds while keeping a non-empty test split when possible."""
        n = int(n)
        if n <= 0:
            return 0, 0
        if n == 1:
            return 0, 0
        if n == 2:
            return 1, 1
        train_end, val_end = cls._split_bounds(n)
        train_end = max(1, min(train_end, n - 2))
        val_end = max(train_end + 1, min(val_end, n - 1))
        return train_end, val_end

    @classmethod
    def _split_by_flag_per_class(cls, items, flag, label_fn, key_fn=None):
        """Per-class chronological TRAIN/VAL/TEST split.

        Each label is sorted independently and split 70/10/20.  This guarantees
        that the TEST split contains samples from every class that exists in the
        dataset whenever that class has at least one sample, while still keeping
        train/val/test sample sets disjoint.
        """
        flag = str(flag).upper()
        groups = {}
        for item in list(items):
            groups.setdefault(int(label_fn(item)), []).append(item)

        selected = []
        for _, group in sorted(groups.items(), key=lambda kv: kv[0]):
            if key_fn is not None:
                group = sorted(group, key=key_fn)
            else:
                group = list(group)
            train_end, val_end = cls._split_bounds_keep_test(len(group))
            if flag == 'TRAIN':
                selected.extend(group[:train_end])
            elif flag in ('VAL', 'VALI', 'VALID', 'VALIDATION'):
                selected.extend(group[train_end:val_end])
            elif flag == 'TEST':
                selected.extend(group[val_end:])
            else:
                raise ValueError('Unsupported QAR split flag: {}'.format(flag))

        if key_fn is not None:
            selected = sorted(selected, key=key_fn)
        return selected

    def __init__(self, args, root_path, flag='TRAIN', shift_a=None):
        if shift_a is None:
            shift_a = getattr(args, 'phase_a_shift', 0)
        self.shift_a = self._parse_shift(shift_a)
        if not isinstance(self.shift_a, int) or self.shift_a not in (0, -80):
            raise ValueError('Pneuma TsFiles use the fixed phase anchors from the release. Use the default phase setting.')

        anchor, self.ranking_rule = classification_protocol(pneuma_subset(args, root_path))
        batch = _pneuma_input(args, root_path, anchor=anchor)
        self.args = args
        self.root_path = root_path
        self.flag = str(flag).upper()
        self._x = batch['x']
        self._mask = batch['mask']
        # Exp_Classification uses these labels to compute training-split class weights.
        self._compact_labels = batch['labels']
        self.class_names = batch['class_names'].tolist()
        self.feature_cols = batch['feature_cols'].tolist()
        self.max_seq_len = self._x.shape[1]
        self.feature_df = pd.DataFrame(columns=self.feature_cols)
        sources, times = batch['sources'], batch['time_keys']
        indices = np.arange(len(self._compact_labels))

        def time_order(i):
            return int(times[i]), str(sources[i]), int(i)

        if getattr(args, 'qar_split_strategy', 'chrono') == 'per_class_chrono':
            self.samples = self._split_by_flag_per_class(
                indices, self.flag, label_fn=self._compact_labels.__getitem__, key_fn=time_order)
        else:
            self.samples = self._split_by_flag(indices, self.flag, key_fn=time_order)
        print(f'{self.flag} samples: {len(self.samples)} (QAR input: {root_path})')

    @staticmethod
    def _parse_shift(sa):
        """规范偏移量配置为 int 或 [min, max]。
        int -> int; "n" -> int; "min,max" -> [min, max]; list/tuple -> 原样。
        """
        if isinstance(sa, str):
            sa = sa.strip()
            if ',' in sa:
                parts = [float(x) for x in sa.split(',')]
                return [int(parts[0]), int(parts[1])]
            return int(float(sa))
        return sa

    def __getitem__(self, idx):
        row = self.samples[idx]
        return (
            torch.from_numpy(self._x[row]),
            torch.tensor([self._compact_labels[row]], dtype=torch.long),
            torch.from_numpy(self._mask[row]),
        )

    def __len__(self):
        return len(self.samples)


# Both public classification dataset names use the same release windows.
QARFlightDatasetShift = QARFlightDataset


class QARCompactAnomalyDataset(Dataset):
    """
    One-class anomaly-detection adapter for QAR flight windows.

    Each sample contains one flight's transition-aligned sequence:
        x:      (N, T, C)
        mask:   (N, T)
        labels: (N,), where 0 is normal and non-zero is abnormal/fault.

    For anomaly detection we avoid using fault samples during training:
        train: chronological first 70% of normal samples
        val:   chronological next 10% of normal samples
        test:  chronological last 20% of normal samples + chronological last
               20% of fault samples

    Each long compact sequence is deterministically resampled to ``win_size``
    points using evenly spaced indices over the whole condition window. This
    keeps the full condition context while making reconstruction models cheap
    enough to run across all QAR datasets.
    """

    NORMAL_SPLIT_RATIOS = (0.7, 0.1, 0.2)

    def __init__(self, args, root_path, win_size, step=1, flag="train"):
        self.args = args
        self.root_path = root_path
        self.win_size = int(win_size)
        self.step = step
        self.flag = str(flag).lower()
        if self.flag in ('vali', 'valid', 'validation'):
            self.flag = 'val'
        if self.flag == 'thre':
            self.flag = 'threshold'
        if self.flag not in ('train', 'val', 'threshold', 'test'):
            raise ValueError(
                'QARCompactAnomalyDataset flag must be train/val/threshold/test, got {}'.format(flag))

        cache_path = str(root_path)
        cache = _pneuma_input(args, root_path, anchor=getattr(args, 'pneuma_anomaly_anchor', None))
        x = np.asarray(cache['x'], dtype=np.float32)
        if x.ndim != 3:
            raise ValueError('Expected compact x with shape (N,T,C), got {}'.format(x.shape))
        self._x = x
        self._labels = cache['labels'].astype(np.int64, copy=False) if 'labels' in cache else np.zeros(x.shape[0], dtype=np.int64)
        if 'mask' in cache:
            self._mask = np.asarray(cache['mask'], dtype=np.float32)
        else:
            self._mask = np.ones(x.shape[:2], dtype=np.float32)

        if 'feature_cols' in cache:
            self.feature_cols = cache['feature_cols'].astype(str).tolist()
        else:
            self.feature_cols = ['var_{}'.format(i) for i in range(x.shape[2])]
        self.feature_df = pd.DataFrame(columns=self.feature_cols)
        self.max_seq_len = self.win_size
        self.class_names = list(CLASS_LABELS)

        if 'sources' in cache:
            self._sources = cache['sources'].astype(str)
        else:
            self._sources = np.asarray([str(i) for i in range(self._labels.shape[0])])
        if 'time_keys' in cache:
            self._time_keys = cache['time_keys'].astype(np.int64, copy=False)
        else:
            self._time_keys = np.asarray([qar_time_key_int(src) for src in self._sources], dtype=np.int64)

        all_indices = np.arange(self._labels.shape[0], dtype=np.int64)
        normal_indices = all_indices[self._labels == 0]
        fault_indices = all_indices[self._labels != 0]

        def sorted_indices(indices):
            return sorted(
                [int(i) for i in indices],
                key=lambda i: (int(self._time_keys[i]), str(self._sources[i]), int(i)),
            )

        def split_group(indices):
            ordered = sorted_indices(indices)
            train_end, val_end = QARFlightDataset._split_bounds_keep_test(len(ordered))
            return ordered[:train_end], ordered[train_end:val_end], ordered[val_end:]

        normal_train, normal_val, normal_test = split_group(normal_indices)
        _fault_train_unused, fault_val, fault_test = split_group(fault_indices)

        if self.flag == 'train':
            selected = normal_train
        elif self.flag == 'val':
            selected = normal_val
            if not selected:
                selected = normal_train[-1:]
        elif self.flag == 'threshold':
            selected = sorted(
                list(normal_val) + list(fault_val),
                key=lambda i: (int(self._time_keys[i]), str(self._sources[i]), int(i)),
            )
            if not selected:
                selected = normal_val if normal_val else normal_train[-1:]
        else:
            selected = sorted(
                list(normal_test) + list(fault_test),
                key=lambda i: (int(self._time_keys[i]), str(self._sources[i]), int(i)),
            )

        self.samples = np.asarray(selected, dtype=np.int64)
        if self.samples.size == 0:
            raise ValueError(
                f'Empty {self.flag} split for QAR anomaly detection in {cache_path}. '
                f'Eligible flights before splitting: {len(normal_indices)} normal, {len(fault_indices)} warning. '
                'One-class training requires eligible normal flights.'
            )

        selected_labels = (self._labels[self.samples] != 0).astype(np.int64)
        counts = np.bincount(selected_labels, minlength=2)
        first_i = int(self.samples[0])
        last_i = int(self.samples[-1])
        print('{} samples: {} (QAR anomaly input: {}, x_shape={}, seq_len={}, normal/fault={}, time_range={}..{})'.format(
            self.flag,
            int(self.samples.size),
            cache_path,
            tuple(self._x.shape),
            self.win_size,
            counts.tolist(),
            int(self._time_keys[first_i]),
            int(self._time_keys[last_i]),
        ))

    def _resample(self, seq):
        t_len = seq.shape[0]
        if t_len == self.win_size:
            return seq.astype(np.float32, copy=False)
        if t_len > self.win_size:
            idx = np.linspace(0, t_len - 1, self.win_size)
            idx = np.rint(idx).astype(np.int64)
            return seq[idx].astype(np.float32, copy=False)
        out = np.zeros((self.win_size, seq.shape[1]), dtype=np.float32)
        out[:t_len] = seq
        return out

    def __getitem__(self, index):
        cache_idx = int(self.samples[index])
        seq = self._resample(self._x[cache_idx])
        label = 1 if int(self._labels[cache_idx]) != 0 else 0
        label_seq = np.full((self.win_size,), label, dtype=np.float32)
        return seq, label_seq

    def __len__(self):
        return int(self.samples.size)


class QARCompactForecastDataset(Dataset):
    """
    Forecasting adapter for QAR flight windows.

    Each target flight and every flight in its optional history is normal:
        x:    (N, T, C)
        mask: (N, T)

    For long-term forecasting we keep the split at the flight/window level instead
    of concatenating all flights into one artificial time series.  Each sample uses
    the first ``seq_len`` points as encoder input and predicts the following
    ``pred_len`` points.  ``seq_y`` follows the Time-Series-Library convention:
    it contains ``label_len`` known decoder points plus ``pred_len`` future points.
    """

    SPLIT_RATIOS = (0.7, 0.1, 0.2)

    def __init__(self, args, root_path, flag='train', size=None,
                 features='M', data_path=None,
                 target='OT', scale=False, timeenc=1, freq='h', seasonal_patterns=None):
        if size is None:
            self.seq_len = 60
            self.label_len = 20
            self.pred_len = 20
        else:
            self.seq_len, self.label_len, self.pred_len = size

        self.args = args
        self.root_path = root_path
        self.flag = str(flag).lower()
        self.features = features
        self.target = target
        self.scale = False
        self.timeenc = timeenc
        self.freq = freq

        if self.flag not in ('train', 'val', 'test'):
            raise ValueError('QARCompactForecastDataset flag must be train/val/test, got {}'.format(flag))

        cache_path = str(root_path)
        cache = _pneuma_input(args, root_path, forecast=True, normal_only=True)
        x = np.asarray(cache['x'], dtype=np.float32)
        if x.ndim != 3:
            raise ValueError('Expected compact x with shape (N,T,C), got {}'.format(x.shape))

        labels = cache['labels'].astype(np.int64, copy=False) if 'labels' in cache else np.zeros(x.shape[0], dtype=np.int64)
        if 'mask' in cache:
            mask = np.asarray(cache['mask'], dtype=np.float32)
        else:
            mask = np.ones(x.shape[:2], dtype=np.float32)

        if 'feature_cols' in cache:
            self.feature_cols = cache['feature_cols'].astype(str).tolist()
        else:
            self.feature_cols = ['var_{}'.format(i) for i in range(x.shape[2])]

        required_len = self.seq_len + self.pred_len
        if x.shape[1] < required_len:
            raise ValueError(
                'Forecast window too short: T={}, need seq_len + pred_len = {}'.format(
                    x.shape[1], required_len))

        valid_prefix = mask[:, :required_len].sum(axis=1) >= required_len
        self._all_x = x
        self._all_labels = labels
        self._all_mask = mask
        self.cache_path = cache_path
        self.max_seq_len = int(x.shape[1])
        self.feature_df = pd.DataFrame(columns=self.feature_cols)
        self.class_names = [name for name, label in CLASS_LABELS.items() if label in np.unique(labels)]

        if 'sources' in cache:
            self._sources = cache['sources'].astype(str)
        else:
            self._sources = np.asarray([str(i) for i in range(labels.shape[0])])
        if 'time_keys' in cache:
            self._time_keys = cache['time_keys'].astype(np.int64, copy=False)
        else:
            self._time_keys = np.asarray([qar_time_key_int(src) for src in self._sources], dtype=np.int64)

        valid_indices = np.flatnonzero(valid_prefix)
        split_strategy = getattr(args, 'qar_split_strategy', 'chrono')
        if split_strategy == 'per_class_chrono':
            selected = QARFlightDataset._split_by_flag_per_class(
                valid_indices,
                self.flag,
                label_fn=lambda i: int(labels[int(i)]),
                key_fn=lambda i: (int(self._time_keys[int(i)]), str(self._sources[int(i)]), int(i)),
            )
        else:
            selected = QARFlightDataset._split_by_flag(
                valid_indices,
                self.flag,
                key_fn=lambda i: (int(self._time_keys[int(i)]), str(self._sources[int(i)]), int(i)),
            )
        self.samples = np.asarray(selected, dtype=np.int64)
        if len(self.samples) == 0:
            raise ValueError(
                'No valid QAR forecast samples for flag={} in {}; check mask/window length.'.format(
                    self.flag, cache_path))

        # Four zero-valued temporal covariates match the default timeF+h embedding.
        # Relative ordering is still available through the model's positional embedding.
        self._stamp = np.zeros((self.max_seq_len, 4), dtype=np.float32)

        zero_rate = sum(not np.any(x[i]) for i in self.samples) / len(self.samples)
        first_i = int(self.samples[0])
        last_i = int(self.samples[-1])
        print('{} samples: {} (QAR forecast input: {}, x_shape={}, zero_window_rate={:.6f}, time_range={}..{})'.format(
            self.flag, len(self.samples), cache_path, tuple(x.shape), zero_rate,
            int(self._time_keys[first_i]), int(self._time_keys[last_i])))

    def __getitem__(self, index):
        cache_idx = int(self.samples[index])
        seq = self._all_x[cache_idx]

        s_begin = 0
        s_end = s_begin + self.seq_len
        r_begin = s_end - self.label_len
        r_end = r_begin + self.label_len + self.pred_len

        seq_x = seq[s_begin:s_end]
        seq_y = seq[r_begin:r_end]
        seq_x_mark = self._stamp[s_begin:s_end]
        seq_y_mark = self._stamp[r_begin:r_end]
        return seq_x, seq_y, seq_x_mark, seq_y_mark

    def __len__(self):
        return len(self.samples)

    def inverse_transform(self, data):
        return data


class QARForecastAnomalyDataset(Dataset):
    """
    Forecast-error anomaly adapter for QAR flight windows.

    Each sample contains one flight/condition window:

        x:      (N, T, C)
        mask:   (N, T)
        labels: (N,), 0=normal, non-zero=fault

    This dataset keeps the forecasting layout used by ``QARCompactForecastDataset``
    but changes the split for anomaly detection:

        train:     chronological first 70% of normal samples only
        val:       chronological next 10% of normal samples only
        threshold: validation normal + validation fault samples
        test:      chronological last 20% of normal + last 20% of fault samples

    Fault samples are never used for fitting model weights.  They can be used in
    the ``threshold`` split only when the experiment explicitly asks for
    supervised threshold selection, e.g. ``anomaly_threshold_source`` set to
    ``val_mixed_best_f1``.  This avoids selecting a threshold on the test set.
    """

    SPLIT_RATIOS = (0.7, 0.1, 0.2)

    def __init__(self, args, root_path, flag='train', size=None,
                 features='M', data_path=None,
                 target='OT', scale=False, timeenc=1, freq='h', seasonal_patterns=None):
        if size is None:
            self.seq_len = 60
            self.label_len = 20
            self.pred_len = 20
        else:
            self.seq_len, self.label_len, self.pred_len = [int(v) for v in size]

        self.args = args
        self.root_path = root_path
        self.flag = str(flag).lower()
        if self.flag in ('vali', 'valid', 'validation'):
            self.flag = 'val'
        if self.flag == 'thre':
            self.flag = 'threshold'
        if self.flag not in ('train', 'val', 'threshold', 'test'):
            raise ValueError('QARForecastAnomalyDataset flag must be train/val/threshold/test, got {}'.format(flag))

        self.features = features
        self.target = target
        self.scale = False
        self.timeenc = timeenc
        self.freq = freq

        cache_path = str(root_path)
        cache = _pneuma_input(args, root_path, forecast=True)
        x = np.asarray(cache['x'], dtype=np.float32)
        if x.ndim != 3:
            raise ValueError('Expected compact x with shape (N,T,C), got {}'.format(x.shape))
        labels = cache['labels'].astype(np.int64, copy=False) if 'labels' in cache else np.zeros(x.shape[0], dtype=np.int64)
        mask = np.asarray(cache['mask'], dtype=np.float32) if 'mask' in cache else np.ones(x.shape[:2], dtype=np.float32)

        if 'feature_cols' in cache:
            self.feature_cols = cache['feature_cols'].astype(str).tolist()
        else:
            self.feature_cols = ['var_{}'.format(i) for i in range(x.shape[2])]

        if 'sources' in cache:
            sources = cache['sources'].astype(str)
        else:
            sources = np.asarray([str(i) for i in range(labels.shape[0])])
        if 'time_keys' in cache:
            time_keys = cache['time_keys'].astype(np.int64, copy=False)
        else:
            time_keys = np.asarray([qar_time_key_int(src) for src in sources], dtype=np.int64)

        required_len = self.seq_len + self.pred_len
        if x.shape[1] < required_len:
            raise ValueError(
                'Forecast anomaly window too short: T={}, need seq_len + pred_len = {}'.format(
                    x.shape[1], required_len))

        valid_prefix = mask[:, :required_len].sum(axis=1) >= required_len
        all_indices = np.flatnonzero(valid_prefix)
        normal_indices = all_indices[labels[all_indices] == 0]
        fault_indices = all_indices[labels[all_indices] != 0]

        def sorted_indices(indices):
            return sorted(
                [int(i) for i in indices],
                key=lambda i: (int(time_keys[i]), str(sources[i]), int(i)),
            )

        def split_group(indices):
            ordered = sorted_indices(indices)
            train_end, val_end = QARFlightDataset._split_bounds_keep_test(len(ordered))
            return ordered[:train_end], ordered[train_end:val_end], ordered[val_end:]

        normal_train, normal_val, normal_test = split_group(normal_indices)
        _fault_train_discard, fault_val, fault_test = split_group(fault_indices)

        if self.flag == 'train':
            selected = normal_train
        elif self.flag == 'val':
            selected = normal_val if normal_val else normal_train[-1:]
        elif self.flag == 'threshold':
            selected = sorted(
                list(normal_val) + list(fault_val),
                key=lambda i: (int(time_keys[i]), str(sources[i]), int(i)),
            )
            if not selected:
                selected = normal_val if normal_val else normal_train[-1:]
        else:
            selected = sorted(
                list(normal_test) + list(fault_test),
                key=lambda i: (int(time_keys[i]), str(sources[i]), int(i)),
            )

        if not selected:
            raise ValueError('No valid QAR forecast anomaly samples for flag={} in {}'.format(self.flag, cache_path))

        self._all_x = x
        self._all_labels = (labels != 0).astype(np.int64)
        self._all_mask = mask
        self._sources = sources
        self._time_keys = time_keys
        self.samples = np.asarray(selected, dtype=np.int64)
        self.cache_path = cache_path
        self.max_seq_len = int(x.shape[1])
        self.feature_df = pd.DataFrame(columns=self.feature_cols)
        self.class_names = list(CLASS_LABELS)
        self._stamp = np.zeros((self.max_seq_len, 4), dtype=np.float32)

        selected_labels = self._all_labels[self.samples]
        counts = np.bincount(selected_labels, minlength=2)
        first_i = int(self.samples[0])
        last_i = int(self.samples[-1])
        print('{} samples: {} (QAR forecast anomaly input: {}, x_shape={}, labels={}, time_range={}..{})'.format(
            self.flag,
            len(self.samples),
            cache_path,
            tuple(x.shape),
            counts.tolist(),
            int(time_keys[first_i]),
            int(time_keys[last_i]),
        ))

    def __getitem__(self, index):
        cache_idx = int(self.samples[index])
        seq = self._all_x[cache_idx]

        s_begin = 0
        s_end = s_begin + self.seq_len
        r_begin = s_end - self.label_len
        r_end = r_begin + self.label_len + self.pred_len

        seq_x = seq[s_begin:s_end]
        seq_y = seq[r_begin:r_end]
        seq_x_mark = self._stamp[s_begin:s_end]
        seq_y_mark = self._stamp[r_begin:r_end]
        label = np.asarray([self._all_labels[cache_idx]], dtype=np.int64)
        return seq_x, seq_y, seq_x_mark, seq_y_mark, label

    def __len__(self):
        return len(self.samples)

    def inverse_transform(self, data):
        return data
