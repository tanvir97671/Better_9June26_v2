import numpy as np
import pandas as pd
import os.path as osp
import torch
import h5py
from torch.utils.data import Dataset
from scipy.signal import stft
from tqdm import tqdm
from sklearn.model_selection import train_test_split
from . import register_dataset
from .base_dataset import BaseDataset

@register_dataset("RadChar")
class RadChar(BaseDataset):
    _processed_splits_cache = {}
    @classmethod
    def create(cls, dataset_path=None, *args, **kwargs):
        cls.split_list = ["train", "valid", "test"]
        cls.classes = ["coherent_pulse_train", "barker_code", "polyphase_barker_code",
                       "frank_code", "linear_frequency_modulated"]
        cls.signal_length = 512

        if dataset_path is None:
            dataset_path = osp.dirname(osp.abspath(__file__))

        with h5py.File(osp.join(dataset_path, "RadChar", "RadChar-Baseline.h5")) as h5file:
            IQ_data = h5file["iq"][:]
            I = IQ_data.real
            Q = IQ_data.imag
            cls.samples = np.stack([I, Q], axis=1)
            cls.labels = h5file["labels"]["signal_type"]
            cls.SNR = h5file["labels"]["signal_to_noise_ratio"]
            h5file.close()


    def __init__(self, split="train", test_size=0.2, val_size=0.25, target_class=None, *args, **kwargs):
        if not hasattr(RadChar, "samples"):
            raise ValueError("The RadChar dataset is not created, please use RadChar.create() to create instance.")
        if split not in self.split_list:
            raise ValueError(f"The split type {split} is not supported!")

        self.split_id = self.split_list.index(split)
        if target_class is not None:
            cache_key = (test_size, val_size, tuple(target_class))
        else:
            cache_key = (test_size, val_size, target_class)


        if cache_key not in RadChar._processed_splits_cache:
            if target_class is not None:
                indices = []
                common_class = []
                for label in target_class:
                    if label in self.classes:
                        common_class.append(label)
                for index, label in enumerate(self.labels):
                    if self.classes[label] in common_class:
                        indices.append(index)
                samples = self.samples[indices]
                SNR = self.SNR[indices]
                labels = self.labels[indices]
                label_to_new = {original_label: new_idx for new_idx, original_label in enumerate(common_class)}
                labels = np.array([label_to_new[self.classes[x]] for x in labels])
                self.classes = common_class
            else:
                samples = self.samples
                SNR = self.SNR
                labels = self.labels

            if "minSNR" in kwargs:
                minSNR = kwargs["minSNR"]
            else:
                minSNR = -20
            if "maxSNR" in kwargs:
                maxSNR = kwargs["maxSNR"]
            else:
                maxSNR = 20

            self.minSNR = minSNR
            self.maxSNR = maxSNR
            self.SNR_list = range(minSNR, maxSNR + 1, 1)

            X, x, Y, y, SNR_tr, SNR_te = train_test_split(
                                        samples, 
                                        labels, 
                                        SNR, 
                                        test_size=test_size,
                                        random_state=233,
                                        stratify=labels)

            self.train_dataset = [[],[],[]]
            self.val_dataset = [[],[],[]]
            self.test_dataset = [[],[],[]]

            train, val, train_label, val_label, SNR_tr, SNR_va = train_test_split(X, Y, SNR_tr, test_size=val_size,
                                                                                random_state=233,
                                                                                stratify=Y)
            self.train_dataset[0].extend(train)
            self.train_dataset[1].extend(train_label)
            self.train_dataset[2].extend(SNR_tr)
            self.val_dataset[0].extend(val)
            self.val_dataset[1].extend(val_label)
            self.val_dataset[2].extend(SNR_va)
            self.test_dataset[0].extend(x)
            self.test_dataset[1].extend(y)
            self.test_dataset[2].extend(SNR_te)
            self.dataset = [self.train_dataset, self.val_dataset, self.test_dataset]

            if "target_class" in kwargs:
                self.classes = common_class
            splits = {"dataset": self.dataset,
                      "classes": self.classes,
                      "SNR_list": self.SNR_list,
                      "minSNR": self.minSNR,
                      "maxSNR": self.maxSNR}
            RadChar._processed_splits_cache[cache_key] = splits
        else:
            cached_data = RadChar._processed_splits_cache[cache_key]
            self.dataset = cached_data["dataset"]
            self.classes = cached_data["classes"]
            self.SNR_list = cached_data["SNR_list"]
            self.minSNR = cached_data["minSNR"]
            self.maxSNR = cached_data["maxSNR"]

    def __len__(self):
        return len(self.dataset[self.split_id][1])

    def __getitem__(self, idx):
        return torch.Tensor(self.dataset[self.split_id][0][idx]),\
            torch.tensor(self.dataset[self.split_id][1][idx], dtype=torch.long),\
            self.dataset[self.split_id][2][idx]

    def get_pretrain_data(self):
        return np.array(self.train_dataset[0]), np.array(self.train_dataset[1]), np.array(self.train_dataset[2])

