import numpy as np
import torch
from torch.utils.data import random_split
from sklearn.preprocessing import StandardScaler
from neuraldecoding.dataaugmentation import SequenceScaler
import pandas as pd
import glob
import os
import re
from pynwb import NWBFile, TimeSeries, NWBHDF5IO
from typing import Dict, List, Optional, Tuple, Union
from datetime import datetime
import pickle
import warnings

def extract_dates_from_filenames(data_path):
    # Find all matching .pkl files
    pkl_files = glob.glob(os.path.join(data_path, '*_preprocess.pkl'))

    dates = []
    for file_path in pkl_files:
        filename = os.path.basename(file_path)
        match = re.match(r'(\d{4}-\d{2}-\d{2})_preprocess\.pkl', filename)
        if match:
            dates.append(match.group(1))

    dates = np.asarray([datetime.strptime(date, '%Y-%m-%d') for date in dates])
    return dates #sorted(dates) 

def load_day(date, data_path):
        file = os.path.join(data_path, f'{date.strftime("%Y-%m-%d")}_preprocess.pkl')

        with open(file, 'rb') as f:
            data_CO, data_RD = pickle.load(f)
        
        return data_CO, data_RD

def load_one_nwb(fp: str) -> dict:
    with NWBHDF5IO(fp, "r", load_namespaces=True) as io:
        nwb = io.read()
        ana = nwb.analysis  # TimeSeries are stored only here

        # helper → fetch from /analysis or raise clear error
        def ts(name: str):
            try:
                return ana[name]
            except KeyError as e:
                raise KeyError(
                    f"TimeSeries '{name}' not in /analysis of '{fp}'"
                ) from e

        # --- time and kinematics ---
        t_sec = ts("index_position").timestamps[:]
        time_ms = (np.round(t_sec * 1000)).astype(np.int32)

        finger_kinematics = np.column_stack(
            [
                ts(n).data[:].ravel()
                for n in (
                    "index_position",
                    "mrs_position",
                    "index_velocity",
                    "mrs_velocity",
                )
            ]
        ).astype(np.float64)

        # --- neural features ---
        sbp = (ts("SpikingBandPower").data[:] / 0.25).astype(np.float64)
        tcfr = ts("ThresholdCrossings").data[:].astype(np.int16)

        # --- trial info ---
        tr = nwb.trials.to_dataframe()
        trial_number = tr["trial_number"].to_numpy()
        trial_count = tr["trial_count"].to_numpy()
        target_positions = tr[
            ["index_target_position", "mrs_target_position"]
        ].to_numpy()
        run_id = tr["run_id"].iloc[0]
        target_style = tr["target_style"]
        trial_timeout = tr["trial_timeout"]

        trial_index = np.searchsorted(t_sec, tr["start_time"].to_numpy()).astype(
            np.int32
        )

        return dict(
            trial_number=trial_number,
            trial_count=trial_count,
            target_positions=target_positions,
            trial_timeout=trial_timeout,
            time=time_ms,
            finger_kinematics=finger_kinematics,
            sbp=sbp,
            tcfr=tcfr,
            trial_index=trial_index,
            target_style=target_style[0],
            run_id=np.full_like(trial_number, run_id),
        )
    
def neural_finger_from_dict(dict, neural_type):
    neural = dict[neural_type]
    finger = dict['finger_kinematics']
    trial_idx = dict['trial_index']
    return (neural, finger), trial_idx

def data_split_trial(x, y, trial_idx=None, split_ratio=0.8, seed=42, shuffle=False, return_masks=False, dataset_ratio=1.0, val_run=None):
    """
    Split (x, y) into train/(val)/test.
    - If trial_idx is provided and non-empty, split by whole trials.
      trial_idx is interpreted as the start index of each trial (sorted or not).
    - If trial_idx is None or empty, split by samples.
    - Shuffles only when shuffle=True (seeded).
    - If split_ratio is a tuple, split into train/val/test.
    - Split by dataset for balance (e.g. 1/3 for train, 1/3 for val, 1/3 for test).
    - If val_run is provided, take that run as validation, instead of using ratios. Only configured for direct split.
      If split_ratio is a tuple, the first value is used for train, the third for test.
    Returns: [(x_train, y_train), (x_test, y_test)] or [(x_train, y_train), (x_val, y_val), (x_test, y_test)]
    """
    n = len(x)
    if len(y) != n:
        raise ValueError("x and y must have the same length.")
    
    if isinstance(dataset_ratio, (int, float)):
        dataset_ratio = [dataset_ratio]
    
    assert sum(dataset_ratio) == 1, "dataset_ratio must sum to 1"

    g = torch.Generator().manual_seed(seed)
    device = x.device if torch.is_tensor(x) else torch.device('cpu')

    # ----- Trial-aware split -----
    if trial_idx is not None and len(trial_idx) > 0:
        # Normalize/validate trial starts
        if torch.is_tensor(trial_idx):
            tstarts = trial_idx.flatten().long().cpu()
        else:
            tstarts = torch.as_tensor(trial_idx, dtype=torch.long)
        tstarts = tstarts.clamp(0, max(0, n - 1))
        tstarts, _ = torch.sort(tstarts)

        # Build boundaries: [t0, t1, ..., tn, N]
        boundaries = torch.cat([tstarts, torch.tensor([n], dtype=torch.long)])

        n_trials = len(tstarts)
        n_val_trials = 0
        if isinstance(split_ratio, float):
            n_train_trials = int(n_trials * split_ratio)
        else:
            n_train_trials = int(n_trials * split_ratio[0])
            n_val_trials = int(n_trials * split_ratio[1])

        if shuffle:
            perm = torch.randperm(n_trials, generator=g)
        else:
            perm = torch.arange(n_trials)

        train_trials = perm[:n_train_trials]
        val_trials = perm[n_train_trials:n_train_trials+n_val_trials]
        test_trials = perm[n_train_trials+n_val_trials:]

        # Boolean masks on the same device as x (if tensor)
        train_mask = torch.zeros(n, dtype=torch.bool, device=device)
        val_mask = torch.zeros(n, dtype=torch.bool, device=device)
        test_mask = torch.zeros(n, dtype=torch.bool, device=device)

        for tr in train_trials.tolist():
            s = int(boundaries[tr].item())
            e = int(boundaries[tr+1].item())
            train_mask[s:e] = True
    
        for tr in val_trials.tolist():
            s = int(boundaries[tr].item())
            e = int(boundaries[tr+1].item())
            val_mask[s:e] = True

        for tr in test_trials.tolist():
            s = int(boundaries[tr].item())
            e = int(boundaries[tr+1].item())
            test_mask[s:e] = True

        if isinstance(split_ratio, float):
            if return_masks:
                return ((x[train_mask], y[train_mask]), (x[test_mask], y[test_mask])), (train_mask, test_mask), (train_trials.numpy(), test_trials.numpy())
            else:
                return (x[train_mask], y[train_mask]), (x[test_mask], y[test_mask]), (train_trials.numpy(), test_trials.numpy())
        else:
            if return_masks:
                return ((x[train_mask], y[train_mask]), (x[val_mask], y[val_mask]), (x[test_mask], y[test_mask])), (train_mask, val_mask, test_mask), (train_trials.numpy(), test_trials.numpy())
            else:
                return (x[train_mask], y[train_mask]), (x[val_mask], y[val_mask]), (x[test_mask], y[test_mask]), (train_trials.numpy(), test_trials.numpy())

    # ----- Sample-wise split (no trial info) -----
    current_start_idx = 0
    # Initialize index tensors/lists to accumulate indices across dataset_ratio splits
    train_idx = torch.tensor([], dtype=torch.long, device=device)
    val_idx = torch.tensor([], dtype=torch.long, device=device)
    test_idx = torch.tensor([], dtype=torch.long, device=device)

    return2 = True

    if val_run is not None:
        assert val_run < len(dataset_ratio) + 1 and val_run >= 1, "val_run is not valid given number of datasets loaded"

        if isinstance(split_ratio, tuple) and split_ratio[1] != 0:
            warnings.warn("Nonzero validation ratio was provided when a validation run was specified. Recalculating split_ratio.")
            split_ratio = split_ratio[0]/(split_ratio[0] + split_ratio[2])

        if split_ratio != 1:
            assert split_ratio <= 1, "Split ratio exceeds 100% of the dataset"
            warnings.warn("Validation run was specified, but split_ratio is not 1. You are dropping training data if this decoder is for online use.")
            return2 = False

        for ratio_i, ratio in enumerate(dataset_ratio):
            if ratio_i == len(dataset_ratio) - 1:
                n_cur = n - current_start_idx
            else:
                n_cur = int(n * ratio)

            if ratio_i == val_run - 1:
                if shuffle:
                    perm = torch.randperm(n_cur, generator=g).to(device) + current_start_idx
                    val_idx = perm
                else:
                    val_idx = torch.arange(current_start_idx, current_start_idx + n_cur, device=device)
            else:
                n_train = int(n_cur * split_ratio)

                if shuffle:
                    perm = torch.randperm(n_cur, generator=g).to(device) + current_start_idx
                    train_idx = torch.cat([train_idx, perm[:n_train]])
                    test_idx = torch.cat([test_idx, perm[n_train:]])
                else:
                    train_idx = torch.cat([train_idx, torch.arange(current_start_idx, current_start_idx + n_train, device=device)])
                    test_idx = torch.cat([test_idx, torch.arange(current_start_idx + n_train, current_start_idx + n_cur, device=device)])
        
            current_start_idx += n_cur
        
        if return2: # swap test and val if only train and val
            temp = test_idx
            test_idx = val_idx
            val_idx = temp
    
    else:
        for ratio_i, ratio in enumerate(dataset_ratio):
            if ratio_i == len(dataset_ratio) - 1:
                n_cur = n - current_start_idx
            else:
                n_cur = int(n * ratio)

            if isinstance(split_ratio, float):
                n_train = int(n_cur * split_ratio)
                n_val = 0
            else:
                n_train = int(n_cur * split_ratio[0])
                n_val = int(n_cur * split_ratio[1])
                return2 = False

            if shuffle:
                perm = torch.randperm(n_cur, generator=g).to(device) + current_start_idx
                cur_train_idx = perm[:n_train]
                cur_val_idx = perm[n_train:n_train + n_val]
                if isinstance(split_ratio, float):
                    cur_test_idx = perm[n_train:n_cur]
                else:
                    cur_test_idx = perm[n_train + n_val:n_cur]
            else:
                cur_train_idx = torch.arange(current_start_idx, current_start_idx + n_train, device=device)
                cur_val_idx = torch.arange(current_start_idx + n_train, current_start_idx + n_train + n_val, device=device)
                if isinstance(split_ratio, float):
                    cur_test_idx = torch.arange(current_start_idx + n_train, current_start_idx + n_cur, device=device)
                else:
                    cur_test_idx = torch.arange(current_start_idx + n_train + n_val, current_start_idx + n_cur, device=device)

            # Concatenate indices for each split
            train_idx = torch.cat([train_idx, cur_train_idx])
            val_idx = torch.cat([val_idx, cur_val_idx])
            test_idx = torch.cat([test_idx, cur_test_idx])

            current_start_idx += n_cur

    if return2:
        if return_masks:
            return ((x[train_idx], y[train_idx]), (x[test_idx], y[test_idx])), (train_idx, test_idx)
        else:
            return (x[train_idx], y[train_idx]), (x[test_idx], y[test_idx])
    else:
        if return_masks:
            return ((x[train_idx], y[train_idx]), (x[val_idx], y[val_idx]), (x[test_idx], y[test_idx])), (train_idx, val_idx, test_idx)
        else:
            return (x[train_idx], y[train_idx]), (x[val_idx], y[val_idx]), (x[test_idx], y[test_idx])

def data_split_trial_splice(x, y, trial_idx=None, split_ratio=0.8, seed=42, shuffle=False, return_masks=False, dataset_ratio=1.0, val_run=None):
    """
    Similar to data_split_trial, but returns split data in between the trial at which split_ratio cuts through.
    """
    n = len(x)
    if len(y) != n:
        raise ValueError("x and y must have the same length.")
    
    if isinstance(dataset_ratio, (int, float)):
        dataset_ratio = [dataset_ratio]
    
    assert sum(dataset_ratio) == 1, "dataset_ratio must sum to 1"

    g = torch.Generator().manual_seed(seed)
    device = x.device if torch.is_tensor(x) else torch.device('cpu')

    if torch.is_tensor(trial_idx):
            tstarts = trial_idx.flatten().long().cpu()
    else:
        tstarts = torch.as_tensor(trial_idx, dtype=torch.long)
    tstarts = tstarts.clamp(0, max(0, n - 1))
    tstarts, _ = torch.sort(tstarts)

    # Build boundaries: [t0, t1, ..., tn, N]
    boundaries = torch.cat([tstarts, torch.tensor([n], dtype=torch.long)])

    n_trials = len(tstarts)
    n_val_trials = 0
    tsplice1 = 0
    tsplice2 = 0
    if isinstance(split_ratio, float):
        n_train_trials = int(n_trials * split_ratio)
        trial_splice1 = trial_splice2 = int(split_ratio * n)
        for i in range(len(boundaries)-1):
            if trial_splice1 <= boundaries[i+1] & trial_splice1 >= boundaries[i]:
                tsplice1 = tsplice2 = i+1
                break
    else:
        n_train_trials = int(n_trials * split_ratio[0])
        n_val_trials = int(n_trials * split_ratio[1])
        trial_splice1 = int(split_ratio[0] * n)
        trial_splice2 = int(split_ratio[1] * n)
        for i in range(len(boundaries)-1):
            if trial_splice1 <= boundaries[i+1] & trial_splice1 >= boundaries[i]:
                tsplice1 = i+1
            if trial_splice2 <= boundaries[i+1] & trial_splice2 >= boundaries[i]:
                tsplice2 = i+1

    if shuffle:
        perm = torch.randperm(n_trials, generator=g)
    else:
        perm = torch.arange(n_trials)

    train_trials = perm[:n_train_trials][:-1]
    val_trials = perm[n_train_trials:n_train_trials+n_val_trials][:-1]
    test_trials = perm[n_train_trials+n_val_trials:]

    # Boolean masks on the same device as x (if tensor)
    train_mask = torch.zeros(n, dtype=torch.bool, device=device)
    val_mask = torch.zeros(n, dtype=torch.bool, device=device)
    test_mask = torch.zeros(n, dtype=torch.bool, device=device)

    train_mask[0:trial_splice1] = True
    val_mask[trial_splice1:trial_splice2] = True
    test_mask[trial_splice2:n] = True    

    if isinstance(split_ratio, float):
        if return_masks:
            return ((x[train_mask], y[train_mask]), (x[test_mask], y[test_mask])), (train_mask, test_mask), train_trials.numpy()
        else:
            return (x[train_mask], y[train_mask]), (x[test_mask], y[test_mask]), train_trials.numpy(),
    else:
        if return_masks:
            return ((x[train_mask], y[train_mask]), (x[val_mask], y[val_mask]), (x[test_mask], y[test_mask])), (train_mask, val_mask, test_mask), train_trials.numpy()
        else:
            return (x[train_mask], y[train_mask]), (x[val_mask], y[val_mask]), (x[test_mask], y[test_mask]), train_trials.numpy()

def add_history(neural_data, seq_len):
    """
    Add history to the neural data.
    neural_data is of shape (n_samples, n_channels)
    the output is of shape (n_samples, seq_len, n_channels)
    """
    Xtrain1 = torch.zeros((int(neural_data.shape[0]), int(neural_data.shape[1]), seq_len))
    Xtrain1[:, :, 0] = torch.from_numpy(neural_data)
    for k1 in range(seq_len - 1):
        k = k1 + 1
        Xtrain1[k:, :, k] = torch.from_numpy(neural_data[0:-k, :])

    # for RNNs, we want the last timestep to be the most recent data
    Xtrain1 = torch.flip(Xtrain1, (2,))

    #  (n_samples, n_channels, seq_len)
    return Xtrain1

def add_trial_history(x, y, trial_ts, leadup, directions, targets, onsets=None, pretrial=0):
    # TODO: add device
    X_temp = torch.tensor(x)
    Y_temp = torch.tensor(y)

    # find max trial length
    unique_trials, trial_lengths = np.unique(trial_ts, return_counts=True)

    # remove 'nan' trial (points between trials, if any)
    nan_idx = np.where(np.isnan(unique_trials))[0]
    if len(nan_idx) > 0: 
        unique_trials = np.delete(unique_trials, nan_idx)
        trial_lengths = np.delete(trial_lengths, nan_idx)
    
    directions = directions[unique_trials.astype(int)]
    targets  = targets[unique_trials.astype(int)]

    if onsets is not None:
        onsets = onsets[unique_trials.astype(int)]
    
    # Trim first and last trials to avoid partial trials
    trial_lengths = trial_lengths[1:-1] 
    unique_trials = unique_trials[1:-1]
    onsets = onsets[1:-1] if onsets is not None else None
    directions = directions[1:-1]
    targets = targets[1:-1]
    max_length = np.max(trial_lengths)
    num_trials = unique_trials.shape[0]

    X = torch.full((num_trials, int(X_temp.shape[1]), max_length + pretrial + leadup), float('nan'))
    Y = torch.full((num_trials, int(Y_temp.shape[1]), max_length + pretrial), float('nan'))

    for idx, trial in enumerate(unique_trials):
        mask = trial == trial_ts
        first_nonzero_idx = mask.nonzero()[0][0]
        if onsets is not None:
            onsets[idx] = onsets[idx] - first_nonzero_idx + pretrial # onset relative to trial start

        if pretrial > first_nonzero_idx:
            warnings.warn(f"Pretrial length {pretrial} exceeds available pretrial data for trial {trial}. Leaving trial as NaN.")
            continue
        else:
            mask[first_nonzero_idx-pretrial:first_nonzero_idx] = 1
            
        Y[idx,:,:np.count_nonzero(mask)] = Y_temp[mask,:].T
        first_nonzero_idx = mask.nonzero()[0][0]
        if first_nonzero_idx < leadup:
            mask[:first_nonzero_idx] = 1
            start = leadup - first_nonzero_idx
            X[idx,:,start:start + np.count_nonzero(mask)] = X_temp[mask,:].T
        else:
            mask[first_nonzero_idx-leadup:first_nonzero_idx] = 1
            X[idx,:,:np.count_nonzero(mask)] = X_temp[mask,:].T


    return X, Y, trial_lengths, directions, targets, onsets


def add_history_numpy(neural_data, seq_len):
    """
    Add history to the neural data.
    neural_data is of shape (n_samples, n_channels)
    the output is of shape (n_samples, seq_len, n_channels)
    """
    Xtrain1 = torch.zeros((int(neural_data.shape[0]), int(neural_data.shape[1]), seq_len))
    if not isinstance(neural_data, np.ndarray):
        neural_data = neural_data.numpy()
    Xtrain1[:, :, 0] = torch.from_numpy(neural_data)
    for k1 in range(seq_len - 1):
        k = k1 + 1
        Xtrain1[k:, :, k] = torch.from_numpy(neural_data[0:-k, :])

    # for RNNs, we want the last timestep to be the most recent data
    Xtrain1 = torch.flip(Xtrain1, (2,))

    #  (n_samples, n_channels, seq_len)
    return Xtrain1.numpy()


def add_full_history(neural_data):
    """
    Add full history to the neural data.
    neural_data is of shape (n_samples, n_channels)
    the output is of shape (n_samples, n_samples, n_channels)
    """
    Xtrain1 = torch.full((int(neural_data.shape[0]), int(neural_data.shape[1]), int(neural_data.shape[0])), float('nan'))
    if not isinstance(neural_data, np.ndarray):
        neural_data = neural_data.numpy()
    Xtrain1[:, :, 0] = torch.from_numpy(neural_data)
    for k in range(1, neural_data.shape[0]):
        Xtrain1[k:, :, k] = torch.from_numpy(neural_data[0:-k, :])

    # for RNNs, we want the last timestep to be the most recent data
    Xtrain1 = torch.flip(Xtrain1, (2,))

    #  (n_samples, n_channels, n_samples)
    return Xtrain1.numpy()

def add_history_2D_numpy(neural_data, seq_len):
    """
    Add history to the neural data.
    neural_data is of shape (n_samples, n_channels)
    the output is of shape (n_samples, seq_len * n_channels)
    """
    Xtrain1 = torch.zeros((int(neural_data.shape[0]), int(neural_data.shape[1]), seq_len))
    if not isinstance(neural_data, np.ndarray):
        neural_data = neural_data.numpy()
    Xtrain1[:, :, 0] = torch.from_numpy(neural_data)
    for k1 in range(seq_len - 1):
        k = k1 + 1
        Xtrain1[k:, :, k] = torch.from_numpy(neural_data[0:-k, :])

    # for RNNs, we want the last timestep to be the most recent data
    Xtrain1 = torch.flip(Xtrain1, (2,))
    Xtrain1 = Xtrain1.reshape(Xtrain1.shape[0], Xtrain1.shape[1] * seq_len)

    #  (n_samples, n_channels, seq_len)
    return Xtrain1.numpy()

def prep_data_and_split(data_dict, seq_len, num_train_trials, stabilization=None):
    trial_index = data_dict['trial_index']
    if len(trial_index) > num_train_trials:
        test_len = np.min((len(trial_index)-1, 399)) #TODO: split by trials as done in data_split_trial
        if stabilization is not None:
            neural = stabilization.fit(data_dict['sbp'])
            finger = data_dict['finger_kinematics']
        else:
            neural = data_dict['sbp']
            finger = data_dict['finger_kinematics']
        neural_training = neural[:trial_index[num_train_trials]]
        neural_testing = neural[trial_index[num_train_trials]:trial_index[test_len]]
        
        finger_training = finger[:trial_index[num_train_trials]]
        finger_testing = finger[trial_index[num_train_trials]:trial_index[test_len]]

        # add history
        if seq_len > 0:
            neural_training_hist = add_history(neural_training, seq_len)
            neural_testing_hist = add_history(neural_testing, seq_len)

            input_scaler = SequenceScaler()
            neural_training_scaled = input_scaler.fit_transform(neural_training_hist.numpy())
            output_scaler = StandardScaler()
            finger_training_scaled = output_scaler.fit_transform(finger_training)

            input_scaler = SequenceScaler()
            neural_testing_scaled = input_scaler.fit_transform(neural_testing_hist.numpy())
            output_scaler = StandardScaler()
            finger_testing_scaled = output_scaler.fit_transform(finger_testing)

            return torch.tensor(neural_training_scaled), torch.tensor(neural_testing_scaled), torch.tensor(finger_training_scaled), torch.tensor(finger_testing_scaled)
        else:
            return torch.tensor(neural_training), torch.tensor(neural_testing), torch.tensor(finger_training), torch.tensor(finger_testing)

    else:
        raise Exception('not enough trials')
    
def prep_data_decoder(data_dict, seq_len, stabilization=None):
    neural = data_dict['sbp']
    finger = data_dict['finger_kinematics']

    if stabilization is not None:
        neural = stabilization.extract_latent_space(neural)
    # add history
    if seq_len > 0:
        neural_hist = add_history(neural, seq_len)
        input_scaler = SequenceScaler()
        neural_scaled = input_scaler.fit_transform(neural_hist.numpy())
        output_scaler = StandardScaler()
        finger_scaled = output_scaler.fit_transform(finger)
        return torch.tensor(neural_scaled), torch.tensor(finger_scaled)
    else:
        return neural, torch.tensor(finger)
    
def add_hist(X, Y, hist=10):
    nNeu = X.shape[1]

    adjX = np.zeros((X.shape[0]-hist, nNeu, hist+1))
    for h in range(hist+1):
        adjX[:,:,h] = X[h:X.shape[0]-hist+h,:]
    adjY = Y[hist:,:]

    adjX = adjX.reshape(adjX.shape[0],-1)
    return adjX, adjY

def add_training_noise(x,
                       bias_neural_std=None,
                       noise_neural_std=None,
                       noise_neural_walk_std=None,
                       bias_allchans_neural_std=None,
                       device='cpu'):
		"""Function to add different types of noise to training input data to make models more robust.
		Identical to the methods in Willet 2021.
		Args:
			x (tensor):                     neural data of shape [batch_size x seq_len x num_chans]
			bias_neural_std (float):        std of bias noise
			noise_neural_std (float):       std of white noise
			noise_neural_walk_std (float):  std of random walk noise
			bias_allchans_neural_std (float): std of bias noise, bias is same across all channels
			device (device):                torch device (cpu or cuda)
		"""
		if bias_neural_std:
			# bias is constant across time (i.e. the 3 conv inputs), but different for each channel & batch
			biases = torch.normal(torch.zeros(x.shape[:2]), bias_neural_std).unsqueeze(2).repeat(1, 1, x.shape[2])
			x = x + biases.to(device=device)

		if noise_neural_std:
			# adds white noise to each channel and timepoint (independent)
			noise = torch.normal(torch.zeros_like(x), noise_neural_std)
			x = x + noise.to(device=device)

		if noise_neural_walk_std:
			# adds a random walk to each channel (noise is summed across time)
			noise = torch.normal(torch.zeros_like(x), noise_neural_walk_std).cumsum(dim=2)
			x = x + noise.to(device=device)

		if bias_allchans_neural_std:
			# bias is constant across time (i.e. the 3 conv inputs), and same for each channel
			biases = torch.normal(torch.zeros((x.shape[0], 1, 1)), bias_allchans_neural_std).repeat(1, x.shape[1], x.shape[2])
			x = x + biases.to(device=device)

		return x
def obtain_trial_idx(bin_start_timestamp_ms: List[float], trial_starts: List[float]) -> np.ndarray:
    """Obtain trial indices for each bin based on provided trial start/end times."""
    trial_starts = np.array(trial_starts)
    bin_start_timestamp_ms = np.array(bin_start_timestamp_ms)
    trial_idx = np.searchsorted(trial_starts, bin_start_timestamp_ms)
    return trial_idx

def seq2seq_output_format(data, future_len=1, past_len=0):
    """
    Convert data to seq2seq format for RNN decoders.
    data is of shape (n_samples, n_outs)
    the output is of shape (n_samples, n_outs*(past_len + future_len))
    For example, if past = 2 and future = 3, first n_dofs cols correspond to t-2, the next n_dofs cols correspond to t-1,
        the next n_dofs cols correspond to t (current timestep), 
        the next n_dofs cols correspond to t+1, and the last num_outs correspond to t+2.
    """
    n_samples, n_outs = data.shape
    seq_len = past_len + future_len

    seq_data = np.zeros((n_samples, n_outs * seq_len))
    for i in range(n_samples):
        idxs = []
        for j in range(i - past_len, i + future_len):
            idxs.append(min(max(j, 0), n_samples - 1))
        seq_data[i] = data[idxs].reshape(-1)

    return seq_data
