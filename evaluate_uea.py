import os
import torch
import numpy as np
import pandas as pd
from tqdm import tqdm
import tasks
from src.src_utils.load_data import preload_data
from src.src_utils.load_model import initialize_model
import src
from special_tasks.train_model import train_supervised_pretrain, train_supervised_pretrain_pool
from special_tasks.evaluate_model import eval_supervised, eval_supervised2
from src.loader.dataloader import stratified_fixed_count
from sklearn.preprocessing import label_binarize
from src.loader.dataloader import UEADataset
import random
import time
from torch.utils.data import Dataset
from scipy.signal import resample

datasets = [
    #"InsectWingbeat",
    #"EigenWorms",
    "ArticularyWordRecognition",
    "AtrialFibrillation",
    "BasicMotions",
    "CharacterTrajectories",
    "Cricket",
    "DuckDuckGeese",
    "Epilepsy",
    "EthanolConcentration",
    "ERing",
    "FaceDetection",
    "FingerMovements",
    "HandMovementDirection",
    "Handwriting",
    "Heartbeat",
    "JapaneseVowels",
    "Libras",
    "LSST",
    "MotorImagery",
    "NATOPS",
    "PenDigits",
    "PEMS-SF",
    "PhonemeSpectra",
    "RacketSports",
    "SelfRegulationSCP1",
    "SelfRegulationSCP2",
    "SpokenArabicDigits",
    "StandWalkJump",
    "UWaveGestureLibrary"
]

baselines = ['Di_COT']

SUB_TASK = 'linear_probing'
# SUB_TASK = 'finetuning'
eval_dir = f'uea_evaluate_csv/{SUB_TASK}'
os.makedirs(eval_dir, exist_ok=True)

def preprocess_long_sequence(dataset, target_length=2500):

    class PreprocessedDataset:
        def __init__(self, dataset):
            self.dataset = dataset

        def __len__(self):
            return len(self.dataset)

        def __getitem__(self, idx):
            x, y = self.dataset[idx]

            if x.shape[0] > target_length:
                x = resample(x, target_length, axis=0)

            return x.astype(np.float32), y

    x, _ = dataset[0]

    if x.shape[0] <= target_length:
        return dataset

    return PreprocessedDataset(dataset)

def set_seed(seed):
    # Python random
    random.seed(seed)

    # NumPy
    np.random.seed(seed)

    # PyTorch CPU & GPU
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    # cuDNN
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    # Extra (PyTorch 2+ safety)
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.use_deterministic_algorithms(True, warn_only=True)

    # DataLoader workers
    def seed_worker(worker_id):
        worker_seed = seed + worker_id
        np.random.seed(worker_seed)
        random.seed(worker_seed)
    return seed_worker

# ------------------------------
# MAIN LOOP
# ------------------------------

config = src.config.Config(f"configs/ueaconfig.yml")

# Get algorithm and dataset arguments
for args in src.utils.grid_search(config.ALGORITHM_ARGS):
    args = args
for ds_args in src.utils.grid_search(config.DATASET_ARGS):
    ds_args = ds_args

seed = 1
gpu = 1

device = torch.device(f"cuda:{gpu}" if torch.cuda.is_available() else "cpu")

# ------------------------------
# AGGREGATE RESULTS FOR ALL DATASETS
# ------------------------------
all_results = []

for dataset in tqdm(datasets, desc="Datasets"):

    print(f"\n🔹 Processing dataset: {dataset}")
    
    # Load dataset
    train_ds = UEADataset(dataset, eval=False)
    valid_ds = UEADataset(dataset, eval=True)

    x, y = train_ds[0]  # get first sample
    args['feature_dim'] = x.shape[1]
    args['sequence_sample'] = x.shape[0]

    train_data_size = args['sequence_sample']*len(train_ds)
    
    args['iterations'] = 200 if train_data_size <= 100000 else 600  # default param for n_iters
    
    # Preprocess only datasets with sequence length > 2500
    if args['sequence_sample'] > 2500:

        train_ds = preprocess_long_sequence(train_ds, target_length=500)
        valid_ds = preprocess_long_sequence(valid_ds, target_length=500)

        args['sequence_sample'] = 500

    results = []  # store results for this dataset only
    for method in baselines:

        seed_worker = set_seed(seed)

        model = initialize_model(method, args, config, ds_args, device)

        start_time = time.time()
        if dataset=='PenDigits' and method=='TNC':
            pass
        else:
            loss_log = model.fit(train_ds, dataset, verbose=False)
        total_time = time.time() - start_time
        print(method)

        # --------------------
        # EVALUATE MODEL
        # --------------------
        if SUB_TASK == 'linear_probing':
            if method in ['SimMTM', 'TNC', 'Di_COT']:
                eval_res = tasks.supervised_evaluation_ponly_block(
                    model, train_ds, valid_ds,
                    args['out_features'], args['linear_epochs'], args['batch_size'], config
                )
            elif method == 'SupervisedE2E':
                eval_res = eval_supervised(model,
                    valid_ds, args['out_features'], args['linear_epochs'], args['batch_size'], config)
            else:
                eval_res = tasks.supervised_evaluation_ponly(
                    model, train_ds, valid_ds,
                    args['out_features'], args['linear_epochs'], args['batch_size'], config
                )
        elif SUB_TASK == 'finetuning':
            if method in ['Di_COT']:
                trained_model = train_supervised_pretrain_pool(
                    model, train_ds, ds_args['num_labels'], args, config, device=device
                )
                eval_res = eval_supervised2(
                    trained_model, valid_ds,
                    args['out_features'], args['linear_epochs'], args['batch_size'], config
                )
            else:
                trained_model = train_supervised_pretrain(
                    model, train_ds, ds_args['num_labels'], args, config, device=device
                )
                eval_res = eval_supervised2(
                    trained_model, valid_ds,
                    args['out_features'], args['linear_epochs'], args['batch_size'], config
                )

        print("Eval result:", eval_res)

        # --------------------
        # STORE METRICS
        # --------------------
        metric_names = ['accuracy', 'f1', 'precision', 'recall']
        avg_metrics = {name: eval_res[i] for i, name in enumerate(metric_names)}
        avg_metrics_std = {name + "_std": 0.0 for name in metric_names}  # single run, std = 0

        results.append({
            "dataset": dataset,
            "method": method,
            "seed": seed,
            **avg_metrics,
            **avg_metrics_std,
            "train_time": total_time
        })

    all_results.extend(results)  # collect all datasets

# ------------------------------
# CREATE DATAFRAMES AND SAVE CSVS
# ------------------------------
if all_results:
    df = pd.DataFrame(all_results)

    # Pivot for Accuracy
    acc_df = df.pivot_table(
        index='dataset', 
        columns='method', 
        values='accuracy', 
        aggfunc='mean'
    ).reset_index()
    acc_csv = os.path.join(eval_dir, "accuracy_summary.csv")
    acc_df.to_csv(acc_csv, index=False)
    print(f"✅ Saved accuracy CSV: {acc_csv}")

    # Pivot for Training Time
    time_df = df.pivot_table(
        index='dataset', 
        columns='method', 
        values='train_time', 
        aggfunc='mean'
    ).reset_index()
    time_csv = os.path.join(eval_dir, "train_time_summary.csv")
    time_df.to_csv(time_csv, index=False)
    print(f"✅ Saved training time CSV: {time_csv}")

else:
    print("⚠️ No results to summarize.")
