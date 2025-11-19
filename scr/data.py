import pandas as pd
import torch
from torch.utils.data import Dataset
from sklearn.preprocessing import StandardScaler
import random

# =========================
# 1️⃣ Load & clean CSV
# =========================
def load_csv(path, required_cols = ['unixTimestampInMs', 'id', 
                     'beatsPerMinute','mean_hr','sdnn','rmssd','pnn50','bbi','stress']):
    df = pd.read_csv(path)
    # required_cols = ['unixTimestampInMs', 'id', 
    #                  'beatsPerMinute','mean_hr','sdnn','rmssd','pnn50','bbi','stress']
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")
    df = df[required_cols]
    return df

def parse_timecols(df):
    df['isoDate'] = pd.to_datetime(df['unixTimestampInMs'], unit='ms', utc=True)
    df = df.sort_values(['id','isoDate']).reset_index(drop=True)
    return df


def clean_rows(df):
    df = df.dropna(subset=['bbi','beatsPerMinute']).reset_index(drop=True)
    df = df.drop_duplicates(subset=['id','isoDate'])
    return df


# =========================
# 2️⃣ Create sliding windows
# =========================
def make_time_windows_all_subjects(df, window_sec=30, step_sec=15, min_coverage_frac=0.8, target='stress'):
    windows = {}
    for subject, df_sub in df.groupby('id'):
        df_sub = df_sub.sort_values('isoDate').reset_index(drop=True)
        
        # df_sub = df_sub.set_index('isoDate').resample('1S').mean().interpolate().reset_index()
        t0 = df_sub['isoDate'].iloc[0]
        t_end = df_sub['isoDate'].iloc[-1]
        window_id = 0
        while t0 + pd.Timedelta(seconds=window_sec) <= t_end:
            t1 = t0 + pd.Timedelta(seconds=window_sec)
            df_win = df_sub[(df_sub['isoDate'] >= t0) & (df_sub['isoDate'] < t1)]
            coverage = len(df_win) / window_sec
            if coverage >= min_coverage_frac and not df_win.empty:
                # Require consistent labels (e.g., all same as first)
                if (df_win[target] == df_win[target].iloc[0]).all():
                    key = f"{subject}_{window_id}"
                    windows[key] = {
                        "subject": subject,
                        "start": t0,
                        "end": t1,
                        "data": df_win
                    }
                    window_id += 1
            t0 += pd.Timedelta(seconds=step_sec)
    print(f"✅ Created {len(windows)} windows")
    return windows


# =========================
# 4️⃣ PyTorch dataset & LOSO split
# =========================
class WindowDataset(Dataset):
    def __init__(self, X, y, subjects, lengths):
        self.X = X
        self.y = y
        self.subjects = subjects
        self.lengths = lengths
    def __len__(self):
        return len(self.y)
    def __getitem__(self, idx):
        return self.X[idx], self.y[idx], self.subjects[idx], self.lengths[idx]

def loso_split(dataset, test_subject_id):
    train_idx = [i for i,s in enumerate(dataset.subjects) if s!=test_subject_id]
    test_idx = [i for i,s in enumerate(dataset.subjects) if s==test_subject_id]
    train_dataset = torch.utils.data.Subset(dataset, train_idx)
    test_dataset = torch.utils.data.Subset(dataset, test_idx)
    return train_dataset, test_dataset


class SiamesePairDataset(Dataset):
    def __init__(self, X, y, subjects, lengths):
        self.X = X
        self.y = y
        self.subjects = subjects
        self.lengths = lengths
        self.label_to_idx = {}
        for idx, label in enumerate(y):
            self.label_to_idx.setdefault(int(label), []).append(idx)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        x1 = self.X[idx]
        y1 = int(self.y[idx])
        len1 = self.lengths[idx]
        if random.random() < 0.5:
            idx2 = random.choice(self.label_to_idx[y1])
            while idx2 == idx:
                idx2 = random.choice(self.label_to_idx[y1])
            label = 1
        else:
            neg_labels = [l for l in self.label_to_idx.keys() if l != y1]
            neg_label = random.choice(neg_labels)
            idx2 = random.choice(self.label_to_idx[neg_label])
            label = 0
        x2 = self.X[idx2]
        len2 = self.lengths[idx2]
        return x1, x2, torch.tensor(label, dtype=torch.float32), len1, len2

# =========================
# 3️⃣ Convert windows to tensors with per-subject scaling
# =========================
def windows_to_tensors(windows, features=['beatsPerMinute','mean_hr','sdnn','rmssd','pnn50','bbi'], target='stress'):
    # Fit scalers per subject on all data for that subject
    subject_data = {}
    for win_id, win in windows.items():
        subject = win['subject']
        if subject not in subject_data:
            subject_data[subject] = []
        subject_data[subject].append(win['data'][features])
    scalers = {}
    for subject, dfs in subject_data.items():
        all_data = pd.concat(dfs).values.astype(float)
        scalers[subject] = StandardScaler().fit(all_data)
    
    X_list, y_list, subject_list, length_list = [], [], [], []
    for win_id, win in windows.items():
        df_win = win['data']
        if target not in df_win.columns:
            continue
        X_win = df_win[features].values.astype(float)
        X_win = scalers[win['subject']].transform(X_win)
        X_list.append(torch.tensor(X_win, dtype=torch.float32))
        # Use last label for task-based
        y_list.append(int(df_win[target].iloc[-1]))
        subject_list.append(win['subject'])
        length_list.append(len(X_win))
    X_tensor = torch.nn.utils.rnn.pad_sequence(X_list, batch_first=True)
    y_tensor = torch.tensor(y_list, dtype=torch.long)
    lengths = torch.tensor(length_list, dtype=torch.long)
    return X_tensor, y_tensor, subject_list, lengths