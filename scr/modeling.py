import numpy as np
import torch
from torch.utils.data import DataLoader
from scr.classNN import SiameseLSTM, ContrastiveLoss
from scr.data import WindowDataset, SiamesePairDataset, loso_split
from scr.classification import train_model_on_embedings, model_classification
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

def train_one_epoch(model, dataloader, optimizer, criterion, device='cpu'):
    model.train()
    total_loss = 0.0
    for x1, x2, label, len1, len2 in dataloader:
        x1, x2, label = x1.to(device), x2.to(device), label.to(device)
        len1, len2 = len1.to(device), len2.to(device)
        optimizer.zero_grad()
        emb1, emb2 = model(x1, x2, len1, len2)
        loss = criterion(emb1, emb2, label)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * x1.size(0)
    return total_loss / len(dataloader.dataset)

def extract_embeddings(model, dataset, device, batch_size=32):
    """
    Returns: (embeddings [N, 128], labels [N])
    """
    model.eval()
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    embeddings = []
    labels = []

    with torch.no_grad():
        for x, y, _, lengths in loader:
            x = x.to(device)
            lengths = lengths.to(device)
            emb = model.forward_once(x, lengths)
            emb = emb / torch.norm(emb, dim=1, keepdim=True)  # L2 normalize
            embeddings.append(emb.cpu().numpy())
            labels.extend(y.cpu().numpy())

    return np.vstack(embeddings), np.array(labels)




def compute_embeddings(model, dataset, device='cpu', batch_size=16):
    """
    Compute embeddings for a dataset using the model.

    Returns:
        embeddings (torch.Tensor): [N, D]
        labels (list): list of labels
    """
    model.eval()
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    embeddings = []
    labels = []
    with torch.no_grad():
        # dataset yields (x, y, subject, lengths) for WindowDataset
        for x, y, _, lengths in loader:
            x = x.to(device)
            lengths = lengths.to(device)
            emb = model.forward_once(x, lengths)
            embeddings.append(emb.cpu())
            labels.extend(y.tolist())
    embeddings = torch.cat(embeddings, dim=0)
    return embeddings, labels

def evaluate_siamese_metrics(model, train_dataset, test_dataset, device='cpu'):
    train_emb, train_labels = compute_embeddings(model, train_dataset, device)
    test_emb, test_labels = compute_embeddings(model, test_dataset, device)
    train_emb = train_emb.numpy()
    test_emb = test_emb.numpy()
    train_labels = np.array(train_labels)
    test_labels = np.array(test_labels)
    preds = []
    for te in test_emb:
        dists = np.linalg.norm(train_emb - te, axis=1)
        nn_idx = np.argmin(dists)
        preds.append(train_labels[nn_idx])
    preds = np.array(preds)
    acc = accuracy_score(test_labels, preds)
    f1 = f1_score(test_labels, preds, average='weighted')
    precision = precision_score(test_labels, preds, average='weighted')
    recall = recall_score(test_labels, preds, average='weighted')
    return acc, f1, precision, recall

def save_embeddings(model, train_ds, test_ds, test_sub, device):
    # ------------------------------------------------------------------
    # Extract embeddings
    # ------------------------------------------------------------------
    print("  Extracting train embeddings...")
    train_emb, train_y = extract_embeddings(model, train_ds, device)
    print(f"  Train embeddings: {train_emb.shape}")

    print("  Extracting test embeddings...")
    test_emb,  test_y  = extract_embeddings(model, test_ds,  device)
    print(f"  Test embeddings:  {test_emb.shape}")

    # ------------------------------------------------------------------
    # save embedings
    # ------------------------------------------------------------------
    np.save(f"embeddings2/{test_sub}/train_emb.npy", train_emb)
    np.save(f"embeddings2/{test_sub}/train_y.npy", train_y)
    np.save(f"embeddings2/{test_sub}/test_emb.npy", test_emb)
    np.save(f"embeddings2/{test_sub}/test_y.npy", test_y)

    return train_emb, train_y, test_emb, test_y


def loso_siamese_embedings(
        X, y, subjects, lengths,
        input_size = 6, num_epochs = 8, device = 'cpu', 
        hidden_size = 64, embedding_size = 128, num_layers = 1, bidirectional = True):
    """
    Returns: DataFrame with per-subject metrics + mean row
    """
    all_subjects = sorted(set(subjects))
    rows_clf = []
    scores_siam = []

    for test_sub in all_subjects:
        print("-" * 40)
        print(f"\nLOSO Fold: test_subject = {test_sub}")
        

        # ------------------------------------------------------------------
        # 1. Split
        # ------------------------------------------------------------------
        dataset = WindowDataset(X, y, subjects, lengths)
        train_ds, test_ds = loso_split(dataset, test_sub)

        train_indices = train_ds.indices
        siamese_train = SiamesePairDataset(
            X=X[train_indices],
            y=y[train_indices],
            subjects=[subjects[i] for i in train_indices],
            lengths=lengths[train_indices]
        )
        siamese_loader = DataLoader(siamese_train, batch_size=8, shuffle=True)

        # ------------------------------------------------------------------
        # Train Siamese
        # ------------------------------------------------------------------
        model = SiameseLSTM(input_size=input_size, hidden_size=hidden_size, embedding_size=embedding_size, num_layers=num_layers, bidirectional=bidirectional).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        criterion = ContrastiveLoss(margin=1.0)

        for epoch in range(1, num_epochs + 1):
            loss = train_one_epoch(model, siamese_loader, optimizer, criterion, device)
            print(f"  [Siamese] epoch {epoch:02d} – loss {loss:.4f}")


        # train_emb, train_y, test_emb, test_y = save_embeddings(model, train_ds, test_ds, test_sub, device)
        

        print("  Extracting train embeddings...")
        train_emb, train_y = extract_embeddings(model, train_ds, device)
        print(f"  Train embeddings: {train_emb.shape}")

        print("  Extracting test embeddings...")
        test_emb,  test_y  = extract_embeddings(model, test_ds,  device)
        print(f"  Test embeddings:  {test_emb.shape}")

        # save embedings
        np.save(f"embeddings2/{test_sub}/train_emb.npy", train_emb)
        np.save(f"embeddings2/{test_sub}/train_y.npy", train_y)
        np.save(f"embeddings2/{test_sub}/test_emb.npy", test_emb)
        np.save(f"embeddings2/{test_sub}/test_y.npy", test_y)


        #Evaluate Siamese network
        acc, f1, prec, rec = evaluate_siamese_metrics(model, train_ds, test_ds, device=device)
        print(f" Siamese network✅ {test_sub}: acc={acc:.3f}, f1={f1:.3f}, precision={prec:.3f}, recall={rec:.3f}")
        scores_siam.append({'subject': test_sub, 'accuracy': acc, 'f1': f1, 'precision': prec, 'recall': rec})

        # ------------------------------------------------------------------
        # Classification
        # ------------------------------------------------------------------
        # model_names = ["LogReg", "XGBoost", "RandomForest", "SVC"]
        model_names = ["LogReg"]
        results = {}

        for name in model_names:
            clf = train_model_on_embedings(name, train_emb, train_y)
            eval_res = model_classification(test_emb, test_y, clf)
            results[name] = eval_res

        print("\n Classification Evaluation Results:")
        for name, metrics in results.items():
            print(
                f"  [{name}] "
                f"acc {metrics['accuracy']:.3f} | "
                f"f1 {metrics['f1']:.3f} | "
                f"prec {metrics['precision']:.3f} | "
                f"rec {metrics['recall']:.3f}"
            )


        rows_clf.append(
            {'subject': test_sub,
             'scores': results}
        )

    return model, scores_siam, rows_clf  # return model & clf for inference




