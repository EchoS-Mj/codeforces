from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import torch
from torch import Tensor
from torch.utils.tensorboard import SummaryWriter
from iterstrat.ml_stratifiers import MultilabelStratifiedShuffleSplit
from sklearn.metrics import precision_recall_curve
from torch import nn

from features import TAGS, Problem
from lexical import TfidfFeatures


def projector(width : int, dim : int):
    return nn.Sequential(
        nn.Linear(width, 64), 
        nn.GELU(),
        nn.Dropout(0.2),
        # nn.Linear(128, 64), 
        # nn.GELU(),
        # nn.Dropout(0.2),
        nn.Linear(64, dim),
        nn.LayerNorm(dim), 
    )


class Fusion(nn.Module):
    def __init__(self, notes_dim : int, code_dim : int, dim, tfidf_dim):
        super().__init__()
        self.M_notes = projector(notes_dim, dim)
        self.M_code = projector(code_dim, dim)
        self.M_tfidf = projector(tfidf_dim, 2*dim)
        self.lexical_scale = 1.0
        self.head = nn.Sequential(
            nn.Linear(4 * dim + 1, 32),
            nn.GELU(),
            nn.Dropout(0.2),
            # nn.Linear(128, 64),
            # nn.GELU(),
            # nn.Dropout(0.2),
            nn.Linear(32, len(TAGS))
        )

    def forward(self, notes, code, difficulty, tfidf):
        x = torch.cat(
            (self.M_notes(notes), self.M_code(code), difficulty, self.lexical_scale * self.M_tfidf(tfidf)), dim=1
        )
        return self.head(x)


def validation_split(y, seed):
    splitter = MultilabelStratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=seed)
    return next(splitter.split(y, y))


def fit_preprocessing(problems : list[Problem], y, train):
    train_problems = [problems[i] for i in train]
    terms = TfidfFeatures.fit(train_problems, y[train])
    known = np.array(
        [pb.difficulty for pb in train_problems if np.isfinite(pb.difficulty) and pb.difficulty >= 0],
        dtype=np.float32,
    )
    mean = float(known.mean()) if len(known) else 0.0
    std = max(float(known.std()), 1e-6) if len(known) else 1.0
    return terms, mean, std


def model_inputs(problems : list[Problem], embeddings : Tensor, terms : TfidfFeatures, mean : float, std : float):
    raw = np.array([pb.difficulty for pb in problems], dtype=np.float32)
    tfidf = torch.from_numpy(terms.transform(problems))
    if embeddings is None:
        return (tfidf,)
    filled = np.where(np.isfinite(raw) & (raw >= 0), raw, mean)
    difficulty = torch.from_numpy(((filled - mean) / std).astype(np.float32)[:, None])
    return (*embeddings, difficulty, tfidf)


def train_network(inputs : tuple[Tensor, Tensor, Tensor, Tensor], y : np.ndarray, train : np.ndarray, seed=42, epochs=12, log_dir=None, val=None):

    torch.manual_seed(seed)
    if len(inputs) == 1:
        net = nn.Sequential(
            nn.Linear(inputs[0].shape[1], 128),
            nn.GELU(),
            nn.Dropout(0.0),
            nn.Linear(128, 64),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(64, len(TAGS))
        )
    else:
        notes, code, _, tfidf = inputs
        net = Fusion(notes.shape[1], code.shape[1], 32, tfidf.shape[1])

    targets = torch.tensor(y[train], dtype=torch.float32)
    positives = targets.sum(0)
    
    # Weight rare classes more than common ones, this ends up having little effect on the performance
    weights = ((len(train) - positives) / positives.clamp_min(1)).sqrt().clamp(1, 10)
    criterion = nn.BCEWithLogitsLoss(pos_weight=weights)
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.00001, weight_decay=0.01)

    order = torch.Generator().manual_seed(seed + 9700)
    indices = torch.as_tensor(train, dtype=torch.long)
    step = 0

    with SummaryWriter(log_dir=log_dir) as writer:
        for _ in range(epochs):
            net.train()
            for part in torch.randperm(len(train), generator=order).split(128):
                batch = indices[part]
                loss = criterion(net(*(values[batch] for values in inputs)), targets[part])

                optimizer.zero_grad()
                loss.backward()
                grad_norms = {
                    name: torch.linalg.vector_norm(param.grad.detach()).item()
                    for name, param in net.named_parameters()
                    if param.grad is not None
                }
                optimizer.step()

                step += 1
                # Plotting grad norms and train loss
                writer.add_scalar("grad_norm/global", math.hypot(*grad_norms.values()), step)
                for name, norm in grad_norms.items():
                    writer.add_scalar(f"grad_norm/{name}", norm, step)
                writer.add_scalar("loss/train", loss.item(), step)

            # Plotting test loss
            if val is not None and len(val):
                net.eval()
                val_loss = validation_loss(net, inputs, y, val, criterion)
                writer.add_scalar("loss/val", val_loss, step)

    return net.eval()

@torch.inference_mode()
def validation_loss(net, inputs : tuple[Tensor, Tensor, Tensor, Tensor], y : np.ndarray, val : np.ndarray, criterion):
    val = np.asarray(val, dtype=np.int64)
    total = 0.0
    for start in range(0, len(val), 1024):
        batch = val[start : start + 1024]
        logits = net(*(values[batch] for values in inputs))
        targets = torch.as_tensor(y[batch], dtype=logits.dtype, device=logits.device)
        total += criterion(logits, targets).item() * len(batch)
    return total / len(val)

# Output scores predicted by the model on inputs
@torch.inference_mode()
def probabilities(net, inputs : tuple[Tensor, Tensor, Tensor, Tensor], indices : np.ndarray):
    indices = torch.as_tensor(indices, dtype=torch.long)
    batches = [net(*(values[ix] for values in inputs)).sigmoid() for ix in indices.split(1024)]
    return torch.cat(batches).numpy()

# Compute threshold for each class to maximize f1 score
def thresholds(y : np.ndarray, p : np.ndarray):
    cutoffs = np.full(len(TAGS), 0.5)
    for j in range(len(TAGS)):
        if np.unique(y[:, j]).size < 2 or np.unique(p[:, j]).size < 2:
            continue
        precision, recall, candidates = precision_recall_curve(y[:, j], p[:, j])
        f1 = 2 * precision[:-1] * recall[:-1] / np.maximum((precision[:-1] + recall[:-1]), 1e-12)
        cutoffs[j] = max(1e-12, float(candidates[np.flatnonzero(f1 == f1.max())[-1]]))
    return cutoffs


def save_model(directory, net, prep, inputs, cutoffs, train_size, seed):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)

    terms, mean, std = prep
    config = {
        "tags": list(TAGS),
        "n_train": train_size,
        "seed": seed,
        "dim": net.M_notes[-2].out_features,
        "input_dims": [tensor.shape[1] for tensor in inputs[:2]],
        "tfidf_dim": inputs[-1].shape[1],
        "mean": mean,
        "std": std,
        "thresholds": cutoffs.tolist(),
    }

    torch.save(net.state_dict(), directory / "fusion.pt")
    (directory / "tfidf.json").write_text(json.dumps(terms.blocks, indent=2), encoding="utf-8")
    (directory / "model.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

def load_model(directory):
    directory = Path(directory)
    config = json.loads((directory / "model.json").read_text(encoding="utf-8"))
    if config["tags"] != list(TAGS):
        raise ValueError("The tag order in model.json must match the model output order.")
    net = Fusion(*config["input_dims"], config["dim"], config["tfidf_dim"])
    net.load_state_dict(torch.load(directory / "fusion.pt", map_location="cpu", weights_only=True))

    terms = TfidfFeatures(json.loads((directory / "tfidf.json").read_text(encoding="utf-8")))

    cutoffs = config["thresholds"]
    return net.eval(), (terms, config["mean"], config["std"]), np.asarray(cutoffs), config
