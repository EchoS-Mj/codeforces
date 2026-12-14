from __future__ import annotations

import json
import re
import tempfile
from dataclasses import dataclass
from pathlib import Path
import numpy as np
import torch
from torch.nn.functional import normalize

TAGS = ("math", "graphs", "strings", "number theory", "trees", "geometry", "games", "probabilities")
TEXT_FIELDS = ("description", "notes", "output_spec", "input_spec")
NOTES_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
CODE_MODEL = "microsoft/codebert-base"


@dataclass
class Problem:
    filename: str
    notes: str
    code: str
    difficulty: float
    target: list[int] | None
    ids: dict


def filename_order(path: Path):
    # Helper function to ensure dataset is processed in the same order everytime
    parts = re.split(r"(\d+)", path.name)
    return [int(part) if part.isdecimal() else part for part in parts], path.name


def load_data(directory: Path, labeled: bool = True) -> list[Problem]:
    directory = Path(directory)
    if not directory.is_dir():
        raise ValueError(f"Expected a directory of problem files at {directory}")
    files = sorted((p for p in directory.glob("*.json") if p.is_file()), key=filename_order)
    problems = []
    for path in files:
        with path.open(encoding="utf-8-sig") as file:
            data = json.load(file)
        sections = []

        for field in TEXT_FIELDS:
            value = str(data.get(f"prob_desc_{field}", "")).strip()
            if value:
                sections.append(f"{field}: {value}")
        if not sections:
            raise ValueError(f"{path.name} has an empty problem statement.")
        target = None

        if labeled:
            tags = data.get("tags")
            target = [int(tag in tags) for tag in TAGS]

        difficulty = data.get("difficulty")
        difficulty = float(difficulty) if difficulty is not None else np.nan
        raw_code = data.get("source_code", "")
        problems.append(
            Problem(
                filename=path.name,
                notes="\n\n".join(sections),
                code=raw_code,
                difficulty=difficulty,
                target=target,
                ids={key: data[key] for key in ("src_uid", "code_uid") if key in data},
            )
        )
    return problems




@torch.inference_mode()
def embed(texts : list[str], model_name : str, window_size : int, cache_file : Path, device="cpu", batch=8):
    cache_file = Path(cache_file)
    if cache_file.exists():
        with np.load(cache_file, allow_pickle=False) as cached:
            return torch.from_numpy(cached["vectors"])

    from transformers import AutoModel, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
    encoder = AutoModel.from_pretrained(model_name).eval().to(device)
    vectors = torch.empty(len(texts), encoder.config.hidden_size, dtype=torch.float32)

    for start in range(0, len(texts), batch):
        documents = texts[start : start + batch]

        # Tokenize all texts in windows of fixed token length
        windows = tokenizer(
            documents,
            padding=True,
            truncation=True,
            max_length=window_size,
            return_overflowing_tokens=True,
            return_special_tokens_mask=True,
            return_tensors="pt",
        )
        # Mapping of windows to original texts
        owners = windows["overflow_to_sample_mapping"]
        sums = torch.zeros(len(documents), encoder.config.hidden_size)
        counts = torch.zeros(len(documents), 1)

        # Encode all windows
        for offset in range(0, len(owners), batch):
            part = slice(offset, offset + batch)
            attention = windows["attention_mask"][part].to(device)
            hidden = encoder(
                input_ids=windows["input_ids"][part].to(device),
                attention_mask=attention,
            )[0]

            keep = attention.bool() & ~windows["special_tokens_mask"][part].to(device).bool()
            sums.index_add_(0, owners[part], (hidden * keep.unsqueeze(-1)).sum(1).cpu())
            counts.index_add_(0, owners[part], keep.sum(1, keepdim=True).float().cpu())

        # Embed a text as the (normalization of) the sum of the windows encoding
        vectors[start : start + len(documents)] = normalize(sums / counts.clamp_min(1), dim=1)

    cache_file.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache_file, vectors=vectors.numpy())
    return vectors


def embeddings(problems : list[Problem], cache : Path, **options) -> tuple[torch.Tensor, torch.Tensor]:
    cache = Path(cache)
    notes = embed([pb.notes for pb in problems], NOTES_MODEL, 256, cache / "notes.npz", **options)
    code = embed([pb.code for pb in problems], CODE_MODEL, 512, cache / "code.npz", **options)
    return notes, code
