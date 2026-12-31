"""CPU-only Chronos-Bolt Tiny forecasts with a per-experiment prediction head."""

import os
from collections.abc import Callable
from copy import deepcopy
from functools import cache
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"

import numpy as np
import torch
from chronos.chronos_bolt import ChronosBoltModelForForecasting
from safetensors.torch import load_file, save_file

MODEL_DIR = Path(__file__).resolve().parent / "models" / "chronos-bolt-tiny"
MAX_WINDOWS = 512
Progress = Callable[[int, str], None]


@cache
def _model():
    # Only this read-only model is shared. Each run gets a fresh copy of its head.
    torch.set_num_threads(1)
    model = ChronosBoltModelForForecasting.from_pretrained(
        MODEL_DIR, local_files_only=True, use_safetensors=True
    )
    model.decoder.config.use_cache = False  # The decoder uses just one token.
    return model.eval().requires_grad_(False)


def _series(values, context, horizon, *, training):
    if not 16 <= context <= 2048 or not 1 <= horizon <= 64:
        raise ValueError("입력 길이는 16~2048, 예측 길이는 1~64로 설정해 주세요.")
    data = torch.tensor(np.asarray(values), dtype=torch.float32)
    if data.ndim != 1 or not data.isfinite().all():
        raise ValueError("결측값이나 무한대가 없는 숫자 열 하나를 선택해 주세요.")
    minimum = context + 2 * horizon if training else context
    if len(data) < minimum:
        raise ValueError(f"현재 설정에는 최소 {minimum}개의 관측값이 필요합니다.")
    return data


@torch.no_grad()
def _features(model, context):
    hidden, stats, inputs, mask = model.encode(context)
    return model.decode(inputs, mask, hidden), stats


@torch.no_grad()
def _training_data(model, train, context, horizon, progress):
    windows = train.unfold(0, context + horizon, 1)
    if len(windows) > MAX_WINDOWS:
        indices = np.linspace(0, len(windows) - 1, MAX_WINDOWS, dtype=int)
        windows = windows[indices]

    # The frozen backbone needs to run only once, independent of epoch count.
    features, targets = [], []
    for start in range(0, len(windows), 32):
        block = windows[start : start + 32]
        vectors, stats = _features(model, block[:, :context])
        # Reuse the input context's mean and scale, never the target's.
        target, _ = model.instance_norm(block[:, context:], stats)
        features.append(vectors)
        targets.append(target)
        progress(5 + 25 * (start + len(block)) // len(windows), "시계열 특징 추출 중")
    return torch.cat(features), torch.cat(targets)


def _loss(output, target, quantiles):
    # Chronos-Bolt's twice-pinball loss. Slicing is equivalent to masking the
    # unused part of the 64-step target as the original forward method does.
    predicted = output.view(len(target), len(quantiles), -1)[:, :, : target.size(1)]
    error = target[:, None, :] - predicted
    weights = quantiles[None, :, None] - (error <= 0).float()
    return (2 * (weights * error).abs()).mean(dim=1).sum(dim=1).mean()


@torch.no_grad()
def _forecast(model, head, history, horizon):
    vectors, (loc, scale) = _features(model, history[None, :])

    def quantiles(layer):
        outputs = layer(vectors).view(model.num_quantiles, -1)[:, :horizon]
        result = outputs * scale + loc
        if not result.isfinite().all():
            raise ValueError("예측값을 계산할 수 없습니다. 데이터 범위를 확인해 주세요.")
        return result

    base = quantiles(model.output_patch_embedding)
    tuned = quantiles(head)
    # Keep the model median unchanged if the independently fitted tails cross it.
    return {
        "base": base[4].tolist(),
        "tuned": tuned[4].tolist(),
        "lower": torch.minimum(tuned[0], tuned[4]).tolist(),
        "upper": torch.maximum(tuned[8], tuned[4]).tolist(),
    }


def run(
    values: np.ndarray, *, context: int, horizon: int, epochs: int, lr: float,
    batch: int, output: Path, progress: Progress,
) -> dict:
    """Hold out one horizon, fit the head, then forecast from two time origins."""
    if not 1 <= epochs <= 30 or not 4 <= batch <= 64 or not 1e-6 <= lr <= 1e-3:
        raise ValueError("에포크, 배치 크기 또는 학습률이 허용 범위를 벗어났습니다.")
    data = _series(values, context, horizon, training=True)
    train = data[:-horizon]
    progress(1, "기본 모델 불러오는 중")
    model = _model()
    features, targets = _training_data(model, train, context, horizon, progress)
    # Keep dropout off for reproducible comparisons on small samples.
    head = deepcopy(model.output_patch_embedding).requires_grad_(True)
    optimizer = torch.optim.AdamW(head.parameters(), lr=lr)
    rng = torch.Generator().manual_seed(42)
    count = len(features)
    losses = []
    for epoch in range(epochs):
        total = 0.0
        done = 0
        for indices in torch.randperm(count, generator=rng).split(batch):
            optimizer.zero_grad(set_to_none=True)
            loss = _loss(head(features[indices]), targets[indices], model.quantiles)
            if not loss.isfinite():
                raise ValueError("학습 손실을 계산할 수 없습니다. 데이터 범위를 확인해 주세요.")
            loss.backward()
            optimizer.step()
            total += loss.item() * len(indices)
            done += len(indices)
            percent = 30 + 64 * (epoch * count + done) // (epochs * count)
            progress(percent, f"예측 헤드 학습 중 · {epoch + 1}/{epochs} 에포크")
        losses.append(total / count)

    progress(96, "검증 구간과 미래 구간 예측 중")
    result = {
        "validation": _forecast(model, head, train[-context:], horizon),
        "future": _forecast(model, head, data[-context:], horizon),
        "losses": losses,
        "windows": count,
    }
    progress(98, "학습한 예측 헤드 저장 중")
    save_file(
        head.state_dict(), output,
        metadata={"model": MODEL_DIR.name, "context": str(context), "horizon": str(horizon)},
    )
    return result


def predict(values: np.ndarray, *, context: int, horizon: int, checkpoint: Path) -> dict:
    """Reuse a saved head with the latest observations of the series."""
    data = _series(values, context, horizon, training=False)
    model = _model()
    head = deepcopy(model.output_patch_embedding)
    head.load_state_dict(load_file(checkpoint))
    return _forecast(model, head, data[-context:], horizon)
