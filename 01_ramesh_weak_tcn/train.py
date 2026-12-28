import random
import numpy as np
import torch

from losses import step_loss, DEP_loss
from metrics import video_metrics


def to_input(features):
    # (T, D) array -> (1, D, T) tensor
    return torch.tensor(features, dtype=torch.float32).T.unsqueeze(0)
    #unsqueeze adds the batch dimension

def train_one_epoch(model, optimizer, features, labels, has_step, M, w_step, w_phase):
    # features[v]: (T, D), has_step[v]: True / False
    model.train()
    videos = list(has_step)
    random.shuffle(videos)
    total = 0
    for v in videos:
        optimizer.zero_grad()
        logits = model(to_input(features[v]))

        if has_step[v]:
            step_gt = torch.tensor(labels[v]["step"]).unsqueeze(0)
            loss = step_loss(logits, step_gt, w_step)
        else:
            #we use the dependency loss
            phase_gt = torch.tensor(labels[v]["phase"]).unsqueeze(0)
            loss = DEP_loss(logits, phase_gt, w_phase, M)

        loss.backward()
        optimizer.step()
        total += loss.item()
    return total / len(videos)


def evaluate(model, features, labels, videos):
    model.eval()
    results = []
    with torch.no_grad():
        for v in videos:
            logits = model(to_input(features[v]))
            pred = logits.argmax(dim=1).squeeze(0).numpy()
            results.append(video_metrics(pred, labels[v]["step"]))
    return {name: np.mean([r[name] for r in results]) for name in results[0]}