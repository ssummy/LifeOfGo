"""Batched connected components, group sizes and liberties (label propagation).

A component label is the smallest point index in the component. Inactive points carry the
sentinel label ``N``. Propagation takes the minimum over orthogonal same-value neighbors,
plus a pointer jump (``label[label]``), and stops when no label changes in any game.
The loop is capped at ``N + 1`` iterations: a component spans at most ``N`` points, so
plain propagation alone converges within ``N`` steps and one more confirms it.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch

from .board import Tables, pad_cells


def label_components(
    values: torch.Tensor,
    active: torch.Tensor,
    tables: Tables,
    max_iter: Optional[int] = None,
) -> torch.Tensor:
    """Label orthogonally connected components of equal value among active points.

    ``values`` and ``active`` are ``[B, N]``. Returns ``[B, N]`` int64 labels: the minimum
    point index of the component, or ``N`` for inactive points.
    """
    n = tables.n
    b = values.shape[0]
    dev = values.device
    cap = n + 1 if max_iter is None else max_iter
    idx = torch.arange(n, device=dev, dtype=torch.long).expand(b, n)
    sentinel = torch.full((b, n), n, dtype=torch.long, device=dev)
    labels = torch.where(active, idx, sentinel)

    nv = pad_cells(values)[:, tables.orth]  # [B, N, 4]
    na = pad_cells(active.to(torch.uint8))[:, tables.orth] != 0
    conn = na & active.unsqueeze(2) & (nv == values.unsqueeze(2))
    # One contiguous [B, N] mask and index column per direction: a chain of elementwise
    # minimums is much faster on the CPU than ``amin`` over a strided last dimension.
    conn_k = [conn[..., k].contiguous() for k in range(4)]
    orth_k = [tables.orth[:, k].contiguous() for k in range(4)]
    big = torch.full_like(labels, n)

    for _ in range(cap):
        padded = pad_cells(labels, n)
        new = labels
        for k in range(4):
            new = torch.minimum(new, torch.where(conn_k[k], padded[:, orth_k[k]], big))
        # Pointer jump: the label of my label's point is in my component and is no larger.
        jumped = pad_cells(new, n).gather(1, new)
        new = torch.minimum(new, jumped)
        if torch.equal(new, labels):
            break
        labels = new
    return labels


@dataclass
class GroupInfo:
    """Per-point group data for ``[B, N]`` boards; zeros on empty points."""

    labels: torch.Tensor  # int64, N on empty points
    size: torch.Tensor  # int64, stones in the point's group
    liberties: torch.Tensor  # int64, distinct empty neighbors of the point's group


def label_groups(board: torch.Tensor, tables: Tables, max_iter: Optional[int] = None) -> torch.Tensor:
    """Labels of same-color stone groups (both colors at once)."""
    return label_components(board, board != 0, tables, max_iter)


def group_sizes(labels: torch.Tensor, n: int) -> torch.Tensor:
    """Stones per group, broadcast to every stone of the group. 0 for inactive points."""
    b = labels.shape[0]
    counts = torch.zeros((b, n + 1), dtype=torch.long, device=labels.device)
    counts.scatter_add_(1, labels, (labels < n).long())
    return counts.gather(1, labels)


def liberty_counts(board: torch.Tensor, labels: torch.Tensor, tables: Tables) -> torch.Tensor:
    """Distinct liberties per group, broadcast to every stone of the group.

    An empty point adds one liberty to each distinct group among its orthogonal neighbors.
    """
    n = tables.n
    b = board.shape[0]
    nb = pad_cells(board)[:, tables.orth]  # [B, N, 4]
    nl = pad_cells(labels, n)[:, tables.orth]  # [B, N, 4]
    empty = (board == 0).unsqueeze(2)
    contrib = (nb != 0) & empty  # [B, N, 4]
    cols = []
    for k in range(4):
        c = contrib[..., k]
        for j in range(k):
            c = c & ~(contrib[..., j] & (nl[..., k] == nl[..., j]))
        cols.append(c)
    contrib = torch.stack(cols, dim=2)
    counts = torch.zeros((b, n + 1), dtype=torch.long, device=board.device)
    counts.scatter_add_(1, nl.reshape(b, -1), contrib.reshape(b, -1).long())
    counts[:, n] = 0
    return counts.gather(1, labels)


def analyze_groups(board: torch.Tensor, tables: Tables, max_iter: Optional[int] = None) -> GroupInfo:
    labels = label_groups(board, tables, max_iter)
    return GroupInfo(
        labels=labels,
        size=group_sizes(labels, tables.n),
        liberties=liberty_counts(board, labels, tables),
    )
