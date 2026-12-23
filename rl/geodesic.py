"""Distances AROUND tall buildings, for the training hint only (training only: never submitted).

Why (2026-12-18, version 8 replayed on 115 maps): failed flights cost 0.24 of the mean J 0.557, mostly
on hard maps with 40-60 buildings of 24 m or more (the ceiling is 25 m, so the drone cannot fly over
them). The hint measured straight-line distance: behind such a building every step around it is first
a step "away" from the site, so the hint punished exactly the move that solves the problem. The drone
learned to push toward the wall and stop (maps 9205, 6003, 22012: stuck 10-25 m from the start).

Here the hint measures the length of the best path that goes around tall buildings, from the official
map of the episode. Only the reward uses the map; the network never sees it (it still sees only the
official 112 values + 3 extras), so the policy stays purely learned.

How: a 2 m grid over the map. Cells within MARGIN of a building at least TALL high cost WALL_COST per
meter (finite, so a drone pressed against a wall still has a distance and is guided out); other cells
cost 1 per meter. One distance field per site, from its 5 m delivery circle, by repeated relaxation over
the 8 neighbours (NumPy, all sites at once, about 0.1 s per map). Lookups use bilinear interpolation.
"""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import numpy as np

CELL = 2.0          # meters per grid cell
TALL = 24.0         # buildings at least this high block the drone (the ceiling is 25 m)
MARGIN = 2.0        # keep this far from tall buildings (drone radius 0.5 m + room to turn)
WALL_COST = 10.0    # cost per meter inside a tall building or its margin
SITE_RADIUS = 5.0   # official delivery radius
_STEPS = [(0, 1, 1.0), (0, -1, 1.0), (1, 0, 1.0), (-1, 0, 1.0),
          (1, 1, math.sqrt(2)), (1, -1, math.sqrt(2)), (-1, 1, math.sqrt(2)), (-1, -1, math.sqrt(2))]


def cost_grid(obstacles: Sequence[tuple[float, float, float, float, float]], size_x: float, size_y: float) -> np.ndarray:
    """Cost per meter of every cell; obstacles = (x_min, x_max, y_min, y_max, top_z)."""
    nx, ny = int(math.ceil(size_x / CELL)), int(math.ceil(size_y / CELL))
    cx = (np.arange(nx) + 0.5) * CELL
    cy = (np.arange(ny) + 0.5) * CELL
    cost = np.ones((ny, nx), dtype=np.float32)
    for x0, x1, y0, y1, top in obstacles:
        if top < TALL:
            continue
        xs = (cx >= x0 - MARGIN) & (cx <= x1 + MARGIN)
        ys = (cy >= y0 - MARGIN) & (cy <= y1 + MARGIN)
        cost[np.ix_(ys, xs)] = WALL_COST
    return cost


def distance_fields(cost: np.ndarray, sites: Sequence[tuple[float, float]], max_iter: int = 2000) -> np.ndarray:
    """dist[k, row, col] = cheapest path cost from cell (row, col) into the delivery circle of site k."""
    ny, nx = cost.shape
    cx = (np.arange(nx) + 0.5) * CELL
    cy = (np.arange(ny) + 0.5) * CELL
    dist = np.full((len(sites), ny, nx), np.inf, dtype=np.float32)
    for k, (sx, sy) in enumerate(sites):
        inside = np.hypot(cx[None, :] - sx, cy[:, None] - sy) <= SITE_RADIUS
        if not inside.any():  # tiny circle between cell centers: use the nearest cell
            inside[min(ny - 1, max(0, int(sy / CELL))), min(nx - 1, max(0, int(sx / CELL)))] = True
        dist[k][inside] = 0.0
    moves = []
    for dy, dx, length in _STEPS:
        dst = (slice(max(dy, 0), ny + min(dy, 0)), slice(max(dx, 0), nx + min(dx, 0)))
        src = (slice(max(-dy, 0), ny + min(-dy, 0)), slice(max(-dx, 0), nx + min(-dx, 0)))
        edge = (length * CELL * 0.5 * (cost[dst] + cost[src])).astype(np.float32)
        moves.append((dst, src, edge))
    previous = dist.copy()
    for iteration in range(1, max_iter + 1):
        for dst, src, edge in moves:
            view = dist[(slice(None),) + dst]
            np.minimum(view, dist[(slice(None),) + src] + edge, out=view)
        if iteration % 8 == 0:  # converged: no cell changed in the last 8 rounds
            if np.array_equal(dist, previous):
                break
            np.copyto(previous, dist)
    return dist


class GeoMap:
    """Distance fields of one episode's map, indexed by task id."""

    def __init__(self, obstacles, size_x: float, size_y: float, sites: Mapping[int, tuple[float, float]]) -> None:
        self.ids = list(sites)
        self.index = {task_id: k for k, task_id in enumerate(self.ids)}
        self.sites = dict(sites)
        self.cost = cost_grid(obstacles, size_x, size_y)
        self.dist = distance_fields(self.cost, [sites[i] for i in self.ids])
        self.ny, self.nx = self.cost.shape
        # Site to site: from the center of site a into the circle of site b (as the route continues
        # from the site just served, so a delivery does not make the route jump).
        self.between = {(a, b): self.at(b, *sites[a]) for a in self.ids for b in self.ids if a != b}

    def at(self, task_id: int, x: float, y: float) -> float:
        """Path cost from point (x, y) into the delivery circle of task_id (bilinear between cell centers)."""
        field = self.dist[self.index[task_id]]
        fx = min(max(x / CELL - 0.5, 0.0), self.nx - 1.0)
        fy = min(max(y / CELL - 0.5, 0.0), self.ny - 1.0)
        i0, j0 = int(fy), int(fx)
        i1, j1 = min(i0 + 1, self.ny - 1), min(j0 + 1, self.nx - 1)
        ty, tx = fy - i0, fx - j0
        top = field[i0, j0] * (1 - tx) + field[i0, j1] * tx
        bottom = field[i1, j0] * (1 - tx) + field[i1, j1] * tx
        return float(top * (1 - ty) + bottom * ty)


def from_world(world: Any, observation: Mapping[str, Any]) -> GeoMap | None:
    """GeoMap of an official WorldMap, with the task ids of the episode's raw observation.
    Returns None if the map's delivery points do not match the observation (then the hint falls back
    to straight-line distances)."""
    px, py = (float(v) for v in observation["drone"]["position"][:2])
    sites = {int(t["id"]): (px + float(t["relative_position"][0]), py + float(t["relative_position"][1]))
             for t in observation["mission"]["deliveries"]}
    points = [(p.position.x, p.position.y) for p in world.delivery_points]
    for sx, sy in sites.values():
        if min(math.hypot(sx - x, sy - y) for x, y in points) > 0.5:
            return None
    obstacles = [(*o.footprint, float(o.top_z)) for o in world.obstacles]
    return GeoMap(obstacles, float(world.size_x), float(world.size_y), sites)
