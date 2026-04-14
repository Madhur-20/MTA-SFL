# -*- coding: utf-8 -*-
"""
environment.py
--------------
UAV-IoT swarm environment for MTA-SFL.

Correct Architecture (paper §III.A)
------------------------------------
  ALL UAVs are equivalent — any can act as PUAV or Relay each round.

  Node indices:
    0          = IoT device (fixed ground)
    1 .. N     = UAV swarm  (all equivalent, drift each round)
    N+1        = Cloud Server (fixed)

  Each round:
    1. IoT selects nearest UAV as Primary UAV (n2)
    2. DDQN selects best relay from remaining N-1 UAVs (n3)
    3. LinUCB selects split (p1, p2, p3) for IoT→PUAV→Relay→Cloud
    4. Smashed data flows through the 4-tier chain

Radio tiers
-----------
  IoT   → PUAV   : TX=0.1W, BW=10MHz  (short overhead hop)
  PUAV  → Relay  : TX=0.5W, BW=20MHz  (UAV-to-UAV)
  Relay → Cloud  : TX=2.0W, BW=40MHz  (directional uplink)
  IoT   → Cloud  : TX=0.1W, BW=10MHz  (legacy 2-tier baseline)
"""

import numpy as np
from collections import deque
from config import cfg


# ─────────────────────────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def flops(a: int, b: int, batch_size: int | float | None = None) -> float:
    bs = cfg.BATCH_SIZE if batch_size is None else batch_size
    return max(0, b - a) * cfg.FLOPS_PER_LAYER * bs


def transmission_rate(snr_linear: float, bandwidth: float) -> float:
    return bandwidth * np.log2(1.0 + max(snr_linear, 1e-9))


def sparse_payload(dim: int, k: int) -> int:
    r = int(np.ceil(np.log2(dim + 1)))
    return k * (cfg.BIT_WIDTH + r)


def compression_ratio(dim: int, k: int) -> float:
    r = int(np.ceil(np.log2(dim + 1)))
    return (dim * cfg.BIT_WIDTH) / (k * (cfg.BIT_WIDTH + r))


def _path_loss(dist: float) -> float:
    return (4 * np.pi * dist / 0.125) ** 2


def _snr_linear(dist: float, tx_power: float, noise_var: float) -> float:
    return tx_power / (_path_loss(dist) * noise_var + 1e-30)


# ─────────────────────────────────────────────────────────────────────────────
# NETWORK TOPOLOGY
# ─────────────────────────────────────────────────────────────────────────────

class NetworkTopology:
    """
    Time-varying UAV swarm topology.

    All N UAVs are equivalent — they drift each round and any can be
    selected as PUAV (by IoT proximity) or Relay (by DDQN).

    Node index layout:
      0          = IoT (fixed)
      1 .. N     = UAV swarm (all drift)
      N+1        = Cloud Server (fixed)

    SNR model per link type:
      IoT→UAV   : TX_POWER_IOT,   BANDWIDTH_IOT,   NOISE_VAR_IOT
      UAV→UAV   : TX_POWER_UAV,   BANDWIDTH_UAV,   NOISE_VAR_UAV
      UAV→Cloud : TX_POWER_CLOUD, BANDWIDTH_CLOUD, NOISE_VAR_CLOUD
    """

    def __init__(self):
        self.num_iots = cfg.NUM_IOTS
        self.num_uavs = cfg.NUM_UAVS
        self.uav_start = self.num_iots
        self.num_nodes = self.num_iots + self.num_uavs + 1    # IoTs + N UAVs + Cloud
        self.cloud_idx = self.num_nodes - 1
        self.positions = self._init_positions()
        self.snr_matrix  = np.zeros((self.num_nodes, self.num_nodes))
        self.adj_matrix  = np.zeros((self.num_nodes, self.num_nodes))
        self.iot_cloud_snr = np.zeros(self.num_iots, dtype=float)  # per IoT

    def _init_positions(self) -> np.ndarray:
        pos = np.zeros((self.num_nodes, 3))
        if self.num_iots == 1:
            pos[0] = cfg.IOT_POS
        else:
            cx, cy, cz = cfg.IOT_CENTER
            for i in range(self.num_iots):
                r = cfg.IOT_SPREAD * np.sqrt(np.random.rand())
                theta = 2 * np.pi * np.random.rand()
                pos[i] = [cx + r * np.cos(theta),
                          cy + r * np.sin(theta),
                          cz]
        cx, cy, cz = cfg.UAV_CENTER
        for i in range(self.num_uavs):
            angle  = 2 * np.pi * i / self.num_uavs
            r      = cfg.UAV_SPREAD * 0.5 + cfg.UAV_SPREAD * 0.5 * np.random.rand()
            pos[self.uav_start + i] = [cx + r * np.cos(angle),
                                       cy + r * np.sin(angle),
                                       cz + 15 * (np.random.rand() - 0.5)]
        pos[-1] = cfg.CLOUD_POS       # Cloud server
        return pos

    def step(self, t: int):
        """Random-walk all UAVs, recompute graph, update IoT→Cloud SNR."""
        for i in range(self.uav_start, self.cloud_idx):   # only UAVs drift
            delta       = np.random.randn(3) * 20.0
            delta[2]    = np.clip(delta[2], -8, 8)
            self.positions[i]    += delta
            self.positions[i, 2]  = np.clip(self.positions[i, 2], 10, 150)
        self._recompute_graph()
        self._update_iot_cloud_snr()

    def _link_snr_db(self, i: int, j: int) -> float:
        dist = np.linalg.norm(self.positions[i] - self.positions[j]) + 1e-3
        if i < self.num_iots:
            # IoT transmitting -> use IoT radio
            snr = _snr_linear(dist, cfg.TX_POWER_IOT, cfg.NOISE_VAR_IOT)
        elif self.uav_start <= i < self.uav_start + self.num_uavs:
            # UAV transmitting
            if j == self.cloud_idx:
                snr = _snr_linear(dist, cfg.TX_POWER_CLOUD, cfg.NOISE_VAR_CLOUD)
            else:
                snr = _snr_linear(dist, cfg.TX_POWER_UAV, cfg.NOISE_VAR_UAV)
        else:
            snr = _snr_linear(dist, cfg.TX_POWER_CLOUD, cfg.NOISE_VAR_CLOUD)
        return 10 * np.log10(snr + 1e-20)

    def _recompute_graph(self):
        n = self.num_nodes
        for i in range(n):
            for j in range(n):
                if i != j:
                    self.snr_matrix[i, j] = self._link_snr_db(i, j)
        self.adj_matrix = (self.snr_matrix >= cfg.SNR_THRESHOLD).astype(float)
        np.fill_diagonal(self.adj_matrix, 0)

    def _update_iot_cloud_snr(self):
        """
        Refresh IoT->Cloud SNR with log-normal shadowing each round.
        sigma=4dB (3GPP TR 38.901 suburban).
        """
        for iot in range(self.num_iots):
            dist = np.linalg.norm(self.positions[iot] - self.positions[self.cloud_idx]) + 1e-3
            snr_base = _snr_linear(dist, cfg.TX_POWER_IOT, cfg.NOISE_VAR_IOT)
            shadow_db = np.random.normal(0, cfg.SHADOW_STD_DB)
            self.iot_cloud_snr[iot] = snr_base * (10 ** (shadow_db / 10))

    def shortest_uav_path_to_cloud(self, start_uav: int) -> list[int] | None:
        """
        Shortest-hop path from a UAV to the cloud using the UAV swarm graph.
        Only UAVs and the Cloud are eligible as relay nodes (no IoTs).
        Returns list of node indices [start_uav, ..., cloud] or None if disconnected.
        """
        allowed = set(range(self.uav_start, self.cloud_idx + 1))
        if start_uav not in allowed:
            return None

        queue = deque([start_uav])
        prev = {start_uav: None}
        while queue:
            node = queue.popleft()
            if node == self.cloud_idx:
                break
            for nb in allowed:
                if nb not in prev and self.adj_matrix[node, nb] > 0:
                    prev[nb] = node
                    queue.append(nb)

        if self.cloud_idx not in prev:
            return None

        path = []
        cur = self.cloud_idx
        while cur is not None:
            path.append(cur)
            cur = prev[cur]
        path.reverse()
        return path
    def best_uav_for_iot(self, iot_idx: int) -> int:
        """
        Select the UAV with best SNR for this IoT device.
        Returns UAV global index.
        """
        uav_indices = list(range(self.uav_start, self.uav_start + self.num_uavs))
        snrs = self.snr_matrix[iot_idx, uav_indices]
        return uav_indices[int(np.argmax(snrs))]

    def closest_uav_to_uav(self, uav_idx: int) -> int | None:
        """
        Select the closest UAV to the given UAV (by Euclidean distance).
        Returns UAV global index or None if no other UAV exists.
        """
        uav_indices = list(range(self.uav_start, self.uav_start + self.num_uavs))
        if len(uav_indices) <= 1:
            return None
        candidates = [u for u in uav_indices if u != uav_idx]
        if not candidates:
            return None
        dists = [np.linalg.norm(self.positions[u] - self.positions[uav_idx]) for u in candidates]
        return candidates[int(np.argmin(dists))]

    def assign_iots_to_uavs(self, max_per_uav: int) -> tuple:
        """
        Assign each IoT to the UAV with best SNR subject to capacity.
        Returns (assignments, unassigned).
        assignments: dict {uav_global_idx: [iot_idx, ...]}
        unassigned: list of iot_idx
        """
        uav_indices = list(range(self.uav_start, self.uav_start + self.num_uavs))
        capacity = {u: max_per_uav for u in uav_indices}
        assignments = {u: [] for u in uav_indices}
        unassigned = []

        iot_order = []
        for iot in range(self.num_iots):
            snrs = self.snr_matrix[iot, uav_indices]
            order = list(np.argsort(snrs)[::-1])
            iot_order.append((snrs[order[0]], iot, order))
        iot_order.sort(key=lambda x: x[0], reverse=True)

        for _, iot, order in iot_order:
            assigned = False
            for idx in order:
                uav = uav_indices[idx]
                if capacity[uav] > 0 and self.snr_matrix[iot, uav] >= cfg.SNR_THRESHOLD:
                    assignments[uav].append(iot)
                    capacity[uav] -= 1
                    assigned = True
                    break
            if not assigned:
                unassigned.append(iot)

        return assignments, unassigned
    def clustering_coefficient(self, uav_idx: int) -> float:
        """
        Local CC of UAV node uav_idx (global index 1..N).  (Eq. 2)
        """
        neighbors = np.where(self.adj_matrix[uav_idx] > 0)[0]
        ki = len(neighbors)
        if ki < 2:
            return 0.0
        edges = sum(
            self.adj_matrix[neighbors[a], neighbors[b]]
            for a in range(ki) for b in range(a + 1, ki)
        )
        return (2 * edges) / (ki * (ki - 1))

    def hop_count_to_cloud(self, uav_idx: int) -> int:
        """BFS min-hop count from UAV to Cloud Server. (Eq. 3)"""
        visited = {uav_idx}
        queue   = deque([(uav_idx, 0)])
        while queue:
            node, depth = queue.popleft()
            if node == self.cloud_idx:
                return depth
            for nb in range(self.num_nodes):
                if self.adj_matrix[node, nb] > 0 and nb not in visited:
                    visited.add(nb)
                    queue.append((nb, depth + 1))
        return 10

    def link_rate(self, i: int, j: int, bandwidth_override: float | None = None) -> float:
        """Shannon capacity [bits/s]. If bandwidth_override is set, use it."""
        snr_lin = 10 ** (self.snr_matrix[i, j] / 10)
        if bandwidth_override is not None:
            bw = bandwidth_override
        elif i < self.num_iots:
            bw = cfg.BANDWIDTH_IOT
        elif self.uav_start <= i < self.uav_start + self.num_uavs:
            bw = cfg.BANDWIDTH_CLOUD if j == self.cloud_idx else cfg.BANDWIDTH_UAV
        else:
            bw = cfg.BANDWIDTH_CLOUD
        return transmission_rate(snr_lin, bw)

    def iot_uav_rate(self, iot_idx: int, puav_idx: int, num_iots_on_puav: int) -> float:
        """
        OFDMA uplink rate for IoT -> PUAV (Eq. 2):
        R_i,j = (B_total / K_j) * log2(1 + SNR_i,j)
        """
        k = max(int(num_iots_on_puav), 1)
        bw = cfg.BANDWIDTH_IOT / k
        return self.link_rate(iot_idx, puav_idx, bandwidth_override=bw)

# ENERGY MODEL
class EnergyModel:
    """
    Battery tracker for IoTs (idx 0..M-1) and all N UAVs (idx M..M+N-1).
    Cloud Server has uninterrupted power -> not tracked.

    All UAVs have the same CPU frequency (UAV_FREQ) since they are
    equivalent swarm members.
    """

    def __init__(self):
        self.num_iots = cfg.NUM_IOTS
        self.num_uavs = cfg.NUM_UAVS
        self.uav_start = self.num_iots
        n = self.num_iots + self.num_uavs
        self.residual = np.full(n, cfg.INITIAL_ENERGY, dtype=float)
        self._freq = [cfg.IOT_FREQ] * self.num_iots + [cfg.UAV_FREQ] * self.num_uavs
        for node in range(n):
            self._refresh_freq(node)

    def _refresh_freq(self, node: int):
        """Piecewise-constant DVFS based on remaining battery."""
        if node < self.num_iots:
            base = cfg.IOT_FREQ
        else:
            base = cfg.UAV_FREQ
        ratio = self.residual[node] / cfg.INITIAL_ENERGY
        mult = cfg.FREQ_STEPS[-1][1]
        for thresh, m in cfg.FREQ_STEPS:
            if ratio >= thresh:
                mult = m
                break
        self._freq[node] = base * mult

    def freq(self, node: int) -> float:
        return self._freq[node]

    def compute_energy(self, node: int, num_layers: int, batch_size: int | float | None = None) -> float:
        """E_comp = kappa * f^2 * FLOPs (III.F.1)"""
        return cfg.KAPPA * (self._freq[node] ** 2) * flops(0, num_layers, batch_size=batch_size)

    def comm_energy(self, tx_time: float, tx_power: float) -> float:
        return tx_power * tx_time

    def hover_energy(self, t_total: float) -> float:
        return cfg.HOVER_POWER * t_total

    def update(self, node: int, e_comp: float,
               e_comm: float, e_hover: float = 0.0):
        self.residual[node] = max(
            self.residual[node] - e_comp - e_comm - e_hover, 0.01)
        self._refresh_freq(node)

# LATENCY MODEL  (Eq. 12)
# ─────────────────────────────────────────────────────────────────────────────

def compute_latency(split: tuple,
                    puav_idx: int,
                    relay_idx: int,
                    topo: NetworkTopology,
                    energy: EnergyModel,
                    iot_indices: list,
                    batch_size: int | float | None = None) -> float:
    """
    T_total = sum of stage latencies (Eq. 12) with OFDMA IoT uplink.
    PUAV waits for all sensors, then processes stacked batch.
    """
    if not iot_indices:
        return 0.0
    p1, p2, p3 = split
    bridge = (p2 == p3)
    k = int(cfg.TOP_K_RATIO * cfg.SMASH_DIM)
    bits = sparse_payload(cfg.SMASH_DIM, k)

    cloud = topo.cloud_idx

    bs = cfg.BATCH_SIZE if batch_size is None else batch_size

    # Stage 1: each IoT computes p1 and transmits via OFDMA
    t_stage1 = 0.0
    for iot in iot_indices:
        t_comp1 = flops(0, p1, bs) / energy.freq(iot)
        t_comm1 = bits / (topo.iot_uav_rate(iot, puav_idx, len(iot_indices)) + 1e3)
        t_stage1 = max(t_stage1, t_comp1 + t_comm1)

    m = len(iot_indices)
    # Stage 2: PUAV processes stacked batch and forwards
    t_comp2 = flops(p1, p2, bs * m) / energy.freq(puav_idx)
    if puav_idx == relay_idx:
        t_comm2 = 0.0
    else:
        t_comm2 = (bits * m) / (topo.link_rate(puav_idx, relay_idx) + 1e3)

    # Stage 3: Relay processes (if not bridge) and forwards
    if relay_idx == puav_idx:
        t_comp3 = 0.0
    else:
        t_comp3 = 0.0 if bridge else flops(p2, p3, bs * m) / energy.freq(relay_idx)
    t_comm3 = (bits * m) / (topo.link_rate(relay_idx, cloud) + 1e3)

    # Stage 4: Cloud processes remaining layers
    t_comp4 = flops(p3, cfg.NUM_LAYERS, bs * m) / cfg.CLOUD_FREQ

    return t_stage1 + t_comp2 + t_comm2 + t_comp3 + t_comm3 + t_comp4


def baseline_static_latency(topo: NetworkTopology,
                             energy: EnergyModel,
                             iot_indices: list,
                             batch_size: int | float | None = None) -> float:
    """
    Baseline 1: Static SFL (4-tier, fixed PUAV/Relay/split).
    """
    if not iot_indices:
        return 0.0
    puav_idx = topo.uav_start + cfg.STATIC_PUAV
    relay_idx = topo.uav_start + cfg.STATIC_RELAY
    split = cfg.STATIC_SPLIT

    base = compute_latency(split, puav_idx, relay_idx, topo, energy, iot_indices, batch_size=batch_size)
    return base


def _path_comm_time(path: list[int], bits: float, topo: NetworkTopology) -> float:
    t_comm = 0.0
    for i in range(len(path) - 1):
        u = path[i]
        v = path[i + 1]
        t_comm += bits / (topo.link_rate(u, v) + 1e3)
    return t_comm


def _shortest_path_or_direct(topo: NetworkTopology, start_uav: int) -> list[int]:
    path = topo.shortest_uav_path_to_cloud(start_uav)
    if path is None:
        return [start_uav, topo.cloud_idx]
    return path


def compute_latency_with_path(split: tuple,
                              puav_idx: int,
                              relay_idx: int,
                              topo: NetworkTopology,
                              energy: EnergyModel,
                              iot_indices: list,
                              path_relay_to_cloud: list[int],
                              batch_size: int | float | None = None) -> float:
    """
    Latency with explicit multi-hop routing from relay to cloud.
    """
    if not iot_indices:
        return 0.0
    p1, p2, p3 = split
    bridge = (p2 == p3)
    bs = cfg.BATCH_SIZE if batch_size is None else batch_size
    k = int(cfg.TOP_K_RATIO * cfg.SMASH_DIM)
    bits = sparse_payload(cfg.SMASH_DIM, k)

    # Stage 1: each IoT computes p1 and transmits via OFDMA
    t_stage1 = 0.0
    for iot in iot_indices:
        t_comp1 = flops(0, p1, bs) / energy.freq(iot)
        t_comm1 = bits / (topo.iot_uav_rate(iot, puav_idx, len(iot_indices)) + 1e3)
        t_stage1 = max(t_stage1, t_comp1 + t_comm1)

    m = len(iot_indices)
    # Stage 2: PUAV processes stacked batch and forwards
    t_comp2 = flops(p1, p2, bs * m) / energy.freq(puav_idx)
    if puav_idx == relay_idx:
        t_comm2 = 0.0
    else:
        t_comm2 = (bits * m) / (topo.link_rate(puav_idx, relay_idx) + 1e3)

    # Stage 3: Relay processes (if not bridge) and forwards over multi-hop path
    if relay_idx == topo.cloud_idx:
        t_comp3 = 0.0
        t_comm3 = 0.0
    elif relay_idx == puav_idx:
        t_comp3 = 0.0
        t_comm3 = _path_comm_time(path_relay_to_cloud, bits * m, topo)
    else:
        t_comp3 = 0.0 if bridge else flops(p2, p3, bs * m) / energy.freq(relay_idx)
        t_comm3 = _path_comm_time(path_relay_to_cloud, bits * m, topo)

    # Stage 4: Cloud processes remaining layers
    t_comp4 = flops(p3, cfg.NUM_LAYERS, bs * m) / cfg.CLOUD_FREQ

    return t_stage1 + t_comp2 + t_comm2 + t_comp3 + t_comm3 + t_comp4


def baseline_adaptive_3tier_latency(topo: NetworkTopology,
                                     energy: EnergyModel,
                                     iot_indices: list,
                                     batch_size: int | float | None = None) -> float:
    """
    Baseline 2: Adaptive 3-Tier SFL (IoT -> PUAV -> Relay -> Cloud),
    relay is the closest UAV to PUAV, adaptive split across all tiers.
    """
    if not iot_indices:
        return 0.0
    bs = cfg.BATCH_SIZE if batch_size is None else batch_size
    k = int(cfg.TOP_K_RATIO * cfg.SMASH_DIM)
    bits = sparse_payload(cfg.SMASH_DIM, k)

    # Pre-compute PUAV assignment counts for OFDMA rates
    puav_for_iot = {iot: topo.best_uav_for_iot(iot) for iot in iot_indices}
    puav_counts = {}
    for puav in puav_for_iot.values():
        puav_counts[puav] = puav_counts.get(puav, 0) + 1

    latencies = []
    for iot in iot_indices:
        puav = puav_for_iot[iot]
        r_iot_puav = topo.iot_uav_rate(iot, puav, puav_counts[puav])

        relay = topo.closest_uav_to_uav(puav)
        if relay is None:
            relay = puav

        best_latency = float('inf')
        e_iot = energy.residual[iot]
        f_iot = energy.freq(iot)
        e_puav = energy.residual[puav]
        f_puav = energy.freq(puav)
        e_relay = energy.residual[relay]
        f_relay = energy.freq(relay)

        for p1 in range(1, cfg.NUM_LAYERS - 1):
            e_comp_iot = cfg.KAPPA * (f_iot ** 2) * flops(0, p1)
            if e_comp_iot >= e_iot:
                continue
            t_comp_iot = flops(0, p1, bs) / f_iot
            t_comm1 = bits / (r_iot_puav + 1e3)

            for p2 in range(p1, cfg.NUM_LAYERS):
                e_comp_puav = cfg.KAPPA * (f_puav ** 2) * flops(p1, p2)
                if e_comp_puav >= e_puav:
                    continue
                t_comp_puav = flops(p1, p2, bs) / f_puav
                t_comm2 = bits / (topo.link_rate(puav, relay) + 1e3)

                for p3 in range(p2, cfg.NUM_LAYERS):
                    if relay == puav and p3 > p2:
                        continue
                    e_comp_relay = cfg.KAPPA * (f_relay ** 2) * flops(p2, p3)
                    if e_comp_relay >= e_relay:
                        continue
                    t_comp_relay = flops(p2, p3, bs) / f_relay if p3 > p2 else 0.0
                    t_comm3 = bits / (topo.link_rate(relay, topo.cloud_idx) + 1e3)
                    t_comp_cloud = flops(p3, cfg.NUM_LAYERS, bs) / cfg.CLOUD_FREQ

                    total = (t_comp_iot + t_comm1 +
                             t_comp_puav + t_comm2 +
                             t_comp_relay + t_comm3 +
                             t_comp_cloud)
                    if total < best_latency:
                        best_latency = total

        if best_latency == float('inf'):
            # If no split is energy-feasible, place all compute at the cloud.
            t_comm1 = bits / (r_iot_puav + 1e3)
            t_comm2 = bits / (topo.link_rate(puav, relay) + 1e3)
            t_comm3 = bits / (topo.link_rate(relay, topo.cloud_idx) + 1e3)
            best_latency = t_comm1 + t_comm2 + t_comm3 + flops(0, cfg.NUM_LAYERS, bs) / cfg.CLOUD_FREQ

        latencies.append(best_latency)

    return float(np.mean(latencies))


def baseline_hierarchical_nosplit_latency(topo: NetworkTopology,
                                          energy: EnergyModel,
                                          iot_indices: list,
                                          batch_size: int | float | None = None) -> float:
    """
    Baseline 3: Hierarchical FL (no split).
    IoT -> PUAV -> Cloud, with shortest-path routing inside the UAV swarm.
    Communication payload size uses full-model updates (real FL payload).
    """
    if not iot_indices:
        return 0.0
    bs = cfg.BATCH_SIZE if batch_size is None else batch_size
    bits = cfg.MODEL_UPDATE_DIM * cfg.BIT_WIDTH

    # Pre-compute PUAV assignment counts for OFDMA rates
    puav_for_iot = {iot: topo.best_uav_for_iot(iot) for iot in iot_indices}
    puav_counts = {}
    for puav in puav_for_iot.values():
        puav_counts[puav] = puav_counts.get(puav, 0) + 1

    latencies = []
    for iot in iot_indices:
        puav = puav_for_iot[iot]
        r_iot_puav = topo.iot_uav_rate(iot, puav, puav_counts[puav])
        path = topo.shortest_uav_path_to_cloud(puav)
        if path is None:
            path = [puav, topo.cloud_idx]

        # IoT computes full model, then sends update to PUAV, PUAV forwards to Cloud.
        t_comp_iot = flops(0, cfg.NUM_LAYERS, bs) / energy.freq(iot)
        t_comm1 = bits / (r_iot_puav + 1e3)
        t_comm2 = _path_comm_time(path, bits, topo)

        latencies.append(t_comp_iot + t_comm1 + t_comm2)

    return float(np.mean(latencies))


def baseline_static_shortestpath_latency(topo: NetworkTopology,
                                         energy: EnergyModel,
                                         iot_indices: list,
                                         batch_size: int | float | None = None) -> float:
    """
    Baseline: Static SFL with shortest-path routing (fixed split, MANET shortest path).
    """
    if not iot_indices:
        return 0.0
    split = cfg.STATIC_SPLIT
    latencies = []
    for iot in iot_indices:
        puav = topo.best_uav_for_iot(iot)
        path = _shortest_path_or_direct(topo, puav)
        relay = path[1] if len(path) > 1 else puav
        relay_path = path[1:] if len(path) > 1 else [puav, topo.cloud_idx]
        lat = compute_latency_with_path(split, puav, relay, topo, energy, [iot],
                                        relay_path, batch_size=batch_size)
        latencies.append(lat)
    return float(np.mean(latencies))


def baseline_adaptive_shortestpath_latency(topo: NetworkTopology,
                                           energy: EnergyModel,
                                           iot_indices: list,
                                           linucb_agent,
                                           batch_size: int | float | None = None) -> float:
    """
    Baseline: Adaptive SFL with shortest-path routing (LinUCB split, MANET shortest path).
    """
    if not iot_indices:
        return 0.0
    latencies = []
    for iot in iot_indices:
        puav = topo.best_uav_for_iot(iot)
        path = _shortest_path_or_direct(topo, puav)
        relay = path[1] if len(path) > 1 else puav
        relay_path = path[1:] if len(path) > 1 else [puav, topo.cloud_idx]
        split, ctx = linucb_agent.select_split(puav, relay, topo, energy, [iot])
        lat = compute_latency_with_path(split, puav, relay, topo, energy, [iot],
                                        relay_path, batch_size=batch_size)
        reward = linucb_agent.reward(split, puav, relay, topo, energy, lat, [iot],
                                     batch_size=batch_size)
        linucb_agent.update(split, ctx, reward)
        latencies.append(lat)
    return float(np.mean(latencies))


def baseline_centralized_relay_latency(topo: NetworkTopology,
                                       energy: EnergyModel,
                                       iot_indices: list,
                                       linucb_agent,
                                       batch_size: int | float | None = None) -> float:
    """
    Baseline: Centralized Multi-Hop SFL where all PUAVs use the same relay.
    """
    if not iot_indices:
        return 0.0
    uav_indices = list(range(topo.uav_start, topo.uav_start + topo.num_uavs))
    relay = max(uav_indices, key=lambda u: topo.clustering_coefficient(u))
    relay_path = _shortest_path_or_direct(topo, relay)
    latencies = []
    for iot in iot_indices:
        puav = topo.best_uav_for_iot(iot)
        split, ctx = linucb_agent.select_split(puav, relay, topo, energy, [iot])
        lat = compute_latency_with_path(split, puav, relay, topo, energy, [iot],
                                        relay_path, batch_size=batch_size)
        reward = linucb_agent.reward(split, puav, relay, topo, energy, lat, [iot],
                                     batch_size=batch_size)
        linucb_agent.update(split, ctx, reward)
        latencies.append(lat)
    return float(np.mean(latencies))


def baseline_sota_adaptive_1to1_latency(topo: NetworkTopology,
                                        energy: EnergyModel,
                                        iot_indices: list,
                                        batch_size: int | float | None = None) -> float:
    """
    Baseline: SOTA Adaptive SFL (1:1 client-server topology, IoT -> Cloud).
    """
    if not iot_indices:
        return 0.0
    bs = cfg.BATCH_SIZE if batch_size is None else batch_size
    k = int(cfg.TOP_K_RATIO * cfg.SMASH_DIM)
    bits = sparse_payload(cfg.SMASH_DIM, k)
    latencies = []
    for iot in iot_indices:
        best = float('inf')
        f_iot = energy.freq(iot)
        for p1 in range(1, cfg.NUM_LAYERS + 1):
            e_comp_iot = energy.compute_energy(iot, p1, batch_size=bs)
            if e_comp_iot >= energy.residual[iot]:
                continue
            t_comp_iot = flops(0, p1, bs) / f_iot
            t_comm = bits / (topo.link_rate(iot, topo.cloud_idx) + 1e3)
            t_comp_cloud = flops(p1, cfg.NUM_LAYERS, bs) / cfg.CLOUD_FREQ
            total = t_comp_iot + t_comm + t_comp_cloud
            if total < best:
                best = total
        if best == float('inf'):
            best = bits / (topo.link_rate(iot, topo.cloud_idx) + 1e3) + flops(0, cfg.NUM_LAYERS, bs) / cfg.CLOUD_FREQ
        latencies.append(best)
    return float(np.mean(latencies))
