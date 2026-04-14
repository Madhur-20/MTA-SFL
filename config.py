# -*- coding: utf-8 -*-
"""
config.py
---------
All hyperparameters and constants for the MTA-SFL simulation.

Correct 4-tier architecture (from paper §III.A)
------------------------------------------------
  IoT device (n1)
    ↓ splits at p1, sends δ1
  Primary UAV (n2)  ← ANY UAV nearest to IoT, selected each round
    ↓ splits at p1→p2, sends δ2
  Relay UAV (n3)    ← partner UAV selected by DDQN for the chosen PUAV
    ↓ splits at p2→p3, sends δ3
  Cloud Server (S)
    ↓ computes p3→L, returns gradients

UAV Swarm
---------
  N UAVs in the swarm — all equivalent, any can act as PUAV or Relay.
  Each round IoT selects nearest UAV as PUAV.
  DDQN then selects the best relay from the remaining N-1 UAVs.
  If a UAV is selected as PUAV next round, it has a pre-selected relay
  partner chosen by DDQN.
"""


class Config:
    # ── Network ───────────────────────────────────────────────────────────────
    NUM_ROUNDS        = 50
    NUM_UAVS          = 16           # total swarm size — any can be PUAV or Relay
    NUM_IOTS          = 2            # number of IoT devices (reduced for faster runs)
    MAX_IOTS_PER_UAV  = 3            # capacity k: max IoTs per UAV
    NUM_LAYERS        = 10
    USE_MNIST         = True         # run dataset split-learning instead of synthetic loss
    DATASET           = "uci_har"    # "mnist", "fashion_mnist", "cifar10", "cifar100", or "uci_har"
    UCI_HAR_URL       = "https://archive.ics.uci.edu/static/public/240/human%2Bactivity%2Brecognition%2Busing%2Bsmartphones.zip"
    UCI_HAR_INPUT_DIM = 561
    UCI_HAR_CLASSES   = 6
    MNIST_BATCH       = 64
    MNIST_LR          = 1e-3
    MNIST_MAX_BATCHES = 3            # batches per IoT per round (faster runs)
    MNIST_SUBSET      = 10000        # smaller subset for faster runs
    MNIST_TEST_EVERY  = 1            # test accuracy every N rounds
    BATCH_SIZE        = 32
    SNR_THRESHOLD     = 7.0          # γ_th (dB) — raised so distant UAV pairs
                                     # lose connection as they drift

    # ── Node positions (metres) ───────────────────────────────────────────────
    IOT_POS           = [0.0, 0.0, 0.0]  # used when NUM_IOTS == 1
    IOT_CENTER        = [0.0, 0.0, 0.0]
    IOT_SPREAD        = 50.0            # IoT scatter radius (m)
    UAV_CENTER        = [40.0, 40.0, 40.0]   # swarm centre, overhead of IoT (~70m from IoT center)
    UAV_SPREAD        = 100.0                 # swarm spread radius (m)
                                              # diagonal pairs ~400m → CC varies
    CLOUD_POS         = [900.0, 900.0, 0.0]  # cloud gateway closer for conservative gaps

    # ── Energy ────────────────────────────────────────────────────────────────
    INITIAL_ENERGY    = 100.0        # Joules per UAV
    HOVER_POWER       = 0.5          # P_hover (W)
    KAPPA             = 1e-27        # effective switched capacitance κ
    TX_POWER          = 0.1          # generic ref for E_comm

    # ── Radio — IoT → nearest UAV (short overhead hop) ────────────────────────
    TX_POWER_IOT      = 0.1          # W  weak sensor radio
    BANDWIDTH_IOT     = 12e6         # Hz (slightly higher for conservative gaps)
    NOISE_VAR_IOT     = 1e-10

    # ── Radio — UAV → UAV (PUAV → Relay) ─────────────────────────────────────
    TX_POWER_UAV      = 0.5          # W  neutral mid-power UAV link
    BANDWIDTH_UAV     = 12e6         # Hz  modestly higher than IoT
    NOISE_VAR_UAV     = 1e-10

    # ── Radio — Relay → Cloud (directional uplink) ────────────────────────────
    TX_POWER_CLOUD    = 1.0          # W  neutral backhaul power
    BANDWIDTH_CLOUD   = 12e6         # Hz  modestly higher than IoT
    NOISE_VAR_CLOUD   = 5e-11        # lower noise on directional antenna

    # ── IoT → Cloud direct link (legacy 2-tier baseline) ─────────────────────
    # Honest physics — same IoT radio over full ~1000m distance.
    # Log-normal shadowing (σ=4dB) applied each round via topo.step().
    SHADOW_STD_DB     = 4.0          # dB, 3GPP TR 38.901 suburban standard

    # ── Compute ───────────────────────────────────────────────────────────────
    IOT_FREQ          = 2e9          # f1 IoT (Hz)
    UAV_FREQ          = 4e9          # f_uav — faster UAV compute to favor relay processing
    CLOUD_FREQ        = 20e9         # f_S Cloud server (Hz)
    FLOPS_PER_LAYER   = 1e6          # FLOPs per layer per sample (paper value)

    # -- DVFS-like frequency steps vs remaining battery --
    # Format: (energy_ratio_threshold, frequency_multiplier)
    # Applied to IoT + UAV CPUs; cloud stays constant.
    FREQ_STEPS        = [
        (0.60, 1.00),
        (0.30, 0.80),
        (0.15, 0.60),
        (0.00, 0.40),
    ]

    # ── Smashed data ──────────────────────────────────────────────────────────
    SMASH_DIM         = 120000       # reduced to moderate comm overhead
                                     # amplifies comm cost and benefits of relays
    BIT_WIDTH         = 32
    # Approximate full-model update size for real FL payloads (in elements)
    MODEL_UPDATE_MULT = 4            # relative to SMASH_DIM
    MODEL_UPDATE_DIM  = int(SMASH_DIM * MODEL_UPDATE_MULT)

    # ── Top-k Sparsification ──────────────────────────────────────────────────
    TOP_K_RATIO       = 0.80         # k/d → CR ≈ 1.25× (least aggressive for smoother curves)

    # ── System Cost weights (Eq. 16) ──────────────────────────────────────────
    ALPHA             = 1.0          # latency weight
    BETA              = 0.5          # energy penalty weight
    GAMMA1            = 0.3          # CC reward weight
    GAMMA2            = 0.2          # hop-count penalty weight

    # ── DDQN extrinsic reward weights (Eq. 25) ────────────────────────────────
    W1                = 0.5          # ω1 CC reward
    W2                = 0.3          # ω2 hop-count penalty
    W3                = 0.2          # ω3 energy ratio penalty

    # ── DDQN ─────────────────────────────────────────────────────────────────
    GAMMA_RL          = 0.95
    LR_DDQN           = 0.01
    EPSILON_START     = 1.0
    EPSILON_END       = 0.05
    EPSILON_DECAY     = 0.97
    PSEUDO_BETA       = 0.1
    DDQN_HIDDEN       = (128, 128)
    DDQN_BATCH        = 64
    DDQN_BUFFER       = 5000
    DDQN_TARGET_UPDATE= 50
    DDQN_MIN_BUFFER   = 200
    DDQN_GRAD_CLIP    = 5.0
    # Pseudo-count binning for intrinsic bonus
    CC_BINS           = 4
    HOP_BINS          = 6            # 1..5, >=6
    EN_BINS           = 4
    SNR_BINS          = 6
    SNR_MIN_DB        = -20.0
    SNR_MAX_DB        = 40.0

    # ── LinUCB ───────────────────────────────────────────────────────────────
    ALPHA_UCB         = 1.0
    CONTEXT_DIM       = 9            # exactly as Eq. 30
    RELAY_BRIDGE_THRESHOLD = 5.0     # J; below this, enforce p2=p3

    # ── Static SFL baseline (4-tier, fixed) ──────────────────────────────────
    # Fixed: always use UAV 0 as PUAV, UAV 1 as Relay, split (6,12,18)
    STATIC_PUAV       = 0            # fixed Primary UAV index
    STATIC_RELAY      = 1            # fixed Relay UAV index
    STATIC_SPLIT      = (3, 6, 9)  # fixed split

    # Fixed split for DRL-routing baseline (relay chosen by DDQN)
    DRL_FIXED_SPLIT   = (3, 6, 9)


    # ── Plot colours ─────────────────────────────────────────────────────────
    BG_COLOR          = '#0d1117'
    AX_COLOR          = '#161b22'
    TEXT_COLOR        = '#e6edf3'
    CYAN              = '#00bcd4'
    CORAL             = '#ff6b6b'
    GOLD              = '#ffd700'
    TEAL              = '#26a69a'
    BAR_BLUE          = '#29b6f6'
    PURPLE            = '#ab47bc'


cfg = Config()
