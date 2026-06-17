"""
Configuration Constants for Hybrid Auto-Scaling System
=======================================================
All system parameters from thesis methodology (Chapter 3).

Author: Nnawuihe Anthony (BU22CSC1125)
"""

# =============================================================================
# SCALING THRESHOLDS (Section 3.5.1)
# =============================================================================

SCALE_UP_THRESHOLD = 0.75
SCALE_DOWN_THRESHOLD = 0.30
CONFIDENCE_THRESHOLD = 0.70

# =============================================================================
# RESOURCE MODEL (Section 3.8.2)
# =============================================================================

INSTANCE_CAPACITY = 100
INITIAL_INSTANCES = 1
MIN_INSTANCES = 1
MAX_INSTANCES = 50

# =============================================================================
# TIMING PARAMETERS (Section 3.5.2, 3.5.3)
# =============================================================================

FORECAST_HORIZON = 2
PROVISIONING_DELAY = 2
COOLDOWN_PERIOD = 3
TIME_STEP_MINUTES = 5

# =============================================================================
# ML MODEL PARAMETERS (Section 3.6)
# =============================================================================

SEQUENCE_LENGTH = 12
CONFIDENCE_WINDOW = 12

# =============================================================================
# COST MODEL (Section 3.8.3)
# =============================================================================

COST_PER_INSTANCE_PER_STEP = 0.10

# =============================================================================
# SCALING ACTIONS
# =============================================================================

class ScalingAction:
    SCALE_OUT = "SCALE_OUT"
    SCALE_IN = "SCALE_IN"
    HOLD = "HOLD"

class Strategy:
    REACTIVE = "reactive"
    PREDICTIVE = "predictive"
    HYBRID = "hybrid"