"""
Decision Engines for Auto-Scaling Strategies
=============================================
Implements: ReactiveDecisionEngine, PredictiveDecisionEngine, HybridDecisionEngine

Author: Nnawuihe Anthony (BU22CSC1125)
"""

from dataclasses import dataclass
from typing import Optional

from config import (
    SCALE_UP_THRESHOLD,
    SCALE_DOWN_THRESHOLD,
    CONFIDENCE_THRESHOLD,
    ScalingAction,
)


@dataclass
class DecisionResult:
    """Structured result from a decision engine."""
    action: str
    rule_applied: str
    reactive_signal: str
    predictive_signal: Optional[str] = None
    confidence: Optional[float] = None


class ReactiveDecisionEngine:
    """Threshold-based reactive auto-scaling engine (AWS/Azure/GCP standard)."""
    
    def __init__(self):
        self.scale_up_threshold = SCALE_UP_THRESHOLD
        self.scale_down_threshold = SCALE_DOWN_THRESHOLD
    
    def _evaluate_signal(self, utilisation: float) -> str:
        if utilisation > self.scale_up_threshold:
            return ScalingAction.SCALE_OUT
        elif utilisation < self.scale_down_threshold:
            return ScalingAction.SCALE_IN
        else:
            return ScalingAction.HOLD
    
    def decide(self, current_utilisation: float, 
               predicted_utilisation: Optional[float] = None,
               confidence: Optional[float] = None) -> DecisionResult:
        
        reactive_signal = self._evaluate_signal(current_utilisation)
        
        if reactive_signal == ScalingAction.SCALE_OUT:
            rule = f"Reactive: utilisation {current_utilisation:.2f} > {self.scale_up_threshold}"
        elif reactive_signal == ScalingAction.SCALE_IN:
            rule = f"Reactive: utilisation {current_utilisation:.2f} < {self.scale_down_threshold}"
        else:
            rule = f"Reactive: utilisation {current_utilisation:.2f} within thresholds"
        
        return DecisionResult(action=reactive_signal, rule_applied=rule, 
                              reactive_signal=reactive_signal)


class PredictiveDecisionEngine:
    """ML-forecast-based predictive auto-scaling engine (no fallback)."""
    
    def __init__(self):
        self.scale_up_threshold = SCALE_UP_THRESHOLD
        self.scale_down_threshold = SCALE_DOWN_THRESHOLD
    
    def _evaluate_signal(self, utilisation: float) -> str:
        if utilisation > self.scale_up_threshold:
            return ScalingAction.SCALE_OUT
        elif utilisation < self.scale_down_threshold:
            return ScalingAction.SCALE_IN
        else:
            return ScalingAction.HOLD
    
    def decide(self, current_utilisation: float,
               predicted_utilisation: Optional[float] = None,
               confidence: Optional[float] = None) -> DecisionResult:
        
        if predicted_utilisation is None:
            raise ValueError("PredictiveDecisionEngine requires predicted_utilisation")
        
        predictive_signal = self._evaluate_signal(predicted_utilisation)
        reactive_signal = self._evaluate_signal(current_utilisation)
        
        if predictive_signal == ScalingAction.SCALE_OUT:
            rule = f"Predictive: forecast {predicted_utilisation:.2f} > {self.scale_up_threshold}"
        elif predictive_signal == ScalingAction.SCALE_IN:
            rule = f"Predictive: forecast {predicted_utilisation:.2f} < {self.scale_down_threshold}"
        else:
            rule = f"Predictive: forecast {predicted_utilisation:.2f} within thresholds"
        
        return DecisionResult(action=predictive_signal, rule_applied=rule,
                              reactive_signal=reactive_signal,
                              predictive_signal=predictive_signal,
                              confidence=confidence)


class HybridDecisionEngine:
    """
    Hybrid auto-scaling engine with 5-rule confidence-weighted arbitration.
    
    Rule 1: Consensus Scale-Out — both agree → execute
    Rule 2: Consensus Scale-In — both agree → execute  
    Rule 3: Proactive-Only Scale-Out → execute if confidence >= 0.70
    Rule 4: Emergency Override → reactive triggers, predictive doesn't → EXECUTE
    Rule 5: Hold State → neither recommends action
    """
    
    def __init__(self):
        self.scale_up_threshold = SCALE_UP_THRESHOLD
        self.scale_down_threshold = SCALE_DOWN_THRESHOLD
        self.confidence_threshold = CONFIDENCE_THRESHOLD
    
    def _evaluate_signal(self, utilisation: float) -> str:
        if utilisation > self.scale_up_threshold:
            return ScalingAction.SCALE_OUT
        elif utilisation < self.scale_down_threshold:
            return ScalingAction.SCALE_IN
        else:
            return ScalingAction.HOLD
    
    def decide(self, current_utilisation: float,
               predicted_utilisation: Optional[float] = None,
               confidence: Optional[float] = None) -> DecisionResult:
        
        if predicted_utilisation is None:
            raise ValueError("HybridDecisionEngine requires predicted_utilisation")
        if confidence is None:
            raise ValueError("HybridDecisionEngine requires confidence score")
        
        reactive_signal = self._evaluate_signal(current_utilisation)
        predictive_signal = self._evaluate_signal(predicted_utilisation)
        
        reactive_scale_out = reactive_signal == ScalingAction.SCALE_OUT
        reactive_scale_in = reactive_signal == ScalingAction.SCALE_IN
        predictive_scale_out = predictive_signal == ScalingAction.SCALE_OUT
        predictive_scale_in = predictive_signal == ScalingAction.SCALE_IN
        
        # RULE 1: Consensus Scale-Out
        if reactive_scale_out and predictive_scale_out:
            return DecisionResult(
                action=ScalingAction.SCALE_OUT,
                rule_applied=f"Rule 1: Consensus scale-out (current={current_utilisation:.2f}, predicted={predicted_utilisation:.2f})",
                reactive_signal=reactive_signal,
                predictive_signal=predictive_signal,
                confidence=confidence)
        
        # RULE 2: Consensus Scale-In
        if reactive_scale_in and predictive_scale_in:
            return DecisionResult(
                action=ScalingAction.SCALE_IN,
                rule_applied=f"Rule 2: Consensus scale-in (current={current_utilisation:.2f}, predicted={predicted_utilisation:.2f})",
                reactive_signal=reactive_signal,
                predictive_signal=predictive_signal,
                confidence=confidence)
        
        # RULE 3: Proactive-Only Scale-Out (confidence-gated)
        if predictive_scale_out and not reactive_scale_out:
            if confidence >= self.confidence_threshold:
                return DecisionResult(
                    action=ScalingAction.SCALE_OUT,
                    rule_applied=f"Rule 3: Proactive scale-out (predicted={predicted_utilisation:.2f}, confidence={confidence:.2f} >= {self.confidence_threshold})",
                    reactive_signal=reactive_signal,
                    predictive_signal=predictive_signal,
                    confidence=confidence)
            else:
                return DecisionResult(
                    action=ScalingAction.HOLD,
                    rule_applied=f"Rule 3: Proactive REJECTED (confidence={confidence:.2f} < {self.confidence_threshold})",
                    reactive_signal=reactive_signal,
                    predictive_signal=predictive_signal,
                    confidence=confidence)
        
        # RULE 4: Emergency Override (Safety Net)
        if reactive_scale_out and not predictive_scale_out:
            return DecisionResult(
                action=ScalingAction.SCALE_OUT,
                rule_applied=f"Rule 4: EMERGENCY OVERRIDE (current={current_utilisation:.2f} > {self.scale_up_threshold}, ML missed spike)",
                reactive_signal=reactive_signal,
                predictive_signal=predictive_signal,
                confidence=confidence)
        
        # RULE 5: Hold State
        return DecisionResult(
            action=ScalingAction.HOLD,
            rule_applied=f"Rule 5: Hold (current={current_utilisation:.2f}, predicted={predicted_utilisation:.2f})",
            reactive_signal=reactive_signal,
            predictive_signal=predictive_signal,
            confidence=confidence)


def get_decision_engine(strategy: str):
    """Factory function to create the appropriate decision engine."""
    engines = {
        "reactive": ReactiveDecisionEngine,
        "predictive": PredictiveDecisionEngine,
        "hybrid": HybridDecisionEngine,
    }
    if strategy not in engines:
        raise ValueError(f"Unknown strategy '{strategy}'")
    return engines[strategy]()