"""
Safety & Accident Risk Predictor for MiniVision.

Week 8 Enhancement: Adds traffic safety analysis & accident risk scoring.

This module analyzes traffic scenes using:
  1. Visual cues (from captions + VQA)
  2. OCR text (road codes, speed limits, warnings)
  3. Heuristic rules (halted vehicles, congestion, pedestrians)
  4. Location context (highways vs urban areas)

Outputs:
  - Safety Score: 0.0 (high risk) to 1.0 (safe)
  - Risk Factors: List of detected hazards
  - Recommendations: Safety suggestions
  - Risk Level: "LOW", "MEDIUM", "HIGH", "CRITICAL"
"""

from typing import Any, Dict, List, Optional, Tuple
import re

try:
    import torch
    from torch import nn
except Exception:  # pragma: no cover
    torch = None
    nn = None


if nn is not None:
    _SafetyHeadBase = nn.Module
else:
    _SafetyHeadBase = object


class SafetyHead(_SafetyHeadBase):
    """
    Neural head for accident risk classification.
    
    Takes fused visual-text representation and predicts:
      - Binary accident risk (will/won't crash in next 10s)
      - Multi-class risk level (low/medium/high/critical)
    """
    
    def __init__(self, hidden_dim: int, num_risk_classes: int = 4):
        """
        Args:
            hidden_dim: Dimension of fused representation
            num_risk_classes: Number of risk levels (4: low, medium, high, critical)
        """
        if nn is None:
            raise ImportError("SafetyHead requires torch. Install torch to use neural safety prediction.")
        super().__init__()
        self.risk_classifier = nn.Linear(hidden_dim, num_risk_classes)
        self.attention_weights = nn.Linear(hidden_dim, 1)
        
    def forward(self, fused: "torch.Tensor") -> Tuple["torch.Tensor", "torch.Tensor"]:
        """
        Args:
            fused: [batch_size, hidden_dim] fused representation
            
        Returns:
            risk_logits: [batch_size, num_risk_classes] logits for each risk level
            attention: [batch_size, 1] attention weight for interpretability
        """
        risk_logits = self.risk_classifier(fused)
        attention = torch.sigmoid(self.attention_weights(fused))
        return risk_logits, attention


class AccidentPredictor:
    """
    Comprehensive accident prediction system for traffic scenes.
    
    Combines:
      1. Neural predictions from SafetyHead
      2. Rule-based hazard detection
      3. OCR-based context analysis
      4. Location-aware risk factors
    """
    
    RISK_LEVELS = ["LOW", "MEDIUM", "HIGH", "CRITICAL"]
    RISK_THRESHOLDS = {
        "LOW": (0.8, 1.0),
        "MEDIUM": (0.5, 0.8),
        "HIGH": (0.2, 0.5),
        "CRITICAL": (0.0, 0.2),
    }
    
    # Hazard indicators in captions
    HAZARD_KEYWORDS = {
        "halted": 0.7,              # Stopped vehicle = HIGH RISK
        "stopped": 0.7,
        "stalled": 0.8,
        "broken": 0.6,
        "damage": 0.8,
        "damaged": 0.8,
        "crash": 0.9,               # Accident = CRITICAL
        "collision": 0.9,
        "accident": 0.9,
        "pedestrian": 0.7,          # Pedestrian crossing = HIGH
        "crossing": 0.7,
        "jaywalking": 0.8,
        "congestion": 0.5,          # Traffic = MEDIUM
        "traffic": 0.1,
        "heavy": 0.4,
        "crowded": 0.5,
        "slow": 0.3,
        "queue": 0.4,
        "rear": 0.6,                # Rear-end risk
        "tailgating": 0.8,
        "swerve": 0.7,              # Erratic movement
        "skid": 0.8,
        "hydroplane": 0.9,
        "rain": 0.4,                # Weather/visibility
        "fog": 0.5,
        "night": 0.3,
        "dark": 0.3,
        "unlit": 0.4,
        "blind": 0.6,               # Visibility issues
        "hidden": 0.5,
        "debris": 0.6,              # Road hazards
        "pothole": 0.5,
        "construction": 0.4,
        "obstacle": 0.6,
        "obstruction": 0.7,
        "blocked": 0.7,
        "tow": 0.6,
    }
    
    # OCR patterns that affect risk
    OCR_PATTERNS = {
        r"(?i)(school\s+zone|school\s+ahead)": 0.5,  # School zone
        r"(?i)(construction|work\s+zone)": 0.4,       # Construction
        r"(?i)(speed\s+limit\s+\d+)": lambda x: 0.3,  # Speed limits increase risk if low
        r"(?i)(exit|off\s+ramp)": 0.5,                # Exit ramp
        r"(?i)(merge|merging)": 0.4,                   # Merge points
        r"(?i)(accident|crash|debris)": 0.9,          # Active incident
        r"(?i)(emergency|ambulance|police)": 0.7,     # Emergency vehicles
        r"(?i)(caution|warning|danger)": 0.7,         # Warning signs
    }
    
    # Location context risk factors
    LOCATION_RISK = {
        "highway": {"base_speed": 120, "base_risk": 0.3},
        "urban": {"base_speed": 50, "base_risk": 0.5},
        "residential": {"base_speed": 30, "base_risk": 0.4},
        "school": {"base_speed": 20, "base_risk": 0.6},
        "parking": {"base_speed": 10, "base_risk": 0.2},
        "roundabout": {"base_speed": 40, "base_risk": 0.5},
    }
    
    def __init__(self, use_neural: bool = True, safety_head: Optional[SafetyHead] = None):
        """
        Args:
            use_neural: Whether to use neural predictions
            safety_head: SafetyHead model for neural predictions
        """
        self.use_neural = use_neural
        self.safety_head = safety_head
        self.detected_hazards = []
        
    def predict(
        self,
        caption: str,
        ocr_text: Optional[str] = None,
        fused_representation: Optional["torch.Tensor"] = None,
        location_context: Optional[str] = None,
        vehicle_count: int = 1,
    ) -> Dict[str, Any]:
        """
        Predict accident risk for a traffic scene.
        
        Args:
            caption: Generated caption of the scene
            ocr_text: OCR-extracted text from scene
            fused_representation: Neural fused representation for SafetyHead
            location_context: Location type (highway, urban, school, etc.)
            vehicle_count: Number of vehicles detected
            
        Returns:
            {
                "safety_score": 0.0-1.0,  # 1.0 = safe, 0.0 = critical risk
                "risk_level": "LOW"|"MEDIUM"|"HIGH"|"CRITICAL",
                "hazard_factors": [
                    {"hazard": "description", "risk_impact": 0.0-1.0}
                ],
                "recommendation": "Action to take",
                "confidence": 0.0-1.0,  # How confident we are in this prediction
                "breakdown": {
                    "rule_based_score": 0.0-1.0,
                    "neural_score": 0.0-1.0,
                    "ocr_score": 0.0-1.0,
                }
            }
        """
        self.detected_hazards = []
        
        # Compute scores from different sources
        rule_based_score = self._compute_rule_based_score(
            caption, location_context, vehicle_count
        )
        ocr_score = self._compute_ocr_score(ocr_text, location_context)
        neural_score = self._compute_neural_score(fused_representation)
        if (
            neural_score is not None
            and not self.detected_hazards
            and rule_based_score >= 0.85
            and ocr_score >= 0.8
        ):
            # Do not let the neural head alone mark a clean scene as risky.
            # This protects demos from overconfident/undertrained checkpoints.
            neural_score = max(neural_score, 0.75)
        
        has_hazards = bool(self.detected_hazards)

        # Weighted ensemble. When explicit hazards are present, prioritize them;
        # neutral OCR/neural scores should not wash out visible crash evidence.
        if neural_score is None:
            weights = {"rule": 0.85, "ocr": 0.15} if has_hazards else {"rule": 0.6, "ocr": 0.4}
            safety_score = (
                rule_based_score * weights["rule"] +
                ocr_score * weights["ocr"]
            )
            confidence = 0.7
        else:
            weights = {"neural": 0.25, "rule": 0.6, "ocr": 0.15} if has_hazards else {"neural": 0.5, "rule": 0.3, "ocr": 0.2}
            safety_score = (
                neural_score * weights["neural"] +
                rule_based_score * weights["rule"] +
                ocr_score * weights["ocr"]
            )
            confidence = 0.85
        
        # Determine risk level
        risk_level = self._safety_to_risk_level(safety_score)
        
        # Generate recommendation
        recommendation = self._generate_recommendation(risk_level, self.detected_hazards)
        
        return {
            "safety_score": float(safety_score),
            "risk_level": risk_level,
            "hazard_factors": self.detected_hazards,
            "recommendation": recommendation,
            "confidence": confidence,
            "breakdown": {
                "rule_based_score": float(rule_based_score),
                "neural_score": float(neural_score) if neural_score is not None else None,
                "ocr_score": float(ocr_score),
            }
        }
    
    def _compute_rule_based_score(
        self,
        caption: str,
        location_context: Optional[str] = None,
        vehicle_count: int = 1,
    ) -> float:
        """
        Compute safety score based on caption hazard keywords.
        
        Returns: safety_score (1.0 = safe, 0.0 = critical risk)
        """
        caption_lower = caption.lower()
        primary_risks = []
        context_risks = []
        
        # Check for hazard keywords in caption
        for keyword, risk_weight in self.HAZARD_KEYWORDS.items():
            if re.search(rf"\b{re.escape(keyword)}\b", caption_lower):
                primary_risks.append(risk_weight)
                self.detected_hazards.append({
                    "hazard": f"Detected: {keyword}",
                    "risk_impact": risk_weight,
                    "source": "caption"
                })
        
        # Vehicle count heuristic
        if vehicle_count > 10:
            primary_risks.append(0.6)
            self.detected_hazards.append({
                "hazard": f"Very high vehicle density ({vehicle_count} vehicles)",
                "risk_impact": 0.6,
                "source": "heuristic"
            })
        elif vehicle_count > 5:
            primary_risks.append(0.4)  # Heavy congestion
            self.detected_hazards.append({
                "hazard": f"High vehicle density ({vehicle_count} vehicles)",
                "risk_impact": 0.4,
                "source": "heuristic"
            })
        
        # Location-based base risk
        location = (location_context or "").lower()
        location_matched = False
        if location:
            for loc_name, risk_data in self.LOCATION_RISK.items():
                if loc_name in location:
                    base_risk = risk_data["base_risk"]
                    contextual_risk = base_risk * 0.5
                    context_risks.append(contextual_risk)
                    location_matched = True
                    if base_risk > 0.4:
                        self.detected_hazards.append({
                            "hazard": f"Location type: {location}",
                            "risk_impact": contextual_risk,
                            "source": "location"
                        })
                    break
        
        if location and not location_matched:
            # Unknown location - default to medium risk
            context_risks.append(0.5)
        
        # Compute safety score. Severe explicit hazards should dominate;
        # location context is only a weak prior and should not dilute crashes.
        if primary_risks:
            max_risk = max(primary_risks)
            avg_risk = sum(primary_risks) / len(primary_risks)
            stacked_risk = avg_risk + min(0.2, 0.05 * (len(primary_risks) - 1))
            context_bump = min(0.05, sum(context_risks) / len(context_risks) * 0.1) if context_risks else 0.0
            combined_risk = min(0.95, max(max_risk, stacked_risk) + context_bump)
            safety_score = 1.0 - combined_risk
        elif context_risks:
            avg_risk = sum(context_risks) / len(context_risks)
            safety_score = 1.0 - avg_risk
        else:
            safety_score = 0.9  # No hazards detected = relatively safe
        
        return max(0.0, min(1.0, safety_score))
    
    def _compute_ocr_score(
        self,
        ocr_text: Optional[str],
        location_context: Optional[str] = None,
    ) -> float:
        """
        Compute safety score based on OCR text patterns.
        
        Returns: safety_score (1.0 = safe, 0.0 = critical risk)
        """
        if not ocr_text:
            return 0.8  # No OCR text = no additional risk signals
        
        ocr_lower = ocr_text.lower()
        ocr_risks = []
        
        # Check OCR patterns
        for pattern, risk_value in self.OCR_PATTERNS.items():
            if re.search(pattern, ocr_lower):
                if callable(risk_value):
                    risk = risk_value(ocr_lower)
                else:
                    risk = risk_value
                
                ocr_risks.append(risk)
                pattern_desc = pattern.replace(r"(?i)", "").strip("()")
                self.detected_hazards.append({
                    "hazard": f"OCR detected: {pattern_desc}",
                    "risk_impact": risk,
                    "source": "ocr"
                })
        
        # Check for speed limit warnings
        speed_match = re.search(r"speed\s+limit\s+(\d+)", ocr_lower)
        if speed_match:
            speed_limit = int(speed_match.group(1))
            if speed_limit < 40:  # Very low speed limit
                ocr_risks.append(0.6)
                self.detected_hazards.append({
                    "hazard": f"Low speed zone ({speed_limit} km/h)",
                    "risk_impact": 0.6,
                    "source": "ocr"
                })
        
        # Compute OCR-based safety score
        if ocr_risks:
            avg_risk = sum(ocr_risks) / len(ocr_risks)
            safety_score = 1.0 - avg_risk
        else:
            safety_score = 0.85  # OCR text present but no specific hazards
        
        return max(0.0, min(1.0, safety_score))
    
    def _compute_neural_score(self, fused_representation: Optional["torch.Tensor"]) -> Optional[float]:
        """
        Compute safety score using the SafetyHead neural model.
        
        Returns: safety_score (1.0 = safe, 0.0 = critical risk) or None if no model
        """
        if torch is None or self.safety_head is None or fused_representation is None:
            return None
        
        with torch.no_grad():
            risk_logits, _ = self.safety_head(fused_representation)
            risk_probs = torch.softmax(risk_logits, dim=-1)[0]

            if len(risk_probs) == 2:
                # Binary head: [SAFE, RISKY]
                risky_probability = float(risk_probs[1].item())
                decision_threshold = getattr(self.safety_head, "decision_threshold", None)
                if decision_threshold is None:
                    safety_score = float(risk_probs[0].item())
                else:
                    threshold = max(0.01, min(0.99, float(decision_threshold)))
                    if risky_probability >= threshold:
                        denominator = max(0.01, 1.0 - threshold)
                        margin = min(1.0, (risky_probability - threshold) / denominator)
                        safety_score = 0.45 - (0.45 * margin)
                    else:
                        margin = min(1.0, (threshold - risky_probability) / threshold)
                        safety_score = 0.75 + (0.25 * margin)
            else:
                # Multi-class head: [LOW, MEDIUM, HIGH, CRITICAL]
                safety_per_class = [1.0, 0.67, 0.33, 0.0]
                safety_score = sum(
                    prob.item() * safety for prob, safety in zip(risk_probs, safety_per_class)
                )

        return float(safety_score)
    
    def _safety_to_risk_level(self, safety_score: float) -> str:
        """Convert safety score (0-1) to risk level."""
        if safety_score >= self.RISK_THRESHOLDS["LOW"][0]:
            return "LOW"
        if safety_score >= self.RISK_THRESHOLDS["MEDIUM"][0]:
            return "MEDIUM"
        if safety_score >= self.RISK_THRESHOLDS["HIGH"][0]:
            return "HIGH"
        return "CRITICAL"
    
    def _generate_recommendation(
        self,
        risk_level: str,
        hazards: List[Dict[str, Any]]
    ) -> str:
        """Generate actionable safety recommendation."""
        if risk_level == "CRITICAL":
            return "🚨 CRITICAL: Stop immediately and assess the situation. Consider pulling over or exiting the area."
        elif risk_level == "HIGH":
            return "⚠️ HIGH RISK: Slow down, increase distance from other vehicles, and be prepared to stop."
        elif risk_level == "MEDIUM":
            return "⚡ MEDIUM RISK: Reduce speed, increase following distance, and stay alert."
        else:  # LOW
            return "✅ LOW RISK: Continue with normal caution. Scene appears safe."
    
    @staticmethod
    def format_report(prediction: Dict[str, Any]) -> str:
        """Format prediction as human-readable report."""
        report = f"""
╔═══════════════════════════════════════════╗
║      ACCIDENT RISK PREDICTION REPORT      ║
╚═══════════════════════════════════════════╝

Safety Score:      {prediction['safety_score']:.2f} / 1.0
Risk Level:        {prediction['risk_level']}
Confidence:        {prediction['confidence']:.1%}
"""
        caption_used = str(prediction.get("caption_used", "") or "").strip()
        ocr_text_used = str(prediction.get("ocr_text_used", "") or "").strip()
        location_used = str(prediction.get("location_context_used", "") or "").strip()
        vehicle_count_used = prediction.get("vehicle_count_used")
        decision_threshold = prediction.get("safety_decision_threshold")

        if caption_used:
            report += f"""

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Scene Evidence:
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Caption used:      {caption_used}
"""
            if ocr_text_used:
                report += f"OCR used:          {ocr_text_used}\n"
            if location_used:
                report += f"Location context:  {location_used}\n"
            if vehicle_count_used is not None:
                report += f"Vehicle count:     {vehicle_count_used}\n"
            if decision_threshold is not None:
                report += f"Risky threshold:   {float(decision_threshold):.3f}\n"

        report += """

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Detected Hazards:
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
"""
        if prediction['hazard_factors']:
            for hazard in prediction['hazard_factors']:
                report += f"  • {hazard['hazard']} (impact: {hazard['risk_impact']:.2f})\n"
        else:
            report += "  • No significant hazards detected\n"
        
        report += f"""
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Recommendation:
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
{prediction['recommendation']}

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Score Breakdown:
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  Rule-based:  {prediction['breakdown']['rule_based_score']:.2f}
  Neural:      {prediction['breakdown']['neural_score'] if prediction['breakdown']['neural_score'] is not None else 'N/A'}
  OCR-based:   {prediction['breakdown']['ocr_score']:.2f}
"""
        return report
