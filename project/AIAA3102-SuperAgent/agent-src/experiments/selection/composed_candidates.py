"""Generate and execute single-change configurations for paired text."""

from dataclasses import asdict, dataclass

import numpy as np

from paired_text import pair_estimator, similar_wording


PREFIX = "pair_config__"
RANGES = {"style_weight": (0.25, 2.0), "regularization": (0.125, 4.0), "group_weight": (1.0, 2.0)}
WORDING_GROUPS = {"similar_wording", "different_wording"}


@dataclass(frozen=True)
class PairChange:
    operation: str
    value: float
    group: str | None = None

    def __post_init__(self):
        bounds = RANGES.get(self.operation)
        if bounds is None or not bounds[0] <= self.value <= bounds[1] or self.value == 1:
            raise ValueError(f"Invalid candidate parameter: {self.operation}={self.value}")
        if self.operation == "group_weight":
            if self.group not in WORDING_GROUPS:
                raise ValueError(f"Unknown paired-text group: {self.group}")
        elif self.group is not None:
            raise ValueError("Only group_weight can specify a training group")

    @property
    def action(self):
        group = f"__{self.group}" if self.group is not None else ""
        return f"{PREFIX}{self.operation}__{self.value:g}{group}"

    @classmethod
    def from_action(cls, action):
        if not action.startswith(PREFIX):
            raise ValueError(f"Unknown configuration action: {action}")
        parts = action[len(PREFIX):].split("__")
        if len(parts) not in (2, 3):
            raise ValueError(f"Malformed configuration action: {action}")
        operation, value, *group = parts
        return cls(operation, float(value), group[0] if group else None)


def propose_pair_changes(summary, attempted, *, frozen=None, fixed_order=False):
    slices = {name: stats for name, stats in summary["slices"].items() if name in WORDING_GROUPS}
    if not slices or summary["correct"] == summary["rows"]:
        return {}

    most_errors = max(slices, key=lambda name: slices[name]["rows"] - slices[name]["correct"])
    hardest = min(slices, key=lambda name: slices[name]["correct"] / slices[name]["rows"])
    error_rate = 1 - slices[hardest]["correct"] / slices[hardest]["rows"]
    overall_rate = 1 - summary["correct"] / summary["rows"]
    weight = round(min(2.0, max(1.1, error_rate / overall_rate)), 2)

    style = (PairChange("style_weight", 0.5), most_errors,
             "Halve the style feature weight to test whether relying more on lexical differences helps.")
    regularization = (PairChange("regularization", 0.5), most_errors,
                      "Set logistic C to 0.5 to test whether a stronger penalty improves generalization.")
    reweight = (PairChange("group_weight", weight, hardest), hardest,
                f"Multiply fitting-row weights in {hardest} by {weight:g} to test whether it improves the weak group.")
    ordered = (style, regularization, reweight)
    if not fixed_order and hardest != most_errors:
        ordered = (reweight, style, regularization)

    proposals = {}
    for change, target, hypothesis in ordered:
        if change.operation in attempted:
            continue
        action = change.action
        configuration = {"base": "pair_hybrid", **asdict(change)}
        if frozen is not None:
            action, original = frozen[change.operation]
            configuration = original["configuration"]
            target = original["target_slice"]
            hypothesis = original["hypothesis"]
        stats = slices[target]
        evidence = {
            "trial": summary["action"], "group": target, "rows": stats["rows"],
            "correct": stats["correct"], "errors": stats["rows"] - stats["correct"],
        }
        description = (
            f"{summary['action']} got {stats['correct']}/{stats['rows']} correct in {target}. {hypothesis}"
        )
        proposals[action] = {
            "configuration": configuration,
            "target_slice": target, "evidence": evidence, "hypothesis": hypothesis, "description": description,
        }
    return proposals


def fit_pair_change(action, x, y, seed):
    change = PairChange.from_action(action)
    model = pair_estimator("pair_hybrid", seed)
    if change.operation == "style_weight":
        model.set_params(featureunion__transformer_weights={"style": change.value})
    elif change.operation == "regularization":
        model.set_params(logisticregression__C=change.value)
    else:
        near = similar_wording(x)
        group = near if change.group == "similar_wording" else ~near
        weights = np.where(group, change.value, 1.0)
        return model.fit(x, y, logisticregression__sample_weight=weights)
    return model.fit(x, y)
