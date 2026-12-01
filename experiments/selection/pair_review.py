"""Nominate a wording-specific candidate using only training feedback."""

from composed_candidates import WORDING_GROUPS


PREFIX = "pair_review__"


def slice_moves(reference_correct, candidate_correct, slices):
    corrected = candidate_correct & ~reference_correct
    introduced = reference_correct & ~candidate_correct
    details = {}
    for group, mask in slices.items():
        rows = int(mask.sum())
        if group in WORDING_GROUPS and rows:
            gained, lost = int((mask & corrected).sum()), int((mask & introduced).sum())
            details[group] = dict(rows=rows, corrected=gained, introduced=lost, net=gained-lost)
    return details


def nominate_review(feedback):
    opportunities = [
        dict(source_candidate=source, target_slice=group, **counts)
        for source, slices in feedback.items() for group, counts in slices.items()
        if counts["net"] > 0
    ]
    if not opportunities:
        return None
    best = max(opportunities, key=lambda item: (item["net"], item["rows"]))
    best["candidate"] = f"{PREFIX}{best['target_slice']}__{best['source_candidate']}"
    return best


def decode_review_action(name):
    if not name.startswith(PREFIX):
        raise ValueError(f"Invalid paired-text subgroup candidate: {name}")
    group, _, source = name[len(PREFIX):].partition("__")
    if group not in WORDING_GROUPS or not source or source == "pair_hybrid" or source.startswith(PREFIX):
        raise ValueError(f"Invalid paired-text subgroup candidate: {name}")
    return group, source
