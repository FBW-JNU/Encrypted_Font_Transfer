#!/usr/bin/env python3
"""Evaluate Gamma, ordered combined attacks, and decision-based HopSkipJump."""

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evaluation.common import evaluate_runs, load_config
from evaluation.methods import extract_ber
from evaluation.runner import evaluate_ber


class QueryBudgetExceeded(RuntimeError):
    pass


def hopskipjump(method, clean, config, sample, condition):
    hsj_cfg = config.get("hopskipjump", {})
    budget = int(hsj_cfg.get("max_queries", 156))
    if budget != 156:
        raise ValueError("this protocol requires exactly 156 total decision queries")
    ber_threshold = float(hsj_cfg.get("ber_threshold", 0.10))
    clip_values = tuple(float(v) for v in hsj_cfg.get("clip_values", (-1.0, 1.0)))

    before = extract_ber(method, clean)
    total_bits = int(before.get("total_bits", 128))
    min_error_bits = int(math.ceil(ber_threshold * total_bits))

    import torch

    original = clean.detach().cpu().numpy().astype(np.float32)
    if original.ndim == 3:
        original = original[None, ...]

    count = 0
    best_rejected = None
    best_rejected_l2 = float("inf")

    def decision(batch):
        """Binary oracle for HopSkipJump:
        - class 0 ([1.0, 0.0]): rejected (BER >= ber_threshold, e.g., >= 10%, >= 13/128 bits)
        - class 1 ([0.0, 1.0]): accepted (BER < ber_threshold)
        """
        nonlocal count, best_rejected, best_rejected_l2
        batch = np.asarray(batch, dtype=np.float32)
        if batch.ndim == 3:
            batch = batch[None, ...]
        values = []
        for image in batch:
            if count >= budget:
                raise QueryBudgetExceeded(f"{budget}-query budget exhausted at {count}")
            img_tensor = torch.from_numpy(image).unsqueeze(0).to(clean.device)
            accepted = bool(method.verify(img_tensor, ber_threshold=ber_threshold))
            count += 1
            if not accepted:
                dist = float(np.linalg.norm(image - original[0]))
                if dist < best_rejected_l2:
                    best_rejected_l2 = dist
                    best_rejected = image[None, ...].copy()
            values.append([0.0, 1.0] if accepted else [1.0, 0.0])
        return np.asarray(values, dtype=np.float32)

    try:
        initial_decision = int(decision(original).argmax(1)[0])
    except (NotImplementedError, AttributeError) as exc:
        return {
            "status": "N/A",
            "reason": f"binary verifier unavailable: {exc}",
            "ber_before": before["ber"],
            "ber_after": None,
            "queries": count,
            "ber_threshold": ber_threshold,
            "min_error_bits_for_rejection": min_error_bits,
        }

    # If the clean image already has BER >= 10% (rejected), do not perturb it back to accepted.
    if initial_decision == 0:
        return {
            "status": "ok",
            "ber": before["ber"],
            "error_bits": before["error_bits"],
            "total_bits": total_bits,
            "ber_before": before["ber"],
            "ber_after": before["ber"],
            "queries": count,
            "ber_threshold": ber_threshold,
            "min_error_bits_for_rejection": min_error_bits,
            "decision_before": 0,
            "decision_after": 0,
            "decision_changed": False,
            "already_rejected": True,
            "budget_exhausted": False,
            "l2": 0.0,
            "linf": 0.0,
        }

    try:
        from art.attacks.evasion import HopSkipJump
        from art.estimators.classification import BlackBoxClassifier
    except ImportError:
        return {
            "status": "N/A",
            "reason": "adversarial-robustness-toolbox is not installed",
            "ber_before": before["ber"],
            "ber_after": None,
            "queries": count,
            "ber_threshold": ber_threshold,
            "min_error_bits_for_rejection": min_error_bits,
        }

    estimator = BlackBoxClassifier(
        predict_fn=decision,
        input_shape=tuple(original.shape[1:]),
        nb_classes=2,
        clip_values=clip_values,
    )
    attack = HopSkipJump(
        classifier=estimator,
        targeted=False,
        max_iter=int(hsj_cfg.get("max_iter", 10)),
        max_eval=budget,
        init_eval=int(hsj_cfg.get("init_eval", 10)),
        verbose=False,
    )

    budget_exhausted = False
    try:
        candidate = attack.generate(x=original, y=np.eye(2, dtype=np.float32)[[initial_decision]])
    except QueryBudgetExceeded:
        budget_exhausted = True
        candidate = best_rejected if best_rejected is not None else original
    except Exception as exc:
        return {
            "status": "failed",
            "reason": f"{type(exc).__name__}: {exc}",
            "ber_before": before["ber"],
            "ber_after": None,
            "queries": count,
            "ber_threshold": ber_threshold,
            "min_error_bits_for_rejection": min_error_bits,
            "decision_before": initial_decision,
        }

    attacked = torch.from_numpy(candidate).to(clean.device)
    after = extract_ber(method, attacked)
    final_decision = 0 if float(after["ber"]) >= ber_threshold else 1
    delta = candidate - original
    return {
        "status": "ok",
        "ber": after["ber"],
        "error_bits": after["error_bits"],
        "total_bits": total_bits,
        "ber_before": before["ber"],
        "ber_after": after["ber"],
        "queries": count,
        "ber_threshold": ber_threshold,
        "min_error_bits_for_rejection": min_error_bits,
        "decision_before": initial_decision,
        "decision_after": final_decision,
        "decision_changed": initial_decision != final_decision,
        "already_rejected": False,
        "budget_exhausted": budget_exhausted,
        "l2": float(np.linalg.norm(delta)),
        "linf": float(np.max(np.abs(delta))),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    config = load_config(args.config)
    hsj_cfg = config.get("hopskipjump", {})
    ber_threshold = float(hsj_cfg.get("ber_threshold", 0.10))
    config["hopskipjump_decision_rule"] = {
        "rule": "rejected iff BER >= ber_threshold (attack-only auxiliary oracle)",
        "ber_threshold": ber_threshold,
        "min_error_bits_for_128bit_rejection": int(math.ceil(ber_threshold * 128)),
        "max_queries": int(hsj_cfg.get("max_queries", 156)),
    }
    configured_attacks = config.get("training_attacks")
    if config.get("training_config"):
        training = json.loads(Path(config["training_config"]).read_text(encoding="utf-8"))
        configured_attacks = training.get("attacks", training.get("noise_layers"))
    if isinstance(configured_attacks, (list, tuple)):
        listed = {str(value).lower() for value in configured_attacks}
        config["training_attack_exposure"] = {
            name: ("listed" if name in listed else "not_listed; unseen_status_unverified")
            for name in ("gamma", "jpeg", "resize", "rotation", "hopskipjump")
        }
    else:
        config["training_attack_exposure"] = "not_verifiable"
    conditions = [("clean", None), ("gamma", 1.4), ("combined", None), ("hopskipjump", None)]
    evaluate_runs(config, lambda run: evaluate_ber(run, conditions, hsj=hopskipjump))


if __name__ == "__main__":
    main()