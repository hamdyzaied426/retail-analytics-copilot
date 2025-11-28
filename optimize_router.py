import argparse
from typing import List

import dspy
from dspy.teleprompt import MIPROv2

from agent.dspy_signatures import (
    configure_dspy,
    RouterModule,
    get_router_training_examples,
)


def router_metric(example, pred, trace=None) -> float:
    gold_route = getattr(example, "route", None)
    pred_route = getattr(pred, "route", None)
    return float(gold_route == pred_route)


def evaluate_router(router: RouterModule, examples: List[dspy.Example]) -> float:
    if not examples:
        return 0.0

    correct = 0
    total = 0

    for ex in examples:
        total += 1
        prediction = router(
            question=ex.question,
            format_hint=ex.format_hint,
        )
        if getattr(prediction, "route", None) == ex.route:
            correct += 1

    return correct / total if total > 0 else 0.0


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Optimize RouterModule with DSPy MIPROv2 and show before/after accuracy.",
    )
    parser.add_argument(
        "--model",
        default="phi3.5:3.8b-mini-instruct-q4_K_M",
        help="Ollama model name (نفس اللي بتستخدمه في run_agent_hybrid.py).",
    )
    args = parser.parse_args()

    # 1) Configure DSPy LM
    configure_dspy(model_name=args.model)

    trainset = get_router_training_examples()
    print(f"[Router Optimizer] Loaded {len(trainset)} router training examples.")

    # 3) Baseline router before optimization
    base_router = RouterModule()
    baseline_acc = evaluate_router(base_router, trainset)
    print(f"[Router Optimizer] Baseline accuracy: {baseline_acc:.2f}")

    teleprompter = MIPROv2(
        metric=router_metric,
        auto="light",  
    )

    print("[Router Optimizer] Running MIPROv2 optimization...")
    optimized_router = teleprompter.compile(
        base_router,
        trainset=trainset,
        max_bootstrapped_demos=3,
        max_labeled_demos=4,
    )

    # 5) Accuracy بعد optimization
    optimized_acc = evaluate_router(optimized_router, trainset)
    print(f"[Router Optimizer] Optimized accuracy: {optimized_acc:.2f}")

    # save_path = "router_mipro_optimized.json"
    # optimized_router.save(save_path)
    # print(f"[Router Optimizer] Saved optimized router to {save_path}")


if __name__ == "__main__":
    main()
