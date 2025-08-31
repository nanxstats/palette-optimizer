import multiprocessing as mp
from functools import partial
from typing import Dict, List, Tuple

import numpy as np
from scipy.spatial.distance import cdist
from tqdm.auto import tqdm

from palette_optimizer import (
    calculate_lab_distance_matrix,
    calculate_total_lab_distance,
    greedy_maximize_distances,
    hex_to_lab,
    simulated_annealing_maximize,
)


def run_single_optimization(args):
    """Single optimization run for parallel processing."""
    distance_matrix, start_idx, method, seed = args
    np.random.seed(seed)

    if method == "greedy_random":
        # Greedy with randomized tie-breaking
        n = len(distance_matrix)
        visited = [False] * n
        path = [start_idx]
        visited[start_idx] = True
        current = start_idx

        for _ in range(n - 1):
            # Find all unvisited nodes with maximum distance (within epsilon)
            distances = [
                (j, distance_matrix[current][j]) for j in range(n) if not visited[j]
            ]
            if distances:
                max_dist = max(d[1] for d in distances)
                candidates = [j for j, d in distances if abs(d - max_dist) < 1e-6]
                next_idx = np.random.choice(candidates)
                path.append(next_idx)
                visited[next_idx] = True
                current = next_idx

        return path

    elif method == "simulated_annealing":
        # Different random initialization for each run
        return simulated_annealing_maximize(
            distance_matrix, start_idx, iterations=10000, initial_temp=100.0
        )


def optimize_palette_best(
    colors: List[str],
    first_color: str,
    n_runs: int = 1000,
    n_jobs: int = -1,
    methods: List[str] = ["greedy_random", "simulated_annealing"],
) -> Dict[str, Dict]:
    """
    Find the best palette arrangement over multiple runs.

    Args:
        colors: List of hex color strings
        first_color: The hex color that must be first
        n_runs: Number of optimization runs per method
        n_jobs: Number of parallel jobs (-1 for all CPUs)
        methods: List of optimization methods to try

    Returns:
        Dictionary with best results for each method
    """
    if first_color not in colors:
        raise ValueError(f"First color {first_color} not found in color list")

    # Calculate distance matrix once
    distance_matrix = calculate_lab_distance_matrix(colors)
    start_idx = colors.index(first_color)

    if n_jobs == -1:
        n_jobs = mp.cpu_count()

    results = {}

    for method in methods:
        print(f"\nRunning {method} optimization ({n_runs} iterations)...")

        # Prepare arguments for parallel processing
        args_list = [
            (distance_matrix, start_idx, method, seed) for seed in range(n_runs)
        ]

        # Run optimizations in parallel with progress bar
        with mp.Pool(n_jobs) as pool:
            paths = list(
                tqdm(
                    pool.imap(run_single_optimization, args_list),
                    total=n_runs,
                    desc=f"{method}",
                )
            )

        # Calculate distances for all paths
        distances = []
        for path in paths:
            dist = sum(
                distance_matrix[path[i]][path[i + 1]] for i in range(len(path) - 1)
            )
            distances.append(dist)

        # Find best result
        best_idx = np.argmax(distances)
        best_path = paths[best_idx]
        best_distance = distances[best_idx]

        # Calculate statistics
        results[method] = {
            "best_path": [colors[i] for i in best_path],
            "best_distance": best_distance,
            "best_indices": best_path,
            "all_distances": distances,
            "mean_distance": np.mean(distances),
            "std_distance": np.std(distances),
            "min_distance": np.min(distances),
            "max_distance": np.max(distances),
            "improvement_over_worst": (best_distance / np.min(distances) - 1) * 100,
        }

    return results


def refine_with_sa_global(args):
    """Refine a greedy solution using SA (global function for multiprocessing)."""
    initial_path, distance_matrix, sa_iterations, seed = args
    np.random.seed(seed)
    n = len(distance_matrix)

    current_path = initial_path.copy()
    current_dist = sum(
        distance_matrix[current_path[i]][current_path[i + 1]]
        for i in range(len(current_path) - 1)
    )
    best_path = current_path.copy()
    best_dist = current_dist

    temp = 50.0  # Lower initial temp since we start from good solution

    for iteration in range(sa_iterations):
        new_path = current_path.copy()
        if n > 2:
            i, j = np.random.choice(range(1, n), 2, replace=False)
            new_path[i], new_path[j] = new_path[j], new_path[i]

        new_dist = sum(
            distance_matrix[new_path[i]][new_path[i + 1]]
            for i in range(len(new_path) - 1)
        )

        delta = new_dist - current_dist
        if delta > 0 or np.random.random() < np.exp(delta / temp):
            current_path = new_path
            current_dist = new_dist

            if current_dist > best_dist:
                best_path = current_path.copy()
                best_dist = current_dist

        temp *= 0.995

    return best_path, best_dist


def optimize_palette_hybrid(
    colors: List[str],
    first_color: str,
    n_greedy: int = 20,
    n_sa_per_greedy: int = 5,
    sa_iterations: int = 5000,
    n_jobs: int = -1,
) -> Dict:
    """
    Hybrid approach: Use multiple greedy solutions as starting points for SA.

    This approach leverages the fact that greedy often finds good local optima,
    and SA can refine these further.
    """
    if first_color not in colors:
        raise ValueError(f"First color {first_color} not found in color list")

    distance_matrix = calculate_lab_distance_matrix(colors)
    start_idx = colors.index(first_color)

    if n_jobs == -1:
        n_jobs = mp.cpu_count()

    print(
        f"Hybrid optimization: {n_greedy} greedy starts × {n_sa_per_greedy} SA refinements"
    )

    # Step 1: Generate diverse greedy solutions
    print("Step 1: Generating greedy solutions...")
    greedy_args = [
        (distance_matrix, start_idx, "greedy_random", seed) for seed in range(n_greedy)
    ]

    with mp.Pool(n_jobs) as pool:
        greedy_paths = list(
            tqdm(
                pool.imap(run_single_optimization, greedy_args),
                total=n_greedy,
                desc="Greedy initialization",
            )
        )

    # Step 2: Refine each greedy solution with SA
    print("Step 2: Refining with simulated annealing...")

    # Prepare SA refinement args
    sa_args = []
    for greedy_path in greedy_paths:
        for sa_run in range(n_sa_per_greedy):
            sa_args.append(
                (
                    greedy_path,
                    distance_matrix,
                    sa_iterations,
                    n_greedy * sa_run + len(sa_args),
                )
            )

    with mp.Pool(n_jobs) as pool:
        sa_results = list(
            tqdm(
                pool.imap(refine_with_sa_global, sa_args),
                total=len(sa_args),
                desc="SA refinement",
            )
        )

    # Find best overall result
    best_path, best_distance = max(sa_results, key=lambda x: x[1])
    all_distances = [d for _, d in sa_results]

    return {
        "best_path": [colors[i] for i in best_path],
        "best_distance": best_distance,
        "best_indices": best_path,
        "all_distances": all_distances,
        "mean_distance": np.mean(all_distances),
        "std_distance": np.std(all_distances),
        "min_distance": np.min(all_distances),
        "max_distance": np.max(all_distances),
        "n_unique_solutions": len(set(tuple(p) for p, _ in sa_results)),
    }


def print_results_summary(results: Dict, original_distance: float):
    """Print a nice summary of optimization results."""
    print("\n" + "=" * 60)
    print("OPTIMIZATION RESULTS SUMMARY")
    print("=" * 60)

    for method, data in results.items():
        print(f"\n{method.upper()}:")
        print(f"  Best distance: {data['best_distance']:.2f}")
        print(
            f"  Mean distance: {data['mean_distance']:.2f} ± {data['std_distance']:.2f}"
        )
        print(f"  Range: [{data['min_distance']:.2f}, {data['max_distance']:.2f}]")
        print(
            f"  Improvement over original: {(data['best_distance'] / original_distance - 1) * 100:.1f}%"
        )

        if "n_unique_solutions" in data:
            print(f"  Unique solutions found: {data['n_unique_solutions']}")

    # Find overall best
    best_method = max(results.keys(), key=lambda m: results[m]["best_distance"])
    print(f"\n{'=' * 60}")
    print(f"BEST METHOD: {best_method.upper()}")
    print(f"Best distance: {results[best_method]['best_distance']:.2f}")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    # GitHub Primer colors
    github_colors = {
        "auburn": "#9d615c",
        "blue": "#006edb",
        "brown": "#856d4c",
        "coral": "#d43511",
        "gray": "#808fa3",
        "green": "#30a147",
        "lemon": "#866e04",
        "lime": "#527a29",
        "olive": "#64762d",
        "orange": "#eb670f",
        "pine": "#167e53",
        "pink": "#ce2c85",
        "plum": "#a830e8",
        "purple": "#894ceb",
        "red": "#df0c24",
        "teal": "#179b9b",
        "yellow": "#b88700",
    }

    colors_list = list(github_colors.values())
    color_names = list(github_colors.keys())
    first_color = "#006edb"  # blue

    # Calculate original distance
    original_distance = calculate_total_lab_distance(colors_list)
    print(f"Original palette distance: {original_distance:.2f}")

    # Method 1: Multiple runs of each algorithm
    print("\n" + "=" * 60)
    print("METHOD 1: Best of 1000 runs for each algorithm")
    print("=" * 60)

    results_multiple = optimize_palette_best(
        colors_list,
        first_color,
        n_runs=1000,
        methods=["greedy_random", "simulated_annealing"],
    )

    print_results_summary(results_multiple, original_distance)

    # Method 2: Hybrid approach
    print("\n" + "=" * 60)
    print("METHOD 2: Hybrid (Greedy + SA refinement)")
    print("=" * 60)

    results_hybrid = optimize_palette_hybrid(
        colors_list, first_color, n_greedy=20, n_sa_per_greedy=5, sa_iterations=5000
    )

    print("\nHYBRID METHOD:")
    print(f"  Best distance: {results_hybrid['best_distance']:.2f}")
    print(
        f"  Mean distance: {results_hybrid['mean_distance']:.2f} ± {results_hybrid['std_distance']:.2f}"
    )
    print(
        f"  Improvement over original: {(results_hybrid['best_distance'] / original_distance - 1) * 100:.1f}%"
    )
    print(f"  Unique solutions found: {results_hybrid['n_unique_solutions']}")

    # Print best palette
    all_results = {**results_multiple, "hybrid": results_hybrid}
    best_method = max(all_results.keys(), key=lambda m: all_results[m]["best_distance"])
    best_palette = all_results[best_method]["best_path"]

    print(f"\n{'=' * 60}")
    print(f"BEST PALETTE ({best_method.upper()}):")
    print(f"Distance: {all_results[best_method]['best_distance']:.2f}")
    print(f"{'=' * 60}")

    for i, color in enumerate(best_palette):
        name = color_names[colors_list.index(color)]
        if i < len(best_palette) - 1:
            next_color = best_palette[i + 1]
            lab1 = hex_to_lab(color)
            lab2 = hex_to_lab(next_color)
            dist = np.sqrt(sum((a - b) ** 2 for a, b in zip(lab1, lab2)))
            print(f"{i + 1:2d}. {name:10s} {color}  → {dist:6.2f}")
        else:
            print(f"{i + 1:2d}. {name:10s} {color}")

    print(
        f"\nTotal improvement: {(all_results[best_method]['best_distance'] / original_distance - 1) * 100:.1f}%"
    )
