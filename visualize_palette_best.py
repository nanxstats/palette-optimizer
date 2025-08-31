import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np

from palette_optimizer import calculate_total_lab_distance, hex_to_lab, optimize_palette
from palette_optimizer_best import optimize_palette_best, optimize_palette_hybrid


def plot_palette_with_stats(colors, title, ax, stats=None, show_distances=True):
    """Plot a color palette with optional distance labels and statistics."""
    n = len(colors)

    # Create color blocks
    for i, color in enumerate(colors):
        rect = patches.Rectangle(
            (i, 0), 1, 1, facecolor=color, edgecolor="black", linewidth=1
        )
        ax.add_patch(rect)

    # Add distance labels between colors
    if show_distances and n > 1:
        for i in range(n - 1):
            lab1 = hex_to_lab(colors[i])
            lab2 = hex_to_lab(colors[i + 1])
            dist = np.sqrt(sum((a - b) ** 2 for a, b in zip(lab1, lab2)))

            # Position text between color blocks
            ax.text(
                i + 0.5,
                -0.25,
                f"{dist:.0f}",
                ha="center",
                va="top",
                fontsize=7,
                rotation=45,
            )

    ax.set_xlim(0, n)
    ax.set_ylim(-0.5, 1)
    ax.set_aspect("equal")
    ax.set_title(title, fontsize=11, fontweight="bold")
    ax.axis("off")

    # Add statistics if provided
    total_dist = calculate_total_lab_distance(colors)
    if stats:
        stats_text = f"Distance: {total_dist:.1f}"
        if "mean_distance" in stats:
            stats_text += (
                f" (μ={stats['mean_distance']:.1f}, σ={stats['std_distance']:.1f})"
            )
        if "n_runs" in stats:
            stats_text += f" [{stats['n_runs']} runs]"
    else:
        stats_text = f"Total distance: {total_dist:.1f}"

    ax.text(
        n / 2,
        -0.55,
        stats_text,
        ha="center",
        va="top",
        fontsize=9,
        fontweight="bold",
    )


def visualize_all_methods(colors_dict, first_color, n_runs=1000):
    """Create comprehensive visualization comparing all optimization methods."""
    colors_list = list(colors_dict.values())
    color_names = list(colors_dict.keys())

    print("Running optimizations...")

    # Get single-run results
    greedy_single = optimize_palette(colors_list, first_color, method="greedy")
    sa_single = optimize_palette(colors_list, first_color, method="simulated_annealing")

    # Get best-of-N results
    results_best = optimize_palette_best(
        colors_list,
        first_color,
        n_runs=n_runs,
        methods=["greedy_random", "simulated_annealing"],
    )

    # Get hybrid results
    results_hybrid = optimize_palette_hybrid(
        colors_list, first_color, n_greedy=20, n_sa_per_greedy=5, sa_iterations=5000
    )

    # Create figure with subplots
    fig, axes = plt.subplots(6, 1, figsize=(16, 12))
    fig.suptitle(
        f"Color Palette Optimization Comparison (n={n_runs} runs)",
        fontsize=16,
        fontweight="bold",
    )

    # Original palette
    plot_palette_with_stats(colors_list, "Original Palette", axes[0])

    # Single-run greedy
    plot_palette_with_stats(greedy_single, "Greedy Algorithm (Single Run)", axes[1])

    # Single-run SA
    plot_palette_with_stats(sa_single, "Simulated Annealing (Single Run)", axes[2])

    # Best-of-N greedy
    plot_palette_with_stats(
        results_best["greedy_random"]["best_path"],
        f"Best Greedy (from {n_runs} runs)",
        axes[3],
        stats={
            "mean_distance": results_best["greedy_random"]["mean_distance"],
            "std_distance": results_best["greedy_random"]["std_distance"],
            "n_runs": n_runs,
        },
    )

    # Best-of-N SA
    plot_palette_with_stats(
        results_best["simulated_annealing"]["best_path"],
        f"Best Simulated Annealing (from {n_runs} runs)",
        axes[4],
        stats={
            "mean_distance": results_best["simulated_annealing"]["mean_distance"],
            "std_distance": results_best["simulated_annealing"]["std_distance"],
            "n_runs": n_runs,
        },
    )

    # Hybrid
    plot_palette_with_stats(
        results_hybrid["best_path"],
        f"Hybrid Method (20 greedy × 5 SA refinements)",
        axes[5],
        stats={
            "mean_distance": results_hybrid["mean_distance"],
            "std_distance": results_hybrid["std_distance"],
            "n_unique": results_hybrid["n_unique_solutions"],
        },
    )

    plt.tight_layout()
    plt.savefig("palette_comparison_all_methods.png", dpi=150, bbox_inches="tight")
    plt.show()

    # Print detailed comparison
    print("\n" + "=" * 60)
    print("DETAILED COMPARISON")
    print("=" * 60)

    original_dist = calculate_total_lab_distance(colors_list)

    methods_data = [
        ("Original", colors_list, original_dist, None),
        (
            "Greedy (single)",
            greedy_single,
            calculate_total_lab_distance(greedy_single),
            None,
        ),
        ("SA (single)", sa_single, calculate_total_lab_distance(sa_single), None),
        (
            "Greedy (best)",
            results_best["greedy_random"]["best_path"],
            results_best["greedy_random"]["best_distance"],
            results_best["greedy_random"],
        ),
        (
            "SA (best)",
            results_best["simulated_annealing"]["best_path"],
            results_best["simulated_annealing"]["best_distance"],
            results_best["simulated_annealing"],
        ),
        (
            "Hybrid",
            results_hybrid["best_path"],
            results_hybrid["best_distance"],
            results_hybrid,
        ),
    ]

    for name, palette, dist, stats in methods_data:
        improvement = (dist / original_dist - 1) * 100 if name != "Original" else 0
        print(f"\n{name:20s}: {dist:7.2f} ", end="")
        if improvement != 0:
            print(f"({improvement:+.1f}%)", end="")
        if stats and "mean_distance" in stats:
            print(
                f"  [μ={stats['mean_distance']:.1f}, σ={stats['std_distance']:.1f}]",
                end="",
            )
        print()

    # Find overall best
    best_method_idx = max(range(1, len(methods_data)), key=lambda i: methods_data[i][2])
    best_name, best_palette, best_dist, _ = methods_data[best_method_idx]

    print(f"\n{'=' * 60}")
    print(f"BEST METHOD: {best_name}")
    print(
        f"Distance: {best_dist:.2f} ({(best_dist / original_dist - 1) * 100:.1f}% improvement)"
    )
    print(f"{'=' * 60}")

    # Print best palette order
    print("\nBest palette sequence:")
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


def plot_distribution_comparison(colors_dict, first_color, n_runs=1000):
    """Plot distribution of results from multiple runs."""
    colors_list = list(colors_dict.values())

    print("Collecting distribution data...")

    # Get distribution data
    results = optimize_palette_best(
        colors_list,
        first_color,
        n_runs=n_runs,
        methods=["greedy_random", "simulated_annealing"],
    )

    # Create figure
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle(
        f"Distance Distribution from {n_runs} Runs", fontsize=14, fontweight="bold"
    )

    # Plot greedy distribution
    ax = axes[0]
    greedy_dists = results["greedy_random"]["all_distances"]
    ax.hist(greedy_dists, bins=30, alpha=0.7, color="blue", edgecolor="black")
    ax.axvline(
        results["greedy_random"]["best_distance"],
        color="red",
        linestyle="--",
        linewidth=2,
        label="Best",
    )
    ax.axvline(
        results["greedy_random"]["mean_distance"],
        color="green",
        linestyle="--",
        linewidth=2,
        label="Mean",
    )
    ax.set_xlabel("Total Distance")
    ax.set_ylabel("Frequency")
    ax.set_title("Greedy Algorithm")
    ax.legend()
    ax.grid(alpha=0.3)

    # Plot SA distribution
    ax = axes[1]
    sa_dists = results["simulated_annealing"]["all_distances"]
    ax.hist(sa_dists, bins=30, alpha=0.7, color="orange", edgecolor="black")
    ax.axvline(
        results["simulated_annealing"]["best_distance"],
        color="red",
        linestyle="--",
        linewidth=2,
        label="Best",
    )
    ax.axvline(
        results["simulated_annealing"]["mean_distance"],
        color="green",
        linestyle="--",
        linewidth=2,
        label="Mean",
    )
    ax.set_xlabel("Total Distance")
    ax.set_ylabel("Frequency")
    ax.set_title("Simulated Annealing")
    ax.legend()
    ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig("palette_distribution.png", dpi=150, bbox_inches="tight")
    plt.show()

    # Print statistics
    print(
        f"\nGreedy: μ={results['greedy_random']['mean_distance']:.1f}, "
        f"σ={results['greedy_random']['std_distance']:.1f}, "
        f"range=[{results['greedy_random']['min_distance']:.1f}, "
        f"{results['greedy_random']['max_distance']:.1f}]"
    )

    print(
        f"SA:     μ={results['simulated_annealing']['mean_distance']:.1f}, "
        f"σ={results['simulated_annealing']['std_distance']:.1f}, "
        f"range=[{results['simulated_annealing']['min_distance']:.1f}, "
        f"{results['simulated_annealing']['max_distance']:.1f}]"
    )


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

    first_color = "#006edb"  # blue

    # Create comprehensive comparison
    visualize_all_methods(github_colors, first_color, n_runs=1000)

    # Create distribution plots
    plot_distribution_comparison(github_colors, first_color, n_runs=1000)
