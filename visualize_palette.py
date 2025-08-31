import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np

from palette_optimizer import calculate_total_lab_distance, hex_to_lab, optimize_palette


def plot_palette(colors, title, ax, show_distances=True):
    """Plot a color palette with optional distance labels."""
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
                -0.3,
                f"{dist:.1f}",
                ha="center",
                va="top",
                fontsize=8,
                rotation=45,
            )

    ax.set_xlim(0, n)
    ax.set_ylim(-0.5, 1)
    ax.set_aspect("equal")
    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.axis("off")

    # Add total distance
    total_dist = calculate_total_lab_distance(colors)
    ax.text(
        n / 2,
        -0.6,
        f"Total distance: {total_dist:.1f}",
        ha="center",
        va="top",
        fontsize=10,
        fontweight="bold",
    )


def visualize_optimization(colors_dict, first_color):
    """Create visualization comparing original and optimized palettes."""
    colors_list = list(colors_dict.values())
    color_names = list(colors_dict.keys())

    # Get optimized palettes
    greedy_result = optimize_palette(colors_list, first_color, method="greedy")
    sa_result = optimize_palette(colors_list, first_color, method="simulated_annealing")

    # Create figure with subplots
    fig, axes = plt.subplots(3, 1, figsize=(14, 8))
    fig.suptitle(
        "Color Palette Optimization in CIELAB Space", fontsize=16, fontweight="bold"
    )

    # Plot original palette
    plot_palette(colors_list, "Original Palette", axes[0])

    # Plot greedy optimized palette
    plot_palette(greedy_result, "Greedy Algorithm", axes[1])

    # Plot simulated annealing optimized palette
    plot_palette(sa_result, "Simulated Annealing", axes[2])

    plt.tight_layout()
    plt.savefig("palette_comparison.png", dpi=150, bbox_inches="tight")
    plt.show()

    # Print color order for simulated annealing
    print("\nOptimized color order (Simulated Annealing):")
    for i, color in enumerate(sa_result):
        name = color_names[colors_list.index(color)]
        print(f"{i + 1}. {name}: {color}")

    # Calculate improvements
    original_dist = calculate_total_lab_distance(colors_list)
    greedy_dist = calculate_total_lab_distance(greedy_result)
    sa_dist = calculate_total_lab_distance(sa_result)

    print(f"\nDistance improvements:")
    print(f"Greedy: {(greedy_dist / original_dist - 1) * 100:.1f}%")
    print(f"Simulated Annealing: {(sa_dist / original_dist - 1) * 100:.1f}%")


def plot_lab_space_3d(colors_dict, first_color):
    """3D visualization of colors in LAB space with optimized path."""
    from mpl_toolkits.mplot3d import Axes3D

    colors_list = list(colors_dict.values())
    color_names = list(colors_dict.keys())

    # Convert to LAB
    lab_colors = np.array([hex_to_lab(color) for color in colors_list])

    # Get optimized path
    sa_result = optimize_palette(colors_list, first_color, method="simulated_annealing")
    sa_indices = [colors_list.index(color) for color in sa_result]

    # Create 3D plot
    fig = plt.figure(figsize=(12, 10))
    ax = fig.add_subplot(111, projection="3d")

    # Plot color points
    ax.scatter(
        lab_colors[:, 1],
        lab_colors[:, 2],
        lab_colors[:, 0],
        c=colors_list,
        s=200,
        edgecolors="black",
        linewidth=2,
    )

    # Add labels
    for i, name in enumerate(color_names):
        ax.text(
            lab_colors[i, 1],
            lab_colors[i, 2],
            lab_colors[i, 0],
            f"  {name}",
            fontsize=8,
        )

    # Draw optimized path
    path_points = lab_colors[sa_indices]
    ax.plot(
        path_points[:, 1],
        path_points[:, 2],
        path_points[:, 0],
        "r-",
        linewidth=2,
        alpha=0.6,
        label="Optimized path",
    )

    # Highlight first color
    first_idx = colors_list.index(first_color)
    ax.scatter(
        lab_colors[first_idx, 1],
        lab_colors[first_idx, 2],
        lab_colors[first_idx, 0],
        s=400,
        marker="*",
        c="gold",
        edgecolors="black",
        linewidth=2,
        label="First color (blue)",
    )

    ax.set_xlabel("a* (green-red)", fontsize=10)
    ax.set_ylabel("b* (blue-yellow)", fontsize=10)
    ax.set_zlabel("L* (lightness)", fontsize=10)
    ax.set_title(
        "Colors in CIELAB Space with Optimized Path", fontsize=14, fontweight="bold"
    )
    ax.legend()

    plt.savefig("lab_space_3d.png", dpi=150, bbox_inches="tight")
    plt.show()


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

    # Create 2D palette comparison
    visualize_optimization(github_colors, first_color)

    # Create 3D LAB space visualization
    plot_lab_space_3d(github_colors, first_color)
