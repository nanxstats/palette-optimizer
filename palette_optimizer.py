import colorsys
from typing import List, Tuple

import numpy as np
from scipy.optimize import differential_evolution
from scipy.spatial.distance import cdist


def hex_to_rgb(hex_color: str) -> Tuple[float, float, float]:
    """Convert hex color to RGB values in range [0, 1]."""
    hex_color = hex_color.lstrip("#")
    return tuple(int(hex_color[i : i + 2], 16) / 255.0 for i in (0, 2, 4))


def rgb_to_xyz(rgb: Tuple[float, float, float]) -> Tuple[float, float, float]:
    """Convert RGB to XYZ color space (D65 illuminant)."""
    r, g, b = rgb

    # Linearize RGB values
    def linearize(c):
        if c <= 0.04045:
            return c / 12.92
        return ((c + 0.055) / 1.055) ** 2.4

    r, g, b = linearize(r), linearize(g), linearize(b)

    # RGB to XYZ matrix for sRGB with D65 illuminant
    x = r * 0.4124564 + g * 0.3575761 + b * 0.1804375
    y = r * 0.2126729 + g * 0.7151522 + b * 0.0721750
    z = r * 0.0193339 + g * 0.1191920 + b * 0.9503041

    return x, y, z


def xyz_to_lab(xyz: Tuple[float, float, float]) -> Tuple[float, float, float]:
    """Convert XYZ to CIELAB color space."""
    x, y, z = xyz

    # Reference white D65
    xn, yn, zn = 0.95047, 1.00000, 1.08883

    x, y, z = x / xn, y / yn, z / zn

    def f(t):
        delta = 6 / 29
        if t > delta**3:
            return t ** (1 / 3)
        return t / (3 * delta**2) + 4 / 29

    fx, fy, fz = f(x), f(y), f(z)

    L = 116 * fy - 16
    a = 500 * (fx - fy)
    b = 200 * (fy - fz)

    return L, a, b


def hex_to_lab(hex_color: str) -> Tuple[float, float, float]:
    """Convert hex color to CIELAB color space."""
    rgb = hex_to_rgb(hex_color)
    xyz = rgb_to_xyz(rgb)
    return xyz_to_lab(xyz)


def calculate_lab_distance_matrix(colors: List[str]) -> np.ndarray:
    """Calculate pairwise distances between colors in CIELAB space."""
    lab_colors = np.array([hex_to_lab(color) for color in colors])
    return cdist(lab_colors, lab_colors, "euclidean")


def greedy_maximize_distances(
    distance_matrix: np.ndarray, start_idx: int = 0
) -> List[int]:
    """
    Greedy algorithm to maximize sum of consecutive distances.
    Always picks the farthest unvisited color from the current one.
    """
    n = len(distance_matrix)
    visited = [False] * n
    path = [start_idx]
    visited[start_idx] = True
    current = start_idx

    for _ in range(n - 1):
        max_dist = -1
        next_idx = -1

        for j in range(n):
            if not visited[j] and distance_matrix[current][j] > max_dist:
                max_dist = distance_matrix[current][j]
                next_idx = j

        if next_idx != -1:
            path.append(next_idx)
            visited[next_idx] = True
            current = next_idx

    return path


def simulated_annealing_maximize(
    distance_matrix: np.ndarray,
    start_idx: int = 0,
    iterations: int = 10000,
    initial_temp: float = 100.0,
) -> List[int]:
    """
    Simulated annealing to maximize sum of consecutive distances.
    """
    n = len(distance_matrix)

    # Initialize with greedy solution
    current_path = greedy_maximize_distances(distance_matrix, start_idx)

    def calculate_total_distance(path):
        return sum(distance_matrix[path[i]][path[i + 1]] for i in range(len(path) - 1))

    current_dist = calculate_total_distance(current_path)
    best_path = current_path.copy()
    best_dist = current_dist

    temp = initial_temp

    for iteration in range(iterations):
        # Create neighbor by swapping two random positions (excluding first)
        new_path = current_path.copy()
        if n > 2:
            i, j = np.random.choice(range(1, n), 2, replace=False)
            new_path[i], new_path[j] = new_path[j], new_path[i]

        new_dist = calculate_total_distance(new_path)

        # Accept or reject the new solution
        delta = new_dist - current_dist
        if delta > 0 or np.random.random() < np.exp(delta / temp):
            current_path = new_path
            current_dist = new_dist

            if current_dist > best_dist:
                best_path = current_path.copy()
                best_dist = current_dist

        # Cool down
        temp *= 0.995

    return best_path


def optimize_palette(
    colors: List[str], first_color: str, method: str = "simulated_annealing"
) -> List[str]:
    """
    Optimize the arrangement of colors to maximize perceptual differences.

    Args:
        colors: List of hex color strings
        first_color: The hex color that must be first in the palette
        method: 'greedy' or 'simulated_annealing'

    Returns:
        Optimally arranged list of hex colors
    """
    if first_color not in colors:
        raise ValueError(f"First color {first_color} not found in color list")

    # Calculate distance matrix
    distance_matrix = calculate_lab_distance_matrix(colors)

    # Find index of first color
    start_idx = colors.index(first_color)

    # Optimize the sequence
    if method == "greedy":
        optimal_indices = greedy_maximize_distances(distance_matrix, start_idx)
    elif method == "simulated_annealing":
        optimal_indices = simulated_annealing_maximize(distance_matrix, start_idx)
    else:
        raise ValueError(f"Unknown method: {method}")

    # Return colors in optimal order
    return [colors[i] for i in optimal_indices]


def calculate_total_lab_distance(colors: List[str]) -> float:
    """Calculate total sum of consecutive distances in CIELAB space."""
    if len(colors) < 2:
        return 0.0

    lab_colors = [hex_to_lab(color) for color in colors]
    total = 0.0

    for i in range(len(lab_colors) - 1):
        dist = np.sqrt(
            sum((a - b) ** 2 for a, b in zip(lab_colors[i], lab_colors[i + 1]))
        )
        total += dist

    return total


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
    first_color = "#006edb"  # blue

    print("Original order total distance:", calculate_total_lab_distance(colors_list))

    # Optimize using greedy algorithm
    greedy_result = optimize_palette(colors_list, first_color, method="greedy")
    greedy_distance = calculate_total_lab_distance(greedy_result)
    print(f"\nGreedy algorithm total distance: {greedy_distance:.2f}")

    # Optimize using simulated annealing
    sa_result = optimize_palette(colors_list, first_color, method="simulated_annealing")
    sa_distance = calculate_total_lab_distance(sa_result)
    print(f"Simulated annealing total distance: {sa_distance:.2f}")

    # Print optimized palette
    print("\nOptimized palette (simulated annealing):")
    color_names = list(github_colors.keys())
    for i, color in enumerate(sa_result):
        name = color_names[list(github_colors.values()).index(color)]
        print(f"{i + 1}. {name}: {color}")

    # Calculate improvement
    improvement = (sa_distance / calculate_total_lab_distance(colors_list) - 1) * 100
    print(f"\nImprovement: {improvement:.1f}%")
