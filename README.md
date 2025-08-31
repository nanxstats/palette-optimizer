# Palette Optimizer

Fast and effective optimization algorithm for creating categorical color palettes optimized for data visualization.

## Algorithm

The algorithm optimizes color arrangement to maximize perceptual differences between consecutive colors in the CIELAB color space. This is formulated as a variant of the Traveling Salesman Problem where:

1. **Input**: Set of hex color values with one specified as the first color
2. **Objective**: Maximize the sum of Euclidean distances between consecutive colors in CIELAB space
3. **Methods**: 
   - **Greedy Algorithm**: Fast deterministic heuristic that always selects the farthest unvisited color
   - **Simulated Annealing**: Stochastic metaheuristic that explores the solution space
   - **Best-of-N**: Run multiple iterations and select the best result
   - **Hybrid**: Use greedy solutions as starting points for simulated annealing refinement

## Key features

- Color space conversion from hex → RGB → XYZ → CIELAB
- Pairwise distance calculation in perceptually uniform CIELAB space
- Fixed starting color constraint
- Multiple optimization strategies with different speed/quality tradeoffs
- Parallel processing for finding best-of-best solutions
- Statistical analysis of optimization results

## Usage

### Basic usage

```python
from palette_optimizer import optimize_palette

colors = ["#006edb", "#30a147", "#df0c24", "#eb670f", "#894ceb"]
first_color = "#006edb"

# Using simulated annealing (better results, slower)
optimized = optimize_palette(colors, first_color, method='simulated_annealing')

# Using greedy algorithm (faster, deterministic)
optimized = optimize_palette(colors, first_color, method='greedy')
```

### Advanced usage - finding best results

```python
from palette_optimizer_best import optimize_palette_best, optimize_palette_hybrid

# Best of 1000 runs for each algorithm
results = optimize_palette_best(
    colors, 
    first_color,
    n_runs=1000,
    methods=['greedy_random', 'simulated_annealing']
)

best_palette = results['simulated_annealing']['best_path']

# Hybrid approach for best results
results_hybrid = optimize_palette_hybrid(
    colors,
    first_color,
    n_greedy=20,      # Number of greedy initializations
    n_sa_per_greedy=5, # SA refinements per greedy solution
    sa_iterations=5000
)
```

## Example Results

With GitHub Primer colors (17 colors):

| Method | Distance | Improvement | Notes |
|--------|----------|------------|-------|
| Original | 1165.5 | - | Unoptimized order |
| Greedy (single) | 1613.3 | +38.4% | Deterministic, always same result |
| SA (single run) | ~1700 | +46.0% | Varies per run |
| SA (best of 1000) | 1733.9 | +48.8% | Consistent best results |
| Hybrid (20×5) | 1736.1 | +49.0% | **Best overall** |

## Visualization

### Basic visualization

```bash
python visualize_palette.py
```

### Comprehensive comparison

```bash
python visualize_palette_best.py
```

This will generate:

- Side-by-side comparison of all optimization methods
- Distribution plots showing variability across runs
- Statistical analysis of results
- Visual palette comparisons with distance indicators

## Files

- `palette_optimizer.py` - Core optimization algorithms
- `palette_optimizer_best.py` - Multi-run optimization with parallelization
- `visualize_palette.py` - Basic visualization
- `visualize_palette_best.py` - Comprehensive visualization and comparison
