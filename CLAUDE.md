# Palette Optimizer

## Project overview

This project implements a fast and effective optimization algorithm for creating categorical color palettes for data visualization. The core problem is modeled as a variant of the Traveling Salesman Problem (TSP) where we maximize (rather than minimize) the sum of perceptual distances between consecutive colors in CIELAB color space.

## Technical architecture

### Core algorithm components

1. **Color Space Conversion Pipeline**
   - Hex -> RGB (sRGB, range [0,1])
   - RGB -> XYZ (D65 illuminant, linearization with gamma correction)
   - XYZ -> CIELAB (perceptually uniform space)

2. **Optimization Methods**
   - **Greedy**: O(n²) deterministic algorithm, always picks farthest unvisited color
   - **Simulated Annealing**: Stochastic optimization with temperature cooling (0.995 factor)
   - **Hybrid**: Uses greedy solutions as warm starts for SA refinement

3. **Parallelization Strategy**
   - Uses Python multiprocessing for running multiple optimization attempts
   - Pool-based parallelization with progress tracking via tqdm
   - Handles nested function serialization issues by using global functions

## Key files and their purposes

- `palette_optimizer.py`: Core single-run optimization algorithms
- `palette_optimizer_best.py`: Multi-run optimization with statistical analysis
- `visualize_palette.py`: Basic visualization (original implementation)
- `visualize_palette_best.py`: Comprehensive comparison visualization

## Important implementation details

### CIELAB distance calculation
- Uses Euclidean distance in CIELAB space for perceptual uniformity
- Distance matrix precomputed for efficiency
- Fixed first color constraint maintained throughout optimization

### Optimization performance (GitHub Primer colors)
- Original: 1165.5 total distance
- Greedy: 1613.3 (+38.4%, deterministic)
- SA single: ~1700 (+46%, varies)
- SA best of 1000: 1733.9 (+48.8%)
- Hybrid: 1736.1 (+49.0%, best overall)

### Known issues and solutions

1. **Multiprocessing with nested functions**: Solved by moving SA refinement function to global scope as `refine_with_sa_global`

2. **Greedy determinism**: The basic greedy is deterministic. Added `greedy_random` variant that randomly breaks ties when multiple colors have equal maximum distance

3. **SA variability**: Single SA runs vary significantly (σ≈15). Multiple runs needed for consistent best results

## User interaction notes

- User uses `uv` for package management (not `pip` directly)
- User has auto-formatting enabled (`ruff format`)
- Progress bars important for long-running operations
- Visualization outputs saved as PNG files

## Future Enhancements to Consider

1. Additional optimization algorithms (genetic algorithms, ant colony)
2. Support for additional color spaces (CAM16-UCS, OKLab)
3. Constraints beyond first color (e.g., specific adjacencies)
4. Export to various format (CSS, JSON, design tools)
5. Web interface for interactive optimization

## Testing commands

```bash
# Basic test
python palette_optimizer.py

# Best-of-best optimization
python palette_optimizer_best.py

# Visualizations
python visualize_palette.py
python visualize_palette_best.py
```

## Mathematical background

The problem is a variant of the Maximum TSP where:

- Vertices: Colors in CIELAB space
- Edges: Euclidean distances between colors
- Constraint: Fixed starting vertex (first color)
- Objective: Maximize sum of edges in Hamiltonian path

This ensures maximum perceptual distinction between consecutive colors in categorical palettes, crucial for data visualization accessibility and clarity.
