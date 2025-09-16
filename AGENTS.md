# AGENTS.md

## Mission summary

- Goal: maximize perceptual distance between adjacent colors in categorical palettes for clearer visualizations.
- Approach: treat palette ordering as a Maximum Traveling Salesman Problem in CIELAB space with a fixed starting color.

## System overview

### Color processing pipeline

- Hex -> sRGB (normalized to [0,1])
- sRGB -> XYZ (gamma-corrected, D65 white point)
- XYZ -> CIELAB (perceptually uniform co-ordinates)

### Optimization engines

- **Greedy**: deterministic, O(n^2), always selects the farthest unused color.
- **Greedy (random tie-breaks)**: identical to greedy but randomizes distance ties to diversify starts.
- **Simulated Annealing**: stochastic search with 0.995 cooling, sensitive to seed, benefits from multiple runs.
- **Hybrid**: greedy warm start refined by simulated annealing.

### Parallel execution

- Multiprocessing pool dispatches repeated runs; progress tracked with `tqdm`.
- SA refinement lives in the global scope (`refine_with_sa_global`) to keep it pickleable.

## Code map

- `palette_optimizer.py`: single-run optimizers plus color math helpers.
- `palette_optimizer_best.py`: orchestrates many runs, aggregates stats, chooses best tour.
- `visualize_palette.py`: basic output of palette and score.
- `visualize_palette_best.py`: richer comparison plots across strategies.
- `main.py`: entry point wiring for CLI usage (if present in workflows).

## Working norms

- Package management: use `uv` (not raw `pip`).
- Formatting: `ruff format` is the expected code formatter.
- Preferred feedback: keep progress bars intact for long tasks; charts export to PNG.

## Running & testing

```bash
python palette_optimizer.py                  # single optimization + summary
python palette_optimizer_best.py             # many runs, best-result report
python visualize_palette.py                  # quick visualization of one run
python visualize_palette_best.py             # side-by-side comparison figure
```

## Performance reference (GitHub Primer palette)

- Original ordering: 1165.5 total distance.
- Greedy: 1613.3 (≈+38%).
- Simulated annealing (single run): ~1700 (≈+46%, varies with seed).
- Best of 1000 SA runs: 1733.9 (≈+49%).
- Hybrid: 1736.1 (top observed score).

## Known constraints & pitfalls

- Expect high variance from single SA runs (σ ≈ 15); run multiple attempts for stability.
- Keep the first color fixed throughout optimization to satisfy external palette constraints.
- When adding new multiprocessing targets, ensure they are top-level callables for pickling.

## Extension wishlist

1. Evaluate alternative metaheuristics (genetic algorithms, ant colony, etc.).
2. Add support for other perceptual color spaces (CAM16-UCS, OKLab).
3. Allow richer ordering constraints (required adjacencies, partial lock-ins).
4. Provide export filters (CSS variables, JSON, design-token bundles).
5. Build an interactive web UI for palette experimentation.

## Mathematical framing

- Nodes: colors represented in CIELAB space.
- Edge weights: Euclidean distances between colors.
- Objective: Hamiltonian path starting at a fixed vertex with maximum total weight.
- Outcome: maximized perceptual separation between successive palette entries for better categorical encoding.
