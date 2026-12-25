# Genetic Algorithm for the Travelling Salesman Problem

A genetic algorithm written from scratch in Python and tested on three standard TSPLIB problems. The main question is which settings and operators work best, so the code runs a planned experiment of 305 runs and does not rely on one lucky result.

Course project, Heuristic Methods in Problem Solving, Pamukkale University, Spring 2026.

## Results

Each problem was solved with five random seeds. The gap shows how much longer the tour is than the known optimum.

| Problem | Cities | Optimum | Best found | Best gap | Mean gap |
|---|---:|---:|---:|---:|---:|
| berlin52 | 52 | 7,542 | 7,547 | 0.07% | 3.2% |
| kroA100 | 100 | 21,282 | 22,539 | 5.9% | 7.5% |
| pcb442 | 442 | 50,778 | 64,062 | 26.2% | 30.9% |

![Best tours](results/best_tours.png)

The algorithm gets very close to the optimum on 52 cities, but the gap grows quickly with size. On pcb442 the drawing still shows crossing routes. A local search step such as 2-opt would remove them and is the natural next improvement.

## The experiment

| Step | What is compared (on berlin52) | Runs | Winner |
|---|---|---:|---|
| 1 | 27 combinations of elitism, crossover and mutation rate | 135 | 0.20 / 0.60 / 0.10 |
| 2 | Roulette and five tournament sizes | 30 | Roulette |
| 3 | 5 crossover × 5 mutation operators | 125 | SCX + centre inverse |
| 4 | The winning setting on all three problems | 15 | – |

![Operator comparison](results/operator_gaps.png)

- The choice of operators matters more than the rates. The mean gap ranges from 3% to over 100% depending on the pair.
- SCX is the only crossover here that uses distances while building the child tour, and it gives the three best pairs.
- OBX with a mutation other than reverse does badly.

The settings were chosen on berlin52, so the kroA100 and pcb442 results are the fairer test of the algorithm.

## How to run

```bash
pip install -r requirements.txt
python tsp_ga.py --final-only   # the 15 final runs, about a minute
python tsp_ga.py                # all 305 runs, roughly 20 minutes on two cores
```

Every run stops after a fixed number of generations, so the same seed gives the same tour length on any computer.

## Files

| Path | Content |
|---|---|
| `tsp_ga.py` | Algorithm, operators and experiment |
| `dataSets/` | City coordinates (number, x, y) |
| `results/` | Summary tables, all runs in one Excel file, charts |

## Data

berlin52, kroA100 and pcb442 come from [TSPLIB](http://comopt.ifi.uni-heidelberg.de/software/TSPLIB95/), a public library of benchmark problems by Gerhard Reinelt.
