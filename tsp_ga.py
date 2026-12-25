"""Genetic algorithm for the Travelling Salesman Problem (TSPLIB benchmarks).

Run everything (305 GA runs):   python tsp_ga.py
Final benchmark only:           python tsp_ga.py --final-only

The experiment has three steps:
  1. tune elitism, crossover and mutation rates on berlin52
  2. compare selection operators with the tuned rates
  3. compare 25 crossover x mutation pairs, then test the best one on
     berlin52, kroA100 and pcb442

Every run stops after a fixed number of generations (no time limit), so the
same seed gives the same tour length on any computer.
"""
import argparse
import os
from pathlib import Path
import pandas as pd

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import time
from concurrent.futures import ProcessPoolExecutor


def load_tsp_data(dataset_path):
    """
    Loads TSPLIB-like txt files.

    Expected format:
    city_id x y
    1       565 575
    2       25  185

    If the file contains only x y columns, it also works.
    """
    data = np.loadtxt(dataset_path)

    if data.ndim == 1:
        data = data.reshape(1, -1)

    # If file has only x,y columns, add city index column
    if data.shape[1] == 2:
        ids = np.arange(1, data.shape[0] + 1).reshape(-1, 1)
        data = np.hstack((ids, data))

    return data


def distance_matrix(data):
    xy = data[:, 1:3]
    diff = xy[:, None, :] - xy[None, :, :]
    dist = np.sqrt(np.sum(diff ** 2, axis=2))

    # TSPLIB EUC_2D rule: nearest integer
    dist = np.rint(dist).astype(int)
    return dist


def fitness(seq, distance):
    seq = np.asarray(seq, dtype=int)
    return int(np.sum(distance[seq, np.roll(seq, -1)]))


def is_permutation(arr):
    arr = np.asarray(arr, dtype=int)
    n = len(arr)
    return np.array_equal(np.sort(arr), np.arange(n))


def tournament_selection(pop, tournament_size):
    ps = len(pop)
    tournament_size = min(tournament_size, ps)
    selected_indices = np.random.choice(ps, size=tournament_size, replace=False)
    selected_fitness = pop[selected_indices, -1]
    winner_index = selected_indices[np.argmin(selected_fitness)]
    return pop[winner_index, :-1].astype(int).copy()


def roulette_selection(pop):
    ftn = pop[:, -1].astype(float)

    # Minimization problem: lower fitness should have higher probability
    inv = 1.0 / (ftn + 1.0)
    probs = inv / np.sum(inv)

    selected_index = np.random.choice(len(pop), p=probs)
    return pop[selected_index, :-1].astype(int).copy()


def pmx_crossover(p1, p2):
    p1 = np.asarray(p1, dtype=int)
    p2 = np.asarray(p2, dtype=int)
    n = len(p1)

    c1, c2 = np.sort(np.random.choice(n, 2, replace=False))
    child = np.full(n, -1, dtype=int)

    child[c1:c2 + 1] = p2[c1:c2 + 1]

    map_to_p1 = {int(a): int(b) for a, b in zip(p2[c1:c2 + 1], p1[c1:c2 + 1])}
    seg_set = set(map_to_p1.keys())

    for i in range(n):
        if c1 <= i <= c2:
            continue

        x = int(p1[i])
        while x in seg_set:
            x = map_to_p1[x]

        child[i] = x

    return child


def ox_crossover(p1, p2):
    p1 = np.asarray(p1, dtype=int)
    p2 = np.asarray(p2, dtype=int)
    n = len(p1)

    c1, c2 = np.sort(np.random.choice(n, 2, replace=False))
    child = np.full(n, -1, dtype=int)

    child[c1:c2 + 1] = p1[c1:c2 + 1]
    segment = set(p1[c1:c2 + 1])

    p2_filtered = [city for city in p2 if city not in segment]

    fill_idx = 0
    for i in range(n):
        if child[i] == -1:
            child[i] = p2_filtered[fill_idx]
            fill_idx += 1

    return child


def scx_crossover(p1, p2, distance):
    """Sequential constructive crossover.

    From the current city, compare the next city in each parent and move to the
    closer one. If a parent's next city is already visited, the unvisited city
    with the smallest index is used instead.
    """
    a = np.asarray(p1, dtype=int).tolist()
    b = np.asarray(p2, dtype=int).tolist()
    n = len(a)

    # Successor of every city in each parent (avoids searching the tour each step)
    succ_a = [0] * n
    succ_b = [0] * n
    for i in range(n):
        succ_a[a[i - 1]] = a[i]
        succ_b[b[i - 1]] = b[i]

    visited = [False] * n
    current = a[0]
    child = [current]
    visited[current] = True
    first_free = 0

    for _ in range(1, n):
        while visited[first_free]:
            first_free += 1

        next1 = succ_a[current]
        if visited[next1]:
            next1 = first_free

        next2 = succ_b[current]
        if visited[next2]:
            next2 = first_free

        if distance[current, next1] <= distance[current, next2]:
            current = next1
        else:
            current = next2

        child.append(current)
        visited[current] = True

    return np.array(child, dtype=int)


def edge_exchange_crossover(p1, p2):
    p1 = np.asarray(p1, dtype=int).tolist()
    p2 = np.asarray(p2, dtype=int).tolist()
    n = len(p1)

    offspring = p1.copy()

    u_idx = np.random.randint(0, n - 1)
    u = offspring[u_idx]
    v1 = offspring[u_idx + 1]

    max_iter = n
    iteration = 0

    while iteration < max_iter:
        iteration += 1

        u_idx_p2 = p2.index(u)
        v2 = p2[(u_idx_p2 + 1) % n]

        if v1 == v2:
            break

        v1_idx = offspring.index(v1)
        v2_idx = offspring.index(v2)

        if v1_idx < v2_idx:
            offspring[v1_idx:v2_idx + 1] = list(reversed(offspring[v1_idx:v2_idx + 1]))
        else:
            temp = offspring[v1_idx:] + offspring[:v2_idx + 1]
            temp.reverse()
            split_point = len(offspring[v1_idx:])
            offspring[v1_idx:] = temp[:split_point]
            offspring[:v2_idx + 1] = temp[split_point:]

        u = v2
        u_idx_off = offspring.index(u)
        v1 = offspring[(u_idx_off + 1) % n]

    return np.array(offspring, dtype=int)


def obx_crossover(p1, p2):
    p1 = np.asarray(p1, dtype=int)
    p2 = np.asarray(p2, dtype=int)
    n = len(p1)

    selected_count = max(1, n // 3)
    idx = np.random.choice(n, size=selected_count, replace=False)

    child = np.full(n, -1, dtype=int)
    child[idx] = p1[idx]

    selected_values = set(p1[idx])
    remaining = [x for x in p2 if x not in selected_values]

    fill_idx = 0
    for i in range(n):
        if child[i] == -1:
            child[i] = remaining[fill_idx]
            fill_idx += 1

    return child


def twors_mutation(seq):
    seq = np.asarray(seq, dtype=int).copy()
    i, j = np.random.choice(len(seq), 2, replace=False)
    seq[i], seq[j] = seq[j], seq[i]
    return seq


def reverse_sequence_mutation(seq):
    seq = np.asarray(seq, dtype=int).copy()
    i, j = sorted(np.random.choice(len(seq), 2, replace=False))
    seq[i:j + 1] = seq[i:j + 1][::-1]
    return seq


def thrors_mutation(seq):
    seq = np.asarray(seq, dtype=int).copy()
    i, j, k = sorted(np.random.choice(len(seq), 3, replace=False))

    seq[i], seq[j], seq[k] = seq[k], seq[i], seq[j]
    return seq


def centre_inverse_mutation(seq):
    seq = np.asarray(seq, dtype=int).copy()
    n = len(seq)

    split_point = np.random.randint(1, n)
    seq[:split_point] = seq[:split_point][::-1]
    seq[split_point:] = seq[split_point:][::-1]

    return seq


def throas_mutation(seq):
    seq = np.asarray(seq, dtype=int).copy()

    if len(seq) < 3:
        return seq

    i = np.random.randint(0, len(seq) - 2)
    a, b, c = seq[i:i + 3]
    seq[i:i + 3] = [c, a, b]

    return seq


def nearest_neighbor(distance, n, start_city):
    tour = [start_city]
    visited = set(tour)

    for _ in range(1, n):
        last_city = tour[-1]

        candidates = [
            distance[last_city, j] if j not in visited else np.inf
            for j in range(n)
        ]

        next_city = int(np.argmin(candidates))
        tour.append(next_city)
        visited.add(next_city)

    return np.array(tour, dtype=int)


CROSSOVER_FUNCTIONS = {
    "pmx": pmx_crossover,
    "ox": ox_crossover,
    "scx": scx_crossover,
    "edge": edge_exchange_crossover,
    "obx": obx_crossover,
}


MUTATION_FUNCTIONS = {
    "twors": twors_mutation,
    "reverse": reverse_sequence_mutation,
    "thrors": thrors_mutation,
    "centre_inverse": centre_inverse_mutation,
    "throas": throas_mutation,
}


def create_initial_population(ps, n, distance, initialization="random"):
    pop = np.zeros((ps, n + 1), dtype=int)

    for i in range(ps):
        if initialization == "nearest_neighbor":
            start_city = np.random.randint(n)
            chromosome = nearest_neighbor(distance, n, start_city)
        else:
            chromosome = np.random.permutation(n)

        pop[i, 0:n] = chromosome
        pop[i, n] = fitness(chromosome, distance)

    pop = pop[np.argsort(pop[:, -1])]
    return pop


def select_parent(pop, selection_method, tournament_size):
    if selection_method == "roulette":
        return roulette_selection(pop)

    if selection_method == "tournament":
        return tournament_selection(pop, tournament_size)

    raise ValueError("selection_method must be 'roulette' or 'tournament'")


def apply_crossover(p1, p2, crossover_method, distance):
    if crossover_method == "mixed":
        method = np.random.choice(list(CROSSOVER_FUNCTIONS.keys()))
    else:
        method = crossover_method

    if method not in CROSSOVER_FUNCTIONS:
        raise ValueError(f"Unknown crossover method: {method}")

    func = CROSSOVER_FUNCTIONS[method]

    if method == "scx":
        return func(p1, p2, distance), method

    return func(p1, p2), method


def apply_mutation(child, mutation_method):
    if mutation_method == "mixed":
        method = np.random.choice(list(MUTATION_FUNCTIONS.keys()))
    else:
        method = mutation_method

    if method not in MUTATION_FUNCTIONS:
        raise ValueError(f"Unknown mutation method: {method}")

    func = MUTATION_FUNCTIONS[method]
    return func(child), method


def run_ga(
    dataset_path,
    dataset_name,
    seed,
    population_size=50,
    tournament_size=3,
    crossover_rate=0.60,
    elitism_rate=0.20,
    mutation_rate=0.05,
    max_iterations=3000,
    selection_method="tournament",
    crossover_method="ox",
    mutation_method="reverse",
    initialization="random",
):
    np.random.seed(seed)

    data = load_tsp_data(dataset_path)
    n = data.shape[0]
    distance = distance_matrix(data)

    ps = population_size
    esize = max(1, int(ps * elitism_rate))
    osize = max(1, int(ps * crossover_rate))

    if esize + osize > ps:
        osize = ps - esize

    pop = create_initial_population(ps, n, distance, initialization)

    best_fit = int(pop[0, -1])
    best_seq = pop[0, 0:n].astype(int).copy()

    start_time = time.perf_counter()
    it = 0

    while it < max_iterations:
        it += 1

        offspring = np.zeros((osize, n + 1), dtype=int)

        for i in range(osize):
            p1 = select_parent(pop, selection_method, tournament_size)
            p2 = select_parent(pop, selection_method, tournament_size)

            child, used_crossover = apply_crossover(p1, p2, crossover_method, distance)

            if not is_permutation(child):
                child = np.random.permutation(n)

            if np.random.rand() < mutation_rate:
                child, used_mutation = apply_mutation(child, mutation_method)

                if not is_permutation(child):
                    child = np.random.permutation(n)

            child_fit = fitness(child, distance)

            offspring[i, 0:n] = child
            offspring[i, n] = child_fit

        new_pop = np.zeros_like(pop)

        # Elitism
        new_pop[0:esize, :] = pop[0:esize, :]

        # Offspring
        new_pop[esize:esize + osize, :] = offspring

        # Random immigrants
        for j in range(esize + osize, ps):
            chromosome = np.random.permutation(n)
            new_pop[j, 0:n] = chromosome
            new_pop[j, n] = fitness(chromosome, distance)

        pop = new_pop[np.argsort(new_pop[:, -1])]

        if int(pop[0, -1]) < best_fit:
            best_fit = int(pop[0, -1])
            best_seq = pop[0, 0:n].astype(int).copy()

    total_time = time.perf_counter() - start_time

    return {
        "dataset": dataset_name,
        "seed": seed,
        "population_size": population_size,
        "tournament_size": tournament_size,
        "crossover_rate": crossover_rate,
        "elitism_rate": elitism_rate,
        "mutation_rate": mutation_rate,
        "max_iterations": max_iterations,
        "selection_method": selection_method,
        "crossover_method": crossover_method,
        "mutation_method": mutation_method,
        "initialization": initialization,
        "best": best_fit,
        "best_tour": " ".join(map(str, best_seq.tolist())),
        "iterations": it,
        "runtime_seconds": round(total_time, 3),
    }


# ============================================================
# DENEYSEL TASARIM AYARLARI
# ============================================================

SEEDS = [11, 42, 123, 2026, 9999]

POPULATION_SIZE = 50

# ER-CR-MR tuning için denenen değerler
ER_VALUES = [0.10, 0.20, 0.30]
CR_VALUES = [0.50, 0.60, 0.70]
MR_VALUES = [0.05, 0.10, 0.20]

# Benchmark veri setleri ve bilinen optimal değerler
DATASET_CONFIG = {
    "berlin52": {
        "filename": "berlin52.txt",
        "optimal": 7542,
        "max_iterations": 3000,
    },
    "kroA100": {
        "filename": "kroA100.txt",
        "optimal": 21282,
        "max_iterations": 3000,
    },
    "pcb442": {
        "filename": "pcb442.txt",
        "optimal": 50778,
        "max_iterations": 2000,
    },
}

CROSSOVER_METHODS = ["pmx", "ox", "scx", "edge", "obx"]
MUTATION_METHODS = ["twors", "reverse", "thrors", "centre_inverse", "throas"]

SELECTION_SETTINGS = [
    {"label": "roulette", "selection_method": "roulette", "tournament_size": 2},
    {"label": "tournament_2", "selection_method": "tournament", "tournament_size": 2},
    {"label": "tournament_3", "selection_method": "tournament", "tournament_size": 3},
    {"label": "tournament_5", "selection_method": "tournament", "tournament_size": 5},
    {"label": "tournament_7", "selection_method": "tournament", "tournament_size": 7},
    {"label": "tournament_10", "selection_method": "tournament", "tournament_size": 10},
]


def get_project_paths():
    """
    Script'in bulunduğu klasöre göre dataSets ve results klasörlerini belirler.
    Hem script proje kökünde çalıştırılırsa hem de src klasörü içinden çalıştırılırsa çalışacak şekilde tasarlanmıştır.
    """
    script_dir = Path(__file__).resolve().parent

    possible_data_dirs = [
        script_dir / "dataSets",
        script_dir.parent / "dataSets",
    ]

    data_dir = None
    for candidate in possible_data_dirs:
        if candidate.exists():
            data_dir = candidate
            break

    if data_dir is None:
        raise FileNotFoundError(
            "dataSets klasörü bulunamadı. Lütfen berlin52.txt, kroA100.txt ve pcb442.txt dosyalarını "
            "script ile aynı klasördeki dataSets klasörüne koyunuz."
        )

    results_dir = script_dir / "results"
    results_dir.mkdir(exist_ok=True)

    return data_dir, results_dir


def dataset_path(data_dir, dataset_name):
    return str(data_dir / DATASET_CONFIG[dataset_name]["filename"])


def add_gap_columns(result, optimal):
    result["optimal"] = optimal
    result["gap_percent"] = round(((result["best"] - optimal) / optimal) * 100, 2)
    return result


def summarize_results(df, group_cols):
    summary = (
        df.groupby(group_cols)
        .agg(
            Best=("best", "min"),
            Worst=("best", "max"),
            Mean=("best", "mean"),
            Std=("best", "std"),
            Best_Gap_Percent=("gap_percent", "min"),
            Mean_Gap_Percent=("gap_percent", "mean"),
            Avg_Runtime=("runtime_seconds", "mean"),
        )
        .reset_index()
    )

    summary["Mean"] = summary["Mean"].round(2)
    summary["Std"] = summary["Std"].fillna(0).round(2)
    summary["Best_Gap_Percent"] = summary["Best_Gap_Percent"].round(2)
    summary["Mean_Gap_Percent"] = summary["Mean_Gap_Percent"].round(2)
    summary["Avg_Runtime"] = summary["Avg_Runtime"].round(2)

    return summary


def _run_job(job):
    kwargs, labels = job
    result = run_ga(**kwargs)
    result.update(labels)
    return add_gap_columns(result, DATASET_CONFIG[kwargs["dataset_name"]]["optimal"])


def run_jobs(jobs, title, workers):
    """Runs a list of (run_ga arguments, extra label columns) in parallel."""
    print(f"\n{title}: {len(jobs)} runs")
    with ProcessPoolExecutor(max_workers=workers) as pool:
        return pd.DataFrame(pool.map(_run_job, jobs))


def make_job(data_dir, dataset_name, seed, er, cr, mr, selection, crossover, mutation, **labels):
    kwargs = {
        "dataset_path": dataset_path(data_dir, dataset_name),
        "dataset_name": dataset_name,
        "seed": seed,
        "population_size": POPULATION_SIZE,
        "elitism_rate": er,
        "crossover_rate": cr,
        "mutation_rate": mr,
        "selection_method": selection["selection_method"],
        "tournament_size": selection["tournament_size"],
        "crossover_method": crossover,
        "mutation_method": mutation,
        "max_iterations": DATASET_CONFIG[dataset_name]["max_iterations"],
    }
    return kwargs, {"selection_label": selection["label"], **labels}


def best_row(summary):
    """Best setting = lowest mean tour length over the seeds (ties: lowest std)."""
    return summary.sort_values(["Mean", "Std"]).iloc[0]


def tune_rates(data_dir, workers):
    """Step 1: 3 x 3 x 3 rate combinations x 5 seeds on berlin52 (135 runs)."""
    start = next(s for s in SELECTION_SETTINGS if s["label"] == "tournament_3")
    jobs = [
        make_job(data_dir, "berlin52", seed, er, cr, mr, start, "ox", "reverse")
        for er in ER_VALUES for cr in CR_VALUES for mr in MR_VALUES for seed in SEEDS
    ]
    raw = run_jobs(jobs, "Step 1 - rate tuning", workers)
    summary = summarize_results(raw, ["elitism_rate", "crossover_rate", "mutation_rate"])
    best = best_row(summary)
    rates = tuple(float(best[c]) for c in ("elitism_rate", "crossover_rate", "mutation_rate"))
    return raw, summary, rates


def compare_selection(data_dir, rates, workers):
    """Step 2: roulette vs. five tournament sizes on berlin52 (30 runs)."""
    jobs = [
        make_job(data_dir, "berlin52", seed, *rates, setting, "ox", "reverse")
        for setting in SELECTION_SETTINGS for seed in SEEDS
    ]
    raw = run_jobs(jobs, "Step 2 - selection operators", workers)
    summary = summarize_results(raw, ["selection_label"])
    label = best_row(summary)["selection_label"]
    return raw, summary, next(s for s in SELECTION_SETTINGS if s["label"] == label)


def compare_operators(data_dir, rates, selection, workers):
    """Step 3a: 5 crossover x 5 mutation operators on berlin52 (125 runs)."""
    jobs = [
        make_job(data_dir, "berlin52", seed, *rates, selection, crossover, mutation)
        for crossover in CROSSOVER_METHODS for mutation in MUTATION_METHODS for seed in SEEDS
    ]
    raw = run_jobs(jobs, "Step 3a - crossover x mutation", workers)
    summary = summarize_results(raw, ["crossover_method", "mutation_method"])
    best = best_row(summary)
    return raw, summary, (best["crossover_method"], best["mutation_method"])


def final_benchmark(data_dir, rates, selection, operators, workers):
    """Step 3b: the chosen setting on all three benchmark instances (15 runs)."""
    jobs = [
        make_job(data_dir, name, seed, *rates, selection, *operators)
        for name in DATASET_CONFIG for seed in SEEDS
    ]
    raw = run_jobs(jobs, "Step 3b - final benchmark", workers)
    summary = summarize_results(raw, ["dataset", "optimal"])
    return raw, summary


def plot_operators(summary, path):
    table = summary.pivot(index="crossover_method", columns="mutation_method", values="Mean_Gap_Percent")
    table = table.loc[CROSSOVER_METHODS, MUTATION_METHODS]
    fig, ax = plt.subplots(figsize=(8, 4.6))
    ax.imshow(np.log10(table), cmap="Blues", aspect="auto")
    ax.set_xticks(range(5), table.columns)
    ax.set_yticks(range(5), table.index)
    middle = np.log10(table.to_numpy()).mean()
    for r in range(5):
        for c in range(5):
            v = table.iat[r, c]
            ax.text(c, r, f"{v:.1f}%", ha="center", va="center",
                    color="white" if np.log10(v) > middle + 0.15 else "black")
    ax.set_xlabel("Mutation")
    ax.set_ylabel("Crossover")
    ax.set_title("Mean gap to the optimum on berlin52 (5 seeds, lower is better)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_best_tours(raw, data_dir, path):
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.8))
    for ax, name in zip(axes, DATASET_CONFIG):
        row = raw[raw["dataset"] == name].sort_values("best").iloc[0]
        tour = [int(c) for c in row["best_tour"].split()]
        xy = load_tsp_data(dataset_path(data_dir, name))[:, 1:3][tour + tour[:1]]
        ax.plot(xy[:, 0], xy[:, 1], "-o", ms=2.5, lw=1, color="#1f4e79")
        ax.set_title(f"{name}: {row['best']:,} (optimum {row['optimal']:,}, gap {row['gap_percent']:.1f}%)",
                     fontsize=10)
        ax.set_xticks([])
        ax.set_yticks([])
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# Settings chosen by the full experiment (used by --final-only)
CHOSEN = {"rates": (0.2, 0.6, 0.1), "selection": "roulette", "operators": ("scx", "centre_inverse")}


def main():
    parser = argparse.ArgumentParser(description="Genetic algorithm experiments for the TSP")
    parser.add_argument("--final-only", action="store_true",
                        help="skip tuning and run only the final benchmark with the chosen settings")
    parser.add_argument("--workers", type=int, default=None, help="number of parallel processes")
    args = parser.parse_args()

    data_dir, results_dir = get_project_paths()

    if args.final_only:
        selection = next(s for s in SELECTION_SETTINGS if s["label"] == CHOSEN["selection"])
        _, summary = final_benchmark(data_dir, CHOSEN["rates"], selection, CHOSEN["operators"], args.workers)
        print(summary.to_string(index=False))
        return

    sheets = {}
    sheets["1_rates_raw"], sheets["1_rates_summary"], rates = tune_rates(data_dir, args.workers)
    print("Chosen elitism / crossover / mutation rates:", rates)

    sheets["2_selection_raw"], sheets["2_selection_summary"], selection = compare_selection(
        data_dir, rates, args.workers)
    print("Chosen selection:", selection["label"])

    sheets["3_operators_raw"], sheets["3_operators_summary"], operators = compare_operators(
        data_dir, rates, selection, args.workers)
    print("Chosen crossover / mutation:", operators)

    sheets["final_raw"], sheets["final_summary"] = final_benchmark(
        data_dir, rates, selection, operators, args.workers)
    print(sheets["final_summary"].to_string(index=False))

    with pd.ExcelWriter(results_dir / "tsp_ga_results.xlsx", engine="openpyxl") as writer:
        for name, table in sheets.items():
            table.to_excel(writer, sheet_name=name, index=False)
    for name in ("1_rates_summary", "2_selection_summary", "3_operators_summary", "final_summary"):
        sheets[name].sort_values(["Mean", "Std"]).to_csv(results_dir / f"{name}.csv", index=False)
    plot_operators(sheets["3_operators_summary"], results_dir / "operator_gaps.png")
    plot_best_tours(sheets["final_raw"], data_dir, results_dir / "best_tours.png")
    print(f"\nResults saved to {results_dir}")


if __name__ == "__main__":
    main()
