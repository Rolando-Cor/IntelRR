# src/experiments.py
from .ga import run_ga
from .pso import run_pso
from .hybrid import run_hybrid

def benchmark_algorithms(env, runs=5):
    """
    Corre GA, PSO y Híbrido varias veces y retorna estadísticas básicas.
    """
    results = {
        "ga": [],
        "pso": [],
        "hybrid": [],
    }

    for _ in range(runs):
        best_ga, best_ga_fit, _ = run_ga(env)
        best_pso, best_pso_fit, _ = run_pso(env)
        hybrid_res = run_hybrid(env)

        results["ga"].append(best_ga_fit)
        results["pso"].append(best_pso_fit)
        results["hybrid"].append(hybrid_res["best_pso_fit"])

    return results
