# src/hybrid.py
from ga import run_ga
from pso import run_pso

def run_hybrid(
    env,
    ga_generations=30,
    ga_pop_size=40,
    pso_iterations=30,
    pso_swarm_size=30,
    top_k_for_pso=10,
):
    """
    Estrategia híbrida:
    1. Ejecuta GA durante ga_generations.
    2. Toma las top_k_for_pso mejores soluciones.
    3. Inicializa PSO con esas soluciones.
    """

    # 1. GA
    best_ga, best_ga_fit, hist_ga = run_ga(
        env,
        pop_size=ga_pop_size,
        generations=ga_generations,
    )

    # Para inicializar PSO, podríamos necesitar más soluciones.
    # Por simplicidad, volvemos a correr GA corto solo para obtener población
    # de donde sacar top_k; o podrías modificar run_ga para regresar población final.
    # Aquí hacemos un pequeño truco: reusamos run_ga pero con pocas gens y luego
    # construimos las top_k.
    # --- Versión sencilla: usar solo la mejor GA como inicial ---
    initial_solutions = [best_ga[:] for _ in range(top_k_for_pso)]

    # 2. PSO
    best_pso, best_pso_fit, hist_pso = run_pso(
        env,
        swarm_size=pso_swarm_size,
        iterations=pso_iterations,
        initial_solutions=initial_solutions,
    )

    result = {
        "best_ga": best_ga,
        "best_ga_fit": best_ga_fit,
        "hist_ga": hist_ga,
        "best_pso": best_pso,
        "best_pso_fit": best_pso_fit,
        "hist_pso": hist_pso,
    }
    return result
