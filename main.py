# main.py
from model import CloudEnvironment
from ga import run_ga
from pso import run_pso
from hybrid import run_hybrid


def build_example_environment():
    # Servidores de ejemplo
    servers = [
        {"cpu_cap": 32, "ram_cap": 64, "power_idle": 80, "power_max": 200},
        {"cpu_cap": 32, "ram_cap": 64, "power_idle": 80, "power_max": 200},
        {"cpu_cap": 16, "ram_cap": 32, "power_idle": 50, "power_max": 150},
    ]

    # VMs de ejemplo
    vms = [
        {"cpu_demand": 4, "ram_demand": 8, "load": 1.0},
        {"cpu_demand": 8, "ram_demand": 16, "load": 1.5},
        {"cpu_demand": 6, "ram_demand": 12, "load": 1.2},
        {"cpu_demand": 2, "ram_demand": 4, "load": 0.8},
        {"cpu_demand": 10, "ram_demand": 20, "load": 1.8},
        {"cpu_demand": 4, "ram_demand": 8, "load": 1.1},
        {"cpu_demand": 6, "ram_demand": 12, "load": 1.3},
        {"cpu_demand": 2, "ram_demand": 4, "load": 0.9},
    ]

    env = CloudEnvironment(servers, vms, alpha=0.7, beta=0.3)
    return env


def print_solution(env, solution, fitness, title):
    print(f"\n=== {title} ===")
    print(f"Fitness (menor es mejor): {fitness:.4f}")
    print("Asignación VM -> Servidor:")
    for i, s in enumerate(solution):
        print(f"  VM {i} -> Servidor {s}")


if __name__ == "__main__":
    env = build_example_environment()

    # GA
    best_ga, best_ga_fit, hist_ga = run_ga(env, pop_size=40, generations=40)
    print_solution(env, best_ga, best_ga_fit, "Resultado GA")

    # PSO
    best_pso, best_pso_fit, hist_pso = run_pso(env, swarm_size=30, iterations=40)
    print_solution(env, best_pso, best_pso_fit, "Resultado PSO")

    # Híbrido
    hybrid_res = run_hybrid(env, ga_generations=25, pso_iterations=25)
    print_solution(env, hybrid_res["best_ga"], hybrid_res["best_ga_fit"], "Mejor solución GA (en híbrido)")
    print_solution(env, hybrid_res["best_pso"], hybrid_res["best_pso_fit"], "Mejor solución Híbrido (GA+PSO)")

    # Si quieres, también puedes imprimir los historiales:
    # print("Historial GA (best):", hist_ga["best"])
    # print("Historial PSO (best):", hist_pso["best"])
