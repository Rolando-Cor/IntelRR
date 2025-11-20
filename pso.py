# src/pso.py
import random
import copy

def _random_solution(env):
    num_vms = env.get_num_vms()
    num_servers = env.get_num_servers()
    return [random.randint(0, num_servers - 1) for _ in range(num_vms)]


def _clamp_position(pos, num_servers):
    """
    Convierte una lista de floats en enteros válidos [0, num_servers-1].
    """
    new_pos = []
    for x in pos:
        idx = int(round(x))
        idx = max(0, min(num_servers - 1, idx))
        new_pos.append(idx)
    return new_pos


def run_pso(
    env,
    swarm_size=30,
    iterations=50,
    w=0.7,
    c1=1.5,
    c2=1.5,
    initial_solutions=None,
):
    """
    PSO discreto (adaptado): posición es flotante pero se redondea a enteros para evaluar.
    Retorna: best_global, best_global_fitness, history (lista de mejores por iteración)
    """
    num_vms = env.get_num_vms()
    num_servers = env.get_num_servers()

    swarm = []
    history_best = []

    # Inicializar partículas
    for i in range(swarm_size):
        if initial_solutions and i < len(initial_solutions):
            pos_int = initial_solutions[i][:]
            pos = [float(x) for x in pos_int]
        else:
            pos_int = _random_solution(env)
            pos = [float(x) for x in pos_int]

        # velocidad inicial en pequeño rango
        vel = [random.uniform(-1, 1) for _ in range(num_vms)]
        fitness = env.evaluate(pos_int)

        particle = {
            "position": pos,
            "velocity": vel,
            "best_pos": pos[:],
            "best_fitness": fitness,
        }
        swarm.append(particle)

    # Mejor global
    best_global_particle = min(swarm, key=lambda p: p["best_fitness"])
    best_global_pos = best_global_particle["best_pos"][:]
    best_global_fitness = best_global_particle["best_fitness"]

    for it in range(iterations):
        for particle in swarm:
            pos = particle["position"]
            vel = particle["velocity"]
            pbest = particle["best_pos"]

            # Actualización de velocidad/posición
            for d in range(num_vms):
                r1 = random.random()
                r2 = random.random()
                vel[d] = (
                    w * vel[d]
                    + c1 * r1 * (pbest[d] - pos[d])
                    + c2 * r2 * (best_global_pos[d] - pos[d])
                )
                pos[d] = pos[d] + vel[d]

            # Evaluar con posición discreta (redondeada)
            pos_int = _clamp_position(pos, num_servers)
            fitness = env.evaluate(pos_int)

            # Actualizar mejor personal
            if fitness < particle["best_fitness"]:
                particle["best_fitness"] = fitness
                particle["best_pos"] = pos[:]  # guardamos versión flotante

            # Actualizar mejor global
            if fitness < best_global_fitness:
                best_global_fitness = fitness
                best_global_pos = pos[:]

        history_best.append(best_global_fitness)

    # Convertir mejor global flotante a entero válido
    best_solution_int = _clamp_position(best_global_pos, num_servers)
    return best_solution_int, best_global_fitness, {"best": history_best}
