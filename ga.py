# src/ga.py
import random

def init_population(env, pop_size):
    """
    Genera una población inicial aleatoria.
    Cada individuo es una lista de tamaño num_vms con índices de servidor.
    """
    num_vms = env.get_num_vms()
    num_servers = env.get_num_servers()
    population = []

    for _ in range(pop_size):
        individual = [random.randint(0, num_servers - 1) for _ in range(num_vms)]
        population.append(individual)

    return population


def evaluate_population(env, population):
    """Devuelve una lista de fitness (objetivo) para cada individuo."""
    return [env.evaluate(ind) for ind in population]


def tournament_selection(population, fitnesses, k=3):
    """
    Selección por torneo: elige k individuos al azar y devuelve el mejor (mínimo fitness).
    """
    selected_indices = random.sample(range(len(population)), k)
    best_idx = min(selected_indices, key=lambda i: fitnesses[i])
    return population[best_idx]


def one_point_crossover(parent1, parent2):
    """
    Cruce de un punto. Devuelve dos hijos.
    """
    if len(parent1) != len(parent2):
        raise ValueError("Los padres tienen distinta longitud.")

    n = len(parent1)
    if n < 2:
        return parent1[:], parent2[:]

    point = random.randint(1, n - 1)
    child1 = parent1[:point] + parent2[point:]
    child2 = parent2[:point] + parent1[point:]
    return child1, child2


def mutation(individual, mutation_rate, num_servers):
    """
    Mutación: cada gen tiene probabilidad mutation_rate de cambiar a otro servidor aleatorio.
    """
    new_ind = individual[:]
    for i in range(len(new_ind)):
        if random.random() < mutation_rate:
            new_ind[i] = random.randint(0, num_servers - 1)
    return new_ind


def run_ga(
    env,
    pop_size=50,
    generations=50,
    crossover_rate=0.8,
    mutation_rate=0.1,
    tournament_k=3,
    elitism=True,
):
    """
    Ejecuta el algoritmo genético.
    Retorna: best_individual, best_fitness, history
    history: dict con listas 'best' y 'mean' por generación.
    """
    population = init_population(env, pop_size)
    num_servers = env.get_num_servers()

    history_best = []
    history_mean = []

    best_global = None
    best_global_fitness = float("inf")

    for gen in range(generations):
        fitnesses = evaluate_population(env, population)

        # Estadísticas
        best_idx = min(range(len(population)), key=lambda i: fitnesses[i])
        gen_best = population[best_idx]
        gen_best_fitness = fitnesses[best_idx]
        gen_mean = sum(fitnesses) / len(fitnesses)

        history_best.append(gen_best_fitness)
        history_mean.append(gen_mean)

        if gen_best_fitness < best_global_fitness:
            best_global_fitness = gen_best_fitness
            best_global = gen_best[:]

        # Crear nueva población
        new_population = []

        # Elitismo: conservar el mejor
        if elitism:
            new_population.append(gen_best[:])

        # Rellenar el resto
        while len(new_population) < pop_size:
            parent1 = tournament_selection(population, fitnesses, k=tournament_k)
            parent2 = tournament_selection(population, fitnesses, k=tournament_k)

            if random.random() < crossover_rate:
                child1, child2 = one_point_crossover(parent1, parent2)
            else:
                child1, child2 = parent1[:], parent2[:]

            child1 = mutation(child1, mutation_rate, num_servers)
            child2 = mutation(child2, mutation_rate, num_servers)

            new_population.append(child1)
            if len(new_population) < pop_size:
                new_population.append(child2)

        population = new_population

    history = {
        "best": history_best,
        "mean": history_mean,
    }

    return best_global, best_global_fitness, history
