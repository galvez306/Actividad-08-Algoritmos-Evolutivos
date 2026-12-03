
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import json


# ============================================================
# 1. CONFIGURACIÓN DEL EXPERIMENTO
# ============================================================

OUTPUT_DIR = Path(__file__).resolve().parent

LOWER_LIMITS = np.array([50, 150, 2, 10])
UPPER_LIMITS = np.array([150, 250, 10, 60])

BASELINE = np.array([274.15, 457])

PARTICLES = 64
ITERATIONS = 180
SEEDS = range(2026, 2031)

INERTIA = 0.7298
COGNITIVE = 1.49
SOCIAL = 1.49

CROSSOVER_RATE = 0.20
MUTATION_RATE = 0.05


# ============================================================
# 2. MODELO MATEMÁTICO
# ============================================================

def evaluate_solutions(solutions):
    """
    Evalúa cada solución y calcula:

    - Energía.
    - Tiempo de procesamiento.
    - Penalización por incumplimiento de restricciones.
    """

    velocity, temperature, pressure, treatment = solutions.T

    h = 600 / velocity + treatment / 60 + 0.2

    quality = (
        0.35 * (temperature - 150) / 100
        + 0.25 * (pressure - 2) / 8
        + 0.40 * (treatment - 10) / 50
    )

    energy = (
        8
        + 0.0018 * velocity**2
        + 0.09 * (temperature - 150)
        + 0.7 * (pressure - 2)
    ) * h + 0.035 * (temperature - 150)

    time = 60 * h

    objectives = np.column_stack((energy, time))

    penalty = (
        np.maximum(0, 0.55 - quality)
        + np.maximum(0, velocity - 80 - 70 * quality) / 70
    )

    return objectives, penalty


# ============================================================
# 3. FUNCIONES AUXILIARES
# ============================================================

def normalize_solutions(solutions):
    """
    Convierte las variables a un rango entre 0 y 1.
    """

    return (solutions - LOWER_LIMITS) / (
        UPPER_LIMITS - LOWER_LIMITS
    )


def denormalize_solutions(solutions):
    """
    Regresa las variables a sus unidades originales.
    """

    return LOWER_LIMITS + solutions * (
        UPPER_LIMITS - LOWER_LIMITS
    )


def dominates(objective_a, objective_b):
    """
    Determina si una solución domina a otra.

    Una solución domina cuando:
    - No es peor en ningún objetivo.
    - Es estrictamente mejor en al menos uno.
    """

    return (
        np.all(objective_a <= objective_b, axis=1)
        & np.any(objective_a < objective_b, axis=1)
    )


# ============================================================
# 4. ARCHIVO DE SOLUCIONES NO DOMINADAS
# ============================================================

def create_archive(solutions):
    """
    Construye el frente de Pareto.

    Primero elimina las soluciones que incumplen
    las restricciones y posteriormente conserva
    las soluciones no dominadas.
    """

    objectives, penalties = evaluate_solutions(solutions)

    # Conservar únicamente soluciones factibles.
    valid_indices = np.where(penalties <= 1e-10)[0]

    if len(valid_indices) == 0:
        return np.empty((0, 4))

    valid_objectives = objectives[valid_indices]

    # Ordenar por energía y después por tiempo.
    order = np.lexsort((
        valid_objectives[:, 1],
        valid_objectives[:, 0]
    ))

    sorted_indices = valid_indices[order]

    archive_indices = []
    best_time = np.inf

    # Eliminar soluciones dominadas.
    for index in sorted_indices:

        current_time = objectives[index, 1]

        if current_time < best_time:
            archive_indices.append(index)
            best_time = current_time

    return solutions[archive_indices]


# ============================================================
# 5. CÁLCULO DEL HIPERVOLUMEN
# ============================================================

def calculate_hypervolume(solutions):
    """
    Calcula el hipervolumen normalizado del frente
    de Pareto utilizando un punto de referencia fijo.
    """

    objectives, _ = evaluate_solutions(solutions)

    if len(objectives) == 0:
        return 0

    normalized = objectives / BASELINE

    # Ordenar las soluciones por energía.
    normalized = normalized[
        np.argsort(normalized[:, 0])
    ]

    reference_energy = 1.2
    reference_time = 1.4

    previous_time = reference_time
    hypervolume = 0

    for energy, time in normalized:

        if energy < reference_energy and time < previous_time:

            area = (
                (reference_energy - energy)
                * (previous_time - time)
            )

            hypervolume += area
            previous_time = time

    return hypervolume


# ============================================================
# 6. OPERADORES GENÉTICOS
# ============================================================

def crossover(particles, personal_best, random):
    """
    Realiza cruzamiento aritmético entre partículas
    y soluciones personales anteriores.
    """

    mask = random.random(len(particles)) < CROSSOVER_RATE

    alpha = random.random((len(particles), 1))

    shuffled = personal_best[random.permutation(len(particles))]

    children = (
        alpha * particles
        + (1 - alpha) * shuffled
    )

    particles[mask] = children[mask]

    return particles


def mutate(particles, random):
    """
    Aplica mutación gaussiana a determinadas variables.
    """

    mask = random.random(particles.shape) < MUTATION_RATE

    noise = random.normal(0, 0.05, particles.shape)

    particles += mask * noise

    return np.clip(particles, 0, 1)


# ============================================================
# 7. ALGORITMO MOPSO
# ============================================================

def run_mopso(seed):
    """
    Ejecuta una corrida independiente del algoritmo MOPSO.
    """

    random = np.random.default_rng(seed)

    # Inicialización de partículas.
    positions = random.random((PARTICLES, 4))

    velocities = np.zeros_like(positions)

    personal_best = positions.copy()

    archive = create_archive(
        denormalize_solutions(positions)
    )

    history = [calculate_hypervolume(archive)]

    # --------------------------------------------------------
    # Ciclo principal de optimización
    # --------------------------------------------------------

    for iteration in range(ITERATIONS):

        # Seleccionar líderes aleatorios del archivo.
        if len(archive) > 0:

            leaders = normalize_solutions(
                archive[
                    random.integers(len(archive), size=PARTICLES)
                ]
            )

        else:
            leaders = personal_best.copy()

        # Actualizar velocidad de las partículas.
        velocities = (
            INERTIA * velocities
            + COGNITIVE * random.random(positions.shape)
            * (personal_best - positions)
            + SOCIAL * random.random(positions.shape)
            * (leaders - positions)
        )

        # Actualizar posiciones.
        new_positions = np.clip(
            positions + velocities,
            0,
            1
        )

        # Aplicar cruzamiento y mutación.
        new_positions = crossover(
            new_positions,
            personal_best,
            random
        )

        new_positions = mutate(
            new_positions,
            random
        )

        # Evaluar soluciones nuevas y anteriores.
        new_objectives, new_penalties = evaluate_solutions(
            denormalize_solutions(new_positions)
        )

        old_objectives, old_penalties = evaluate_solutions(
            denormalize_solutions(personal_best)
        )

        # Comparar dominancia.
        new_dominates = dominates(
            new_objectives,
            old_objectives
        )

        old_dominates = dominates(
            old_objectives,
            new_objectives
        )

        # Decidir qué soluciones conservar.
        update = (
            (new_penalties < old_penalties)
            | (
                (new_penalties == old_penalties)
                & (
                    new_dominates
                    | (
                        ~old_dominates
                        & (random.random(PARTICLES) < 0.5)
                    )
                )
            )
        )

        personal_best[update] = new_positions[update]

        positions = new_positions

        # Actualizar archivo de Pareto.
        archive = create_archive(
            np.vstack((
                archive,
                denormalize_solutions(positions)
            ))
        )

        # Registrar evolución del hipervolumen.
        history.append(
            calculate_hypervolume(archive)
        )

    return archive, history


# ============================================================
# 8. ANÁLISIS DE RESULTADOS
# ============================================================

def select_representative_solutions(archive):
    """
    Selecciona tres soluciones representativas:

    - Menor consumo energético.
    - Mejor equilibrio entre objetivos.
    - Menor tiempo de procesamiento.
    """

    objectives, _ = evaluate_solutions(archive)

    normalized = objectives / BASELINE

    energy_index = np.argmin(objectives[:, 0])

    balanced_index = np.argmin(
        normalized.mean(axis=1)
    )

    time_index = np.argmin(objectives[:, 1])

    indices = [
        energy_index,
        balanced_index,
        time_index
    ]

    rows = []

    for index in indices:

        velocity, temperature, pressure, treatment = archive[index]

        quality = (
            0.35 * (temperature - 150) / 100
            + 0.25 * (pressure - 2) / 8
            + 0.40 * (treatment - 10) / 50
        )

        energy, time = objectives[index]

        balance = normalized[index].mean()

        rows.append([
            velocity,
            temperature,
            pressure,
            treatment,
            quality,
            energy,
            time,
            balance
        ])

    return rows


# ============================================================
# 9. EXPORTACIÓN DE RESULTADOS
# ============================================================

def export_results(archive, runs):

    objectives, _ = evaluate_solutions(archive)

    # Exportar frente de Pareto.
    np.savetxt(
        OUTPUT_DIR / "frente.csv",
        np.column_stack((archive, objectives)),
        delimiter=",",
        header="v,temperatura,presion,tratamiento,E,T",
        comments=""
    )

    # Estadísticas de cada corrida.
    statistics = []

    for archive_run, history in runs:

        minimum = evaluate_solutions(archive_run)[0].min(axis=0)

        statistics.append([
            len(archive_run),
            history[0],
            history[-1],
            *minimum
        ])

    # Construir archivo JSON.
    results = {
        "rows": select_representative_solutions(archive),
        "stats": statistics,
        "count": len(archive)
    }

    with open(OUTPUT_DIR / "resultados.json", "w") as file:

        json.dump(
            results,
            file,
            indent=2
        )


# ============================================================
# 10. VISUALIZACIÓN
# ============================================================

def plot_pareto(archive):

    objectives, _ = evaluate_solutions(archive)

    plt.figure(figsize=(9, 6))

    plt.scatter(
        objectives[:, 1],
        objectives[:, 0],
        s=15,
        label="MOPSO híbrido"
    )

    plt.scatter(
        BASELINE[1],
        BASELINE[0],
        marker="D",
        s=70,
        label="Base"
    )

    plt.scatter(
        457,
        274.15,
        marker="x",
        label="Referencia"
    )

    plt.xlabel("Tiempo (min)")
    plt.ylabel("Energía (kWh)")

    plt.title("Frente de Pareto")

    plt.grid(alpha=0.25)
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "pareto.png",
        dpi=180
    )

    plt.close()


def plot_hypervolume(runs):

    plt.figure(figsize=(9, 6))

    for seed, (_, history) in zip(SEEDS, runs):

        plt.plot(
            history,
            label=f"Semilla {seed}"
        )

    plt.xlabel("Iteración")
    plt.ylabel("Hipervolumen normalizado")

    plt.title("Convergencia del algoritmo MOPSO")

    plt.grid(alpha=0.25)
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "hv.png",
        dpi=180
    )

    plt.close()


# ============================================================
# 11. PROGRAMA PRINCIPAL
# ============================================================

def main():

    print("Iniciando optimización MOPSO...\n")

    runs = []

    # Ejecutar cinco experimentos independientes.
    for seed in SEEDS:

        print(f"Ejecutando semilla {seed}...")

        archive, history = run_mopso(seed)

        runs.append((archive, history))

        print(
            f"  Soluciones encontradas: {len(archive)}"
        )

        print(
            f"  Hipervolumen final: {history[-1]:.6f}\n"
        )

    # Unificar los resultados de todas las corridas.
    complete_archive = np.vstack([
        archive for archive, history in runs
    ])

    final_archive = create_archive(complete_archive)

    # Exportar resultados.
    export_results(final_archive, runs)

    # Generar gráficas.
    plot_pareto(final_archive)
    plot_hypervolume(runs)

    print("--------------------------------")
    print("OPTIMIZACIÓN FINALIZADA")
    print("--------------------------------")

    print(f"Soluciones Pareto: {len(final_archive)}")

    print("Archivos generados:")
    print("- frente.csv")
    print("- resultados.json")
    print("- pareto.png")
    print("- hv.png")


if __name__ == "__main__":
    main()

