import random
from typing import List, Dict

COST_MSG_NORMAL   = 0.1
COST_OPERATION    = 0.01
COST_MEMORY_CELL  = 0.1

MIN_AGENTS   = 5
MAX_AGENTS   = 20
MAX_DEGREE   = 3
REL_EPS      = 0.01
MAX_ITER_SAFE = 40000

class Stats:
    def __init__(self):
        self.msg_normal   = 0
        self.operations   = 0
        self.memory_cells = 0

    def total_cost(self) -> float:
        return (self.msg_normal   * COST_MSG_NORMAL +
                self.operations   * COST_OPERATION +
                self.memory_cells * COST_MEMORY_CELL)

def build_random_graph(num_agents: int) -> List[List[int]]:
    """
    Возвращает список соседей для каждого узла.
    Гарантирует связность (цепочка + случайные рёбра, степень ≤ MAX_DEGREE).
    """
    neigh = [[] for _ in range(num_agents)]

    # линейная цепочка гарантирует, что граф связан
    for i in range(num_agents - 1):
        neigh[i].append(i + 1)
        neigh[i + 1].append(i)

    for i in range(num_agents):
        possible = [j for j in range(num_agents)
                    if j != i and j not in neigh[i]]
        capacity = MAX_DEGREE - len(neigh[i])
        if capacity > 0 and possible:
            max_allowed = min(capacity, len(possible))
            extra = random.randint(0, max_allowed)
            for nb in random.sample(possible, extra):
                neigh[i].append(nb)
                neigh[nb].append(i)
    return neigh

def consensus_average(values: List[float],
                     neighbours: List[List[int]],
                     stats: Stats) -> float:
    N = len(values)

    estimate = values[:]

    stats.memory_cells += 2 * N

    true_average = sum(values) / N
    target_error = REL_EPS * true_average

    iteration = 0
    while True:
        iteration += 1

        msgs_this_round = sum(len(nb) for nb in neighbours)
        stats.msg_normal   += msgs_this_round
        stats.memory_cells += msgs_this_round

        new_estimate = [0.0] * N
        for i in range(N):
            total = estimate[i]
            ops   = 0
            for nb in neighbours[i]:
                total += estimate[nb]
                ops   += 1
            cnt = 1 + len(neighbours[i])
            new_estimate[i] = total / cnt
            ops += 1
            stats.operations += ops

        estimate = new_estimate

        max_err = max(abs(x - true_average) for x in estimate)
        if max_err <= target_error:
            break

        if iteration >= MAX_ITER_SAFE:
            print("Превышен безопасный лимит раундов "
                  f"({MAX_ITER_SAFE}). Текущая ошибка = {max_err:.4f}")
            break

    return sum(estimate) / N, iteration, max_err

def main() -> None:
    random.seed()

    stats = Stats()

    N = random.randint(MIN_AGENTS, MAX_AGENTS)

    values = [round(random.uniform(0, 100), 2) for _ in range(N)]
    stats.memory_cells += N

    neighbours = build_random_graph(N)

    computed_average, used_iterations, final_err = consensus_average(
        values, neighbours, stats
    )

    true_average = sum(values) / N

    cost_messages = stats.msg_normal   * COST_MSG_NORMAL
    cost_ops      = stats.operations   * COST_OPERATION
    cost_mem      = stats.memory_cells * COST_MEMORY_CELL
    total_cost    = cost_messages + cost_ops + cost_mem

    print("Текущая случайная конфигурация:")
    print(f"Количество агентов: {N}")
    print(f"Исходные значения: {values}")
    print(f"Топология (список соседей): { {i: neighbours[i] for i in range(N)} }")

    print("\Результат:")
    print(f"Истинное среднее: {true_average:.4f}")
    print(f"Вычисленное среднее: {computed_average:.4f}")
    rel_err = abs(computed_average - true_average) / true_average
    print(f"Относительная ошибка: {rel_err:.4%}")
    print(f"Число выполненных раундов: {used_iterations}")

    print("\Расход ресурсов:")
    print(f"Обычных сообщений: {stats.msg_normal}"
          f" (стоимость = {cost_messages:.2f})")
    print(f"Арифметических операций: {stats.operations}"
          f" (стоимость = {cost_ops:.2f})")
    print(f"Ячеек памяти: {stats.memory_cells}"
          f" (стоимость = {cost_mem:.2f})")
    print(f"Итоговая стоимость: {total_cost:.2f}")

if __name__ == "__main__":
    main()