import random
from typing import List, Dict, Tuple

COST_MSG_NORMAL   = 0.1
COST_OPERATION    = 0.01
COST_MEMORY_CELL  = 0.1

MIN_AGENTS   = 5
MAX_AGENTS   = 20
MAX_DEGREE   = 3
REL_EPS      = 0.01
MAX_ITER_SAFE = 5000
FAIL_PROB    = 0.05
FAIL_DURATIONS = (1, 2)
NOISE_FACTOR = 0.10
DELAY_CHOICES = (1, 2)
ALPHA        = 0.25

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
    neigh = [[] for _ in range(num_agents)]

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

def consensus_lvp(values: List[float],
                 neighbours: List[List[int]],
                 stats: Stats) -> Tuple[float, int, float]:

    N = len(values)

    estimate = values[:]

    stats.memory_cells += 2 * N

    true_average = sum(values) / N
    target_error = REL_EPS * true_average

    delayed: List[Tuple[int, int, int, float]] = []
    inboxes: List[List[Tuple[int, float]]] = [[] for _ in range(N)]

    disabled_until = [0] * N

    cur_tick = 0
    iteration = 0

    while True:
        iteration += 1

        for i in range(N):
            if cur_tick >= disabled_until[i]:
                if random.random() < FAIL_PROB:
                    dur = random.choice(FAIL_DURATIONS)
                    disabled_until[i] = cur_tick + dur

        for i in range(N):
            if cur_tick < disabled_until[i]:
                continue

            for nb in neighbours[i]:
                noise = random.uniform(-NOISE_FACTOR, NOISE_FACTOR) * estimate[i]
                payload = estimate[i] + noise

                payload = max(0.0, min(100.0, payload))

                delay = random.choice(DELAY_CHOICES)
                delivery = cur_tick + delay

                delayed.append((delivery, i, nb, payload))

                stats.msg_normal   += 1
                stats.memory_cells += 1

        inboxes = [[] for _ in range(N)]
        still_pending = []
        for (delivery, src, dst, payload) in delayed:
            if delivery == cur_tick:
                inboxes[dst].append((src, payload))
            else:
                still_pending.append((delivery, src, dst, payload))
        delayed = still_pending

        for i in range(N):
            if cur_tick < disabled_until[i]:
                continue

            incoming = inboxes[i]
            if not incoming:
                continue

            total = 0.0
            for _, payload in incoming:
                total += payload
                stats.operations += 1

            avg = total / len(incoming)

            delta = ALPHA * (avg - estimate[i])
            estimate[i] = estimate[i] + delta

            stats.operations += 2

        max_err = max(abs(x - true_average) for x in estimate)
        if max_err <= target_error:
            break

        if iteration >= MAX_ITER_SAFE:
            print("\Превышен безопасный лимит раундов "
                  f"({MAX_ITER_SAFE}). Текущая ошибка = {max_err:.4f}")
            break

        cur_tick += 1

    computed_average = sum(estimate) / N
    return computed_average, iteration, max_err

def main() -> None:
    random.seed()
    stats = Stats()
    N = random.randint(MIN_AGENTS, MAX_AGENTS)

    true_vals = [round(random.uniform(0, 100), 2) for _ in range(N)]
    stats.memory_cells += N

    neighbours = build_random_graph(N)

    computed_avg, used_iters, final_err = consensus_lvp(true_vals, neighbours, stats)

    true_average = sum(true_vals) / N

    cost_msg = stats.msg_normal   * COST_MSG_NORMAL
    cost_ops = stats.operations   * COST_OPERATION
    cost_mem = stats.memory_cells * COST_MEMORY_CELL
    total_cost = cost_msg + cost_ops + cost_mem

    print("\Текущая случайная конфигурация:")
    print(f"Количество агентов: {N}")
    print(f"Исходные значения: {true_vals}")
    print(f"Топология (список соседей): { {i: neighbours[i] for i in range(N)} }")

    print("\Результат:")
    print(f"Истинный средний: {true_average:.4f}")
    print(f"Вычисленное среднее: {computed_avg:.4f}")
    rel_err = abs(computed_avg - true_average) / true_average
    print(f"Относительная ошибка: {rel_err:.4%}")
    print(f"Число выполненных раундов: {used_iters}")
    print(f"Последняя абсолютная ошибка: {final_err:.4f}")

    print("\Расход ресурсов:")
    print(f"Обычных сообщений: {stats.msg_normal}"
          f" (стоимость = {cost_msg:.2f})")
    print(f"Арифметических операций: {stats.operations}"
          f" (стоимость = {cost_ops:.2f})")
    print(f"Ячеек памяти (все скаляры): {stats.memory_cells}"
          f" (стоимость = {cost_mem:.2f})")
    print(f"Итоговая стоимость: {total_cost:.2f}")

if __name__ == "__main__":
    main()