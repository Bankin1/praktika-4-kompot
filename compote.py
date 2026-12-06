"""Детерминированная среда для переливания компота."""

from dataclasses import dataclass
from itertools import combinations_with_replacement, product

GLASSES = 4
UNIT_ML = 25
CAPACITY = 8
STEP_REWARD = -1

State = tuple[int, ...]


@dataclass(frozen=True)
class Pour:
    """Порции с одного поднятия и состояние после переливания."""

    source: int
    portions: tuple[int, ...]
    next_state: State


def balanced(state: State) -> bool:
    return all(volume == state[0] for volume in state)


def minimum_lifts(state: State) -> int:
    """Эталон для проверки по числу стаканов с объёмом выше целевого."""
    target = sum(state) // GLASSES
    return sum(volume > target for volume in state)


def pour_choices(state: State) -> tuple[Pour, ...]:
    if balanced(state):
        return ()

    choices_by_successor = {}
    for source, available in enumerate(state):
        spaces = [
            range(1) if index == source
            else range(min(available, CAPACITY - volume) + 1)
            for index, volume in enumerate(state)
        ]
        for portions in product(*spaces):
            poured = sum(portions)
            if not 0 < poured <= available:
                continue
            after = [volume + portion for volume, portion in zip(state, portions)]
            after[source] -= poured
            successor = tuple(sorted(after))
            choices_by_successor.setdefault(
                successor, Pour(source, portions, successor)
            )
    return tuple(choices_by_successor.values())


class Compote:
    """Состояния совпадают с точностью до перестановки одинаковых стаканов."""

    def __init__(self):
        states = combinations_with_replacement(range(CAPACITY + 1), GLASSES)
        self.moves = {
            state: pour_choices(state)
            for state in states if sum(state) % GLASSES == 0
        }
        self.starts = tuple(state for state, moves in self.moves.items() if moves)

    def step(self, state: State, action: int) -> tuple[State, int]:
        return self.moves[state][action].next_state, STEP_REWARD


def state_key(state: State) -> str:
    return ",".join(map(str, state))
