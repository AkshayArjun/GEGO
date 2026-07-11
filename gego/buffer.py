from core import MacroAction
from typing import List, Tuple

class TrajectoryBuffer:
    """
    Unrolls MacroActions into discrete 10Hz (or profile specific) control chunks.
    Maintains a queue of immediate motor commands.
    """
    def __init__(self, hz: int):
        self.hz = hz
        self.dt = 1.0 / hz
        self.queue: List[Tuple[float, float]] = [] # list of [v, omega]

    def add_macro_actions(self, actions: List[MacroAction]):
        for action in actions:
            # Calculate how many control ticks this macro action lasts
            ticks = int(action.duration * self.hz)
            for _ in range(ticks):
                self.queue.append((action.v, action.omega))

    def pop_next_command(self) -> Tuple[float, float]:
        if not self.queue:
            return (0.0, 0.0) # Safe fallback if buffer starves
        return self.queue.pop(0)

    def remaining_seconds(self) -> float:
        return len(self.queue) * self.dt
