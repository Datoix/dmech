import matplotlib.animation as animation
import matplotlib.pyplot as plt
import numpy as np

from dmech.graphics.base import AnimationView


class Animator:
    def __init__(self, t_eval: np.ndarray, view: AnimationView):
        self.t_eval = t_eval
        self.view = view
        self.fig, self.ax = plt.subplots(figsize=view.figsize)
        view.setup(self.ax)

    def _tick(self, frame: int):
        return self.view.update(frame)

    def run(self, show: bool = True) -> animation.FuncAnimation:
        ani = animation.FuncAnimation(
            self.fig, self._tick, frames=len(self.t_eval),
            interval=1000 / self.view.fps, blit=True,
        )
        if show:
            plt.show()
        return ani
