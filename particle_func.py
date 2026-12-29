import numpy as np
import matplotlib.pyplot as plt

G = 900
eps = 0.5
substeps = 200

T = np.linspace(0, 100, 1000)
m = np.array([1, 0.1, 0.55, 0.55, 0.2, 2, 1.4, 1.2, 1.2], dtype=float)
pos = np.array([(0, 0), 
                (2, 2), 
                (9, 9), 
                (12, 12), 
                (20, 0), 
                (30, 30), 
                (48, 48),
                (60, 60),
                (70, 70)], dtype=float)
vel = np.array([(0, 0),
                 (2, -2), 
                 (2.5, -2.5), 
                 (4, -4),
                 (0, 10), 
                 (3, -3),
                 (4, -4),
                 (2.5, -2.5),
                 (2, -2)], dtype=float)

print(pos)

def accel(pos):
    diff = pos[None, :, :] - pos[:, None, :]
    dist2 = (diff**2).sum(axis=2) + eps**2
    return G * (diff * (m[None, :] / dist2**2)[:, :, None]).sum(axis=1)

dt = (T[1] - T[0]) / substeps
history = [pos.copy()]
a = accel(pos)

for _ in T[1:]:
    for _ in range(substeps):
        pos += vel * dt + 0.5 * a * dt**2
        a_new = accel(pos)
        vel += 0.5 * (a + a_new) * dt
        a = a_new
    history.append(pos.copy())

system_evolution = np.array(history)

from matplotlib.animation import FuncAnimation

fig, ax = plt.subplots()
ax.set_xlim(-200, 200)
ax.set_ylim(-200, 200)
scatter = ax.scatter([], [], s=100)

def animate(i):
    x = system_evolution[i, :, 0]
    y = system_evolution[i, :, 1]
    scatter.set_offsets(np.column_stack((x, y)))
    scatter.set_sizes(m*10)
    return scatter

plt.grid(True)

ani = FuncAnimation(fig, animate, frames=len(system_evolution), interval=50, blit=True)
plt.show()
