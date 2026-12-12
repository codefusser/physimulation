import numpy as np
import matplotlib.pyplot as plt

# Charges: (x, y, q_microC)
charges = [
    (-2.5, 0.0, 5.0),
    (2.5, 0.0, -5.0),
]
k = 8.98755e9  # N*m^2/C^2

def e_field(x, y):
    ex, ey = 0.0, 0.0
    for cx, cy, q_uc in charges:
        q = q_uc * 1e-6
        dx, dy = x - cx, y - cy
        r2 = dx * dx + dy * dy
        if r2 < 1e-4:
            return 0.0, 0.0, 0.0
        r = np.sqrt(r2)
        factor = k * q / (r2 * r)
        ex += factor * dx
        ey += factor * dy
    mag = np.hypot(ex, ey)
    if mag == 0.0:
        return 0.0, 0.0, 0.0
    return ex / mag, ey / mag, mag

def rk4_step(x, y, h, sign=1.0):
    ux1, uy1, _ = e_field(x, y)
    if ux1 == 0.0 and uy1 == 0.0:
        return None
    k1x, k1y = sign * ux1, sign * uy1

    ux2, uy2, _ = e_field(x + 0.5 * h * k1x, y + 0.5 * h * k1y)
    k2x, k2y = sign * ux2, sign * uy2

    ux3, uy3, _ = e_field(x + 0.5 * h * k2x, y + 0.5 * h * k2y)
    k3x, k3y = sign * ux3, sign * uy3

    ux4, uy4, _ = e_field(x + h * k3x, y + h * k3y)
    k4x, k4y = sign * ux4, sign * uy4

    nx = x + (h / 6.0) * (k1x + 2 * k2x + 2 * k3x + k4x)
    ny = y + (h / 6.0) * (k1y + 2 * k2y + 2 * k3y + k4y)
    return nx, ny

fig, ax = plt.subplots(figsize=(7, 5))
bounds = (-6.0, 6.0, -4.5, 4.5)
step_size = 0.05
max_steps = 800
n_seeds = 16

for cx, cy, q_uc in charges:
    if q_uc == 0:
        continue
    sign = 1.0 if q_uc > 0 else -1.0
    for i in range(n_seeds):
        theta = 2.0 * np.pi * i / n_seeds
        px, py = cx + 0.15 * np.cos(theta), cy + 0.15 * np.sin(theta)
        xs, ys = [px], [py]
        for _ in range(max_steps):
            nxt = rk4_step(px, py, step_size, sign=sign)
            if nxt is None:
                break
            px, py = nxt
            if not (bounds[0] <= px <= bounds[1] and bounds[2] <= py <= bounds[3]):
                break
            # Stop near opposite-sign charges
            hit_target = False
            for tx, ty, tq in charges:
                if tq * q_uc < 0 and np.hypot(px - tx, py - ty) < 0.15:
                    hit_target = True
                    break
            xs.append(px)
            ys.append(py)
            if hit_target:
                break
        ax.plot(xs, ys, color="#2563eb", lw=1.2)
        if len(xs) > 10:
            mid = len(xs) // 2
            ax.annotate(
                "",
                xy=(xs[mid + 1], ys[mid + 1]),
                xytext=(xs[mid], ys[mid]),
                arrowprops=dict(arrowstyle="->", color="#2563eb", lw=1.2),
            )

for cx, cy, q_uc in charges:
    color = "#dc2626" if q_uc > 0 else ("#1d4ed8" if q_uc < 0 else "#6b7280")
    ax.scatter([cx], [cy], s=180, color=color, zorder=5)
    ax.text(cx, cy + 0.35, f"{q_uc:+.1f} µC", ha="center", fontsize=9)

ax.set_xlim(bounds[0], bounds[1])
ax.set_ylim(bounds[2], bounds[3])
ax.set_aspect("equal")
ax.set_xlabel("x (m)")
ax.set_ylabel("y (m)")
ax.set_title("Two-Charge Electric Field Lines")
plt.tight_layout()
plt.show()
