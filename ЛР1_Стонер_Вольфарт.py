# -*- coding: utf-8 -*-
"""
Лабораторная работа №1
Моделирование процессов перемагничивания и астроиды Стонера–Вольфарта
однодоменной ферромагнитной наночастицы.

Установка библиотек:
    pip install numpy matplotlib

После запуска программа:
1) строит петли гистерезиса для theta = 0, 30, 60, 90 градусов;
2) строит астроиду Стонера–Вольфарта;
3) строит зависимость критического поля hcrit(theta);
4) сохраняет рисунки в папку lab1_results.
"""

from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

H_MAX = 2.0
N_H = 801
N_PHI = 6000

OUTPUT_DIR = Path(__file__).with_name("lab1_results")
OUTPUT_DIR.mkdir(exist_ok=True)


def energy(phi, h, theta):
    """e(phi) = 1/2*sin^2(phi) - h*cos(theta - phi)."""
    return 0.5 * np.sin(phi) ** 2 - h * np.cos(theta - phi)


def d2_energy(phi, h, theta):
    """d2e/dphi2 = cos(2phi) + h*cos(theta - phi)."""
    return np.cos(2.0 * phi) + h * np.cos(theta - phi)


def magnetization(phi, theta):
    """m = cos(theta - phi)."""
    return np.cos(theta - phi)


def angular_distance(a, b):
    """Минимальное угловое расстояние с учетом периодичности 2*pi."""
    return np.abs(np.angle(np.exp(1j * (a - b))))


def stable_minima(h, theta, n_phi=N_PHI):
    """
    Численный поиск устойчивых локальных минимумов энергии.
    Устойчивость проверяется условием d2e/dphi2 > 0.
    """
    phi_grid = np.linspace(-np.pi, np.pi, n_phi, endpoint=False)
    e = energy(phi_grid, h, theta)

    e_prev = np.roll(e, 1)
    e_next = np.roll(e, -1)

    mask = (
        (e <= e_prev)
        & (e <= e_next)
        & ((e < e_prev) | (e < e_next))
    )

    candidates = phi_grid[mask]

    if candidates.size == 0:
        candidates = np.array([phi_grid[np.argmin(e)]])

    stable = candidates[d2_energy(candidates, h, theta) > -1e-6]

    if stable.size == 0:
        stable = candidates

    return stable


def trace_branch(h_values, theta):
    """
    Непрерывно отслеживает локальный минимум энергии.
    При исчезновении текущего минимума происходит скачок на новую ветвь.
    """
    previous_phi = theta if h_values[0] >= 0 else theta + np.pi
    phi_values = []

    for h in h_values:
        minima = stable_minima(h, theta)
        distances = angular_distance(minima, previous_phi)
        current_phi = minima[np.argmin(distances)]

        phi_values.append(current_phi)
        previous_phi = current_phi

    phi_values = np.asarray(phi_values)
    m_values = magnetization(phi_values, theta)

    return phi_values, m_values


def plot_hysteresis():
    angles_deg = [0, 30, 60, 90]
    h_down = np.linspace(H_MAX, -H_MAX, N_H)
    h_up = np.linspace(-H_MAX, H_MAX, N_H)

    fig, ax = plt.subplots(figsize=(9, 7))

    for angle_deg in angles_deg:
        theta = np.deg2rad(angle_deg)

        _, m_down = trace_branch(h_down, theta)
        _, m_up = trace_branch(h_up, theta)

        # Обе ветви одного угла рисуются одной линией через NaN-разрыв,
        # поэтому имеют одинаковое оформление.
        h_full = np.concatenate([h_down, [np.nan], h_up])
        m_full = np.concatenate([m_down, [np.nan], m_up])

        ax.plot(h_full, m_full, linewidth=2, label=f"{angle_deg}°")

    ax.axhline(0, linewidth=0.8)
    ax.axvline(0, linewidth=0.8)
    ax.set_xlabel("Безразмерное поле h")
    ax.set_ylabel("Намагниченность m")
    ax.set_title("Петли гистерезиса модели Стонера–Вольфарта")
    ax.grid(True, alpha=0.3)
    ax.legend(title="Угол θ")
    fig.tight_layout()

    fig.savefig(OUTPUT_DIR / "01_hysteresis_loops.png", dpi=180)
    return fig


def plot_astroid():
    phi = np.linspace(0, 2 * np.pi, 1600)

    hx = -(np.sin(phi) ** 3)
    hz = np.cos(phi) ** 3

    fig, ax = plt.subplots(figsize=(7, 7))
    ax.plot(hx, hz, linewidth=2.5)

    ax.axhline(0, linewidth=0.8)
    ax.axvline(0, linewidth=0.8)
    ax.set_xlabel(r"$h_x$")
    ax.set_ylabel(r"$h_z$")
    ax.set_title("Астроида Стонера–Вольфарта")
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()

    fig.savefig(OUTPUT_DIR / "02_stoner_wohlfarth_astroid.png", dpi=180)
    return fig


def h_critical(theta):
    """
    hcrit(theta) =
    1 / (sin(theta)^(2/3) + cos(theta)^(2/3))^(3/2)
    для theta от 0 до 90 градусов.
    """
    s = np.sin(theta)
    c = np.cos(theta)
    return 1.0 / (s ** (2.0 / 3.0) + c ** (2.0 / 3.0)) ** (3.0 / 2.0)


def plot_critical_field():
    theta_deg = np.linspace(0, 90, 721)
    theta = np.deg2rad(theta_deg)
    hcrit = h_critical(theta)

    fig, ax = plt.subplots(figsize=(9, 6))
    ax.plot(theta_deg, hcrit, linewidth=2.5)

    special_angles = np.array([0, 30, 45, 60, 90], dtype=float)
    special_values = h_critical(np.deg2rad(special_angles))
    ax.scatter(special_angles, special_values, zorder=3)

    for angle, value in zip(special_angles, special_values):
        ax.annotate(
            f"{value:.3f}",
            (angle, value),
            xytext=(5, 8),
            textcoords="offset points"
        )

    ax.set_xlabel("Угол θ, градусы")
    ax.set_ylabel(r"$h_{crit}$")
    ax.set_title("Критическое поле Стонера–Вольфарта от угла")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()

    fig.savefig(OUTPUT_DIR / "03_critical_field_vs_angle.png", dpi=180)
    return fig


def print_theory():
    print("=" * 70)
    print("ЛАБОРАТОРНАЯ РАБОТА №1 — МОДЕЛЬ СТОНЕРА–ВОЛЬФАРТА")
    print("=" * 70)

    print("\nБезразмерная энергия:")
    print("e(phi) = 0.5*sin(phi)^2 - h*cos(theta - phi)")

    print("\nДля theta = 0°:")
    print("e(phi) = 0.5*sin(phi)^2 - h*cos(phi)")

    print("\nДля theta = 45°:")
    print("e(phi) = 0.5*sin(phi)^2 - h*cos(pi/4 - phi)")

    print("\nДля theta = 90°:")
    print("e(phi) = 0.5*sin(phi)^2 - h*sin(phi)")

    print("\nУсловие равновесия:")
    print("0.5*sin(2*phi) - h*sin(theta - phi) = 0")

    print("\nУсловие устойчивости:")
    print("cos(2*phi) + h*cos(theta - phi) > 0")

    print("\nКритическое поле:")
    print(
        "hcrit(theta) = "
        "1 / (sin(theta)^(2/3) + cos(theta)^(2/3))^(3/2)"
    )

    print("\nКонтрольные значения:")
    for angle in [0, 30, 45, 60, 90]:
        value = h_critical(np.deg2rad(angle))
        print(f"theta = {angle:>2}°  ->  hcrit = {value:.6f}")

    print("\nhcrit(45°) = 0.500000")

    print("\nФизический вывод:")
    print(
        "При theta = 90° петля гистерезиса исчезает, "
        "так как перемагничивание идет обратимым вращением."
    )


def main():
    print_theory()
    plot_hysteresis()
    plot_astroid()
    plot_critical_field()

    print("\nГрафики сохранены в:")
    print(OUTPUT_DIR.resolve())

    plt.show()


if __name__ == "__main__":
    main()
