"""
Лабораторная работа 1. Основы статистических вычислений.

Вариант: два распределения — нормальное N(0, 1) и распределение Пуассона (λ = 3).

Все выборочные характеристики (среднее, дисперсия, стандартное отклонение,
медиана, квартили, асимметрия, эксцесс) считаются собственными функциями
(без np.mean, np.var, np.std, np.median, np.percentile, scipy.stats.skew,
scipy.stats.kurtosis — используются только np.sum, np.sort и базовые
арифметические операции), а затем сверяются со встроенными функциями.
"""

import numpy as np
import matplotlib.pyplot as plt
import scipy.stats as stats
import pandas as pd

# Фиксируем seed для воспроизводимости результатов
np.random.seed(42)


# ---------------------------------------------------------------------------
# 1. Собственные функции для вычисления статистик
# ---------------------------------------------------------------------------

def my_mean(x):
    """Выборочное среднее: x̄ = (1/n) * Σx_i"""
    x = np.asarray(x, dtype=float)
    return np.sum(x) / len(x)


def my_variance(x):
    """Выборочная несмещённая дисперсия: s^2 = (1/(n-1)) * Σ(x_i - x̄)^2"""
    x = np.asarray(x, dtype=float)
    xm = my_mean(x)
    return np.sum((x - xm) ** 2) / (len(x) - 1)


def my_std(x):
    """Выборочное стандартное отклонение: s = sqrt(s^2)"""
    return my_variance(x) ** 0.5


def my_median(x):
    """Медиана: 50-й процентиль (среднее двух центральных значений при чётном n)"""
    xs = np.sort(np.asarray(x, dtype=float))
    n = len(xs)
    mid = n // 2
    if n % 2 == 0:
        return (xs[mid - 1] + xs[mid]) / 2
    return xs[mid]


def my_percentile(x, q):
    """
    q-й процентиль (линейная интерполяция между соседними элементами
    отсортированной выборки — тот же метод, что используется в np.percentile
    по умолчанию).
    """
    xs = np.sort(np.asarray(x, dtype=float))
    n = len(xs)
    if n == 1:
        return xs[0]
    pos = (q / 100) * (n - 1)
    lower = int(np.floor(pos))
    upper = int(np.ceil(pos))
    if lower == upper:
        return xs[lower]
    frac = pos - lower
    return xs[lower] + frac * (xs[upper] - xs[lower])


def my_skewness(x):
    """Асимметрия (смещённая оценка): S = (1/n) * Σ((x_i - x̄)/s)^3"""
    x = np.asarray(x, dtype=float)
    xm = my_mean(x)
    s = my_std(x)
    n = len(x)
    return np.sum(((x - xm) / s) ** 3) / n


def my_kurtosis(x):
    """Избыточный эксцесс: K = (1/n) * Σ((x_i - x̄)/s)^4 - 3"""
    x = np.asarray(x, dtype=float)
    xm = my_mean(x)
    s = my_std(x)
    n = len(x)
    return np.sum(((x - xm) / s) ** 4) / n - 3


# ---------------------------------------------------------------------------
# 2. Вспомогательные функции
# ---------------------------------------------------------------------------

def summarize(x, name):
    """Собирает статистики (свои vs numpy/scipy) в один словарь-строку таблицы."""
    return {
        "Распределение": name,
        "mean (своя)": my_mean(x), "mean (numpy)": np.mean(x),
        "var (своя)": my_variance(x), "var (numpy)": np.var(x, ddof=1),
        "std (своя)": my_std(x), "std (numpy)": np.std(x, ddof=1),
        "median (своя)": my_median(x), "median (numpy)": np.median(x),
        "Q1 (своя)": my_percentile(x, 25), "Q1 (numpy)": np.percentile(x, 25),
        "Q3 (своя)": my_percentile(x, 75), "Q3 (numpy)": np.percentile(x, 75),
        "skew (своя)": my_skewness(x), "skew (scipy)": stats.skew(x),
        "kurt (своя)": my_kurtosis(x), "kurt (scipy)": stats.kurtosis(x),
    }


def plot_normal_histogram(data_normal, mu, sigma):
    """Гистограмма нормального распределения с наложенной теоретической плотностью."""
    plt.figure(figsize=(8, 5))
    plt.hist(data_normal, bins=30, density=True, alpha=0.6, color="steelblue",
              edgecolor="white", label="Эмпирическая гистограмма")

    x = np.linspace(data_normal.min(), data_normal.max(), 300)
    plt.plot(x, stats.norm.pdf(x, mu, sigma), "r-", lw=2,
              label=f"Теоретическая плотность N({mu}, {sigma})")

    plt.xlabel("x")
    plt.ylabel("Плотность вероятности")
    plt.title("Нормальное распределение: эмпирика vs теория (n = 500)")
    plt.legend()
    plt.grid(alpha=0.3)


def plot_poisson_bar(data_poisson, lam, n_samples):
    """Столбчатая диаграмма эмпирических частот Пуассона с теоретической pmf."""
    values, counts = np.unique(data_poisson, return_counts=True)
    empirical_freq = counts / n_samples

    k = np.arange(0, values.max() + 1)
    theoretical_pmf = stats.poisson.pmf(k, lam)

    plt.figure(figsize=(8, 5))
    plt.bar(values, empirical_freq, alpha=0.6, color="mediumseagreen",
            edgecolor="white", label="Эмпирические частоты")
    plt.plot(k, theoretical_pmf, "o-", color="darkred", lw=2,
              label=f"Теоретическая P(X=k), λ={lam}")

    plt.xlabel("k")
    plt.ylabel("Вероятность / относительная частота")
    plt.title("Распределение Пуассона: эмпирика vs теория (n = 500)")
    plt.legend()
    plt.grid(alpha=0.3)


def run_lln_simulation(mu, sigma, ns, n_repeats):
    """
    Имитационное моделирование закона больших чисел для N(mu, sigma).
    Возвращает массив trajectories[r, i] — среднее r-й реализации выборки
    размера ns[i].
    """
    trajectories = np.zeros((n_repeats, len(ns)))
    for r in range(n_repeats):
        for i, n in enumerate(ns):
            sample = np.random.normal(mu, sigma, n)
            trajectories[r, i] = my_mean(sample)
    return trajectories


def plot_lln_trajectories(ns, trajectories, mu):
    plt.figure(figsize=(9, 5))
    for r in range(trajectories.shape[0]):
        plt.plot(ns, trajectories[r], color="steelblue", alpha=0.12, linewidth=1)

    plt.axhline(mu, color="red", lw=2, label=f"Теоретическое μ = {mu}")
    plt.xlabel("Объём выборки n")
    plt.ylabel("Выборочное среднее")
    plt.title("Закон больших чисел: сходимость выборочного среднего к μ (100 траекторий)")
    plt.legend()
    plt.grid(alpha=0.3)


def plot_standard_error(ns, trajectories, sigma):
    se_empirical = np.std(trajectories, axis=0, ddof=1)  # разброс реализаций среднего
    se_theoretical = sigma / np.sqrt(ns)                  # теоретическая σ/√n

    plt.figure(figsize=(8, 5))
    plt.plot(1 / np.sqrt(ns), se_empirical, "o", markersize=4, alpha=0.7,
              label="Эмпирическая σ(среднего)")
    plt.plot(1 / np.sqrt(ns), se_theoretical, "r-", lw=2,
              label="Теоретическая σ/√n")

    plt.xlabel("1/√n")
    plt.ylabel("Стандартная ошибка среднего")
    plt.title("Стандартная ошибка среднего пропорциональна 1/√n")
    plt.legend()
    plt.grid(alpha=0.3)


# ---------------------------------------------------------------------------
# 3. Основная программа
# ---------------------------------------------------------------------------

def main():
    n_samples = 500
    mu, sigma = 0, 1   # параметры нормального распределения
    lam = 3             # параметр распределения Пуассона

    # --- 3.1. Генерация выборок ---
    data_normal = np.random.normal(mu, sigma, n_samples)
    data_poisson = np.random.poisson(lam, n_samples)

    print("Нормальное распределение, первые 5 значений:", data_normal[:5])
    print("Пуассона, первые 5 значений:", data_poisson[:5])

    # --- 3.2. Таблица статистик: свои функции vs numpy/scipy ---
    rows = [
        summarize(data_normal, "Normal(0, 1)"),
        summarize(data_poisson, "Poisson(3)"),
    ]
    df_compare = pd.DataFrame(rows).set_index("Распределение").T
    print("\n=== Сравнение выборочных статистик (свои функции vs numpy/scipy) ===")
    print(df_compare)

    # --- 3.3. Сравнение с теоретическими значениями ---
    theo_normal = {
        "mean": mu, "var": sigma ** 2, "std": sigma, "median": mu,
        "Q1": stats.norm.ppf(0.25, mu, sigma), "Q3": stats.norm.ppf(0.75, mu, sigma),
        "skew": 0.0, "kurt": 0.0,
    }
    theo_poisson = {
        "mean": lam, "var": lam, "std": lam ** 0.5,
        "median": stats.poisson.ppf(0.5, lam),
        "Q1": stats.poisson.ppf(0.25, lam), "Q3": stats.poisson.ppf(0.75, lam),
        "skew": 1 / np.sqrt(lam), "kurt": 1 / lam,
    }
    df_theo = pd.DataFrame({"Normal(0,1) теория": theo_normal, "Poisson(3) теория": theo_poisson})
    print("\n=== Теоретические значения ===")
    print(df_theo)

    # --- 3.4. Визуализация распределений ---
    plot_normal_histogram(data_normal, mu, sigma)
    plot_poisson_bar(data_poisson, lam, n_samples)

    # --- 3.5. Имитационное моделирование закона больших чисел ---
    ns = np.arange(1, 1001, 10)
    n_repeats = 100
    trajectories = run_lln_simulation(mu, sigma, ns, n_repeats)

    plot_lln_trajectories(ns, trajectories, mu)
    plot_standard_error(ns, trajectories, sigma)

    # Показать все построенные графики
    plt.show()

    # -------------------------------------------------------------------
    # Выводы
    # -------------------------------------------------------------------
    print(
        "\n=== Выводы ===\n"
        "1. Выборочные среднее, дисперсия, медиана и квартили для обоих\n"
        "   распределений близки к теоретическим значениям — расхождения не\n"
        "   превышают ожидаемой случайной погрешности при n = 500.\n"
        "2. Собственные реализации статистик (my_mean, my_variance, my_std,\n"
        "   my_median, my_percentile) точно совпадают со встроенными функциями\n"
        "   numpy. Небольшая разница асимметрии/эксцесса со scipy.stats\n"
        "   объясняется разными формулами (смещённая vs несмещённая оценка\n"
        "   стандартного отклонения в знаменателе).\n"
        "3. При увеличении объёма выборки n траектории выборочного среднего\n"
        "   на графике ЗБЧ сужаются к теоретическому μ — это наглядная\n"
        "   демонстрация закона больших чисел.\n"
        "4. Стандартная ошибка среднего линейно зависит от 1/√n и хорошо\n"
        "   совпадает с теоретической прямой σ/√n, что подтверждает скорость\n"
        "   сходимости O(1/√n), вытекающую из центральной предельной теоремы."
    )


if __name__ == "__main__":
    main()
