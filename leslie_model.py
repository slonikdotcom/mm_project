"""
Модель Леслі: спільні функції для скрипта дослідження (leslie.py) і застосунку (app.py).

Популяцію поділено на m = 20 вікових груп по 5 років (0–4, 5–9, ..., 95–99), крок моделі -- 5 років.
n(t+1) = L n(t), де L -- матриця Леслі: перший рядок -- народжуваність F_i, під діагоналлю -- виживання s_i.
Дані: UN World Population Prospects 2024, Україна (файли в папці data/).
"""

import os

import numpy as np
import pandas as pd

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
STEP = 5                         # тривалість вікової групи і кроку моделі, роки
M = 20                           # кількість груп: 0–4, ..., 95–99 (група 100+ відкинута, це ~5 тис. жінок)
AGES = np.arange(0, STEP * M, STEP)
LABELS = [f"{a}–{a + 4}" for a in AGES]
BROAD = {"0–14": (0, 15), "15–49 (репродуктивний вік)": (15, 50), "50–64": (50, 65), "65+": (65, 100)}


# ---------------------------------------------------------------- дані
def load_wpp(year):
    """Повертає для заданого року: f -- народжуваність (на 1 жінку за рік) по групах,
    L -- людино-роки nLx по групах (таблиця з коренем l0), l0, pop -- чисельність жінок, тис."""
    fe = pd.read_csv(f"{DATA}/ua_WPP2024_Fertility_by_Age5.csv", encoding="utf-8-sig")
    fe = fe[(fe.Time == year) & (fe.Variant == "Medium")]
    f = np.zeros(M)
    for _, r in fe.iterrows():
        f[int(r.AgeGrpStart) // STEP] = r.ASFR / 1000

    lt = pd.read_csv(f"{DATA}/ua_WPP2024_Life_Table_Abridged_Medium_1950-2023.csv", encoding="utf-8-sig")
    lt = lt[(lt.Time == year) & (lt.Sex == "Female")].set_index("AgeGrpStart")
    L = np.array([lt.loc[a, "Lx"] for a in AGES], dtype=float)
    L[0] += lt.loc[1, "Lx"]                             # група 0–4 = вік 0 + вік 1–4
    l0 = float(lt.loc[0, "lx"])

    po = pd.read_csv(f"{DATA}/ua_WPP2024_PopulationByAge5GroupSex_Medium.csv", encoding="utf-8-sig")
    po = po[po.Time == year].set_index("AgeGrpStart")
    pop = np.array([po.loc[a, "PopFemale"] for a in AGES], dtype=float)
    return f, L, l0, pop


def leslie_params(f, L, l0, share_girls=1 / 2.06):
    """Перехід від демографічних показників до коефіцієнтів матриці Леслі.
    s_i -- частка жінок групи i, що через 5 років буде в групі i+1: s_i = L_{i+1} / L_i.
    F_i -- кількість дівчат у групі 0–4 через 5 років на одну жінку групи i. За 5 років жінка
    частину часу проводить у групі i, частину -- у групі i+1 (якщо доживе), тому береться середнє
    народжуваностей двох груп; народжені дівчата мають дожити до перерахунку (множник L_1 / l0)."""
    s = L[1:] / L[:-1]
    f_next = np.append(f[1:], 0.0)
    F = (L[0] / (2 * l0)) * (f + np.append(s, 0.0) * f_next) * share_girls
    return F, s


# ---------------------------------------------------------------- модель
def leslie_matrix(F, s):
    L = np.zeros((len(F), len(F)))
    L[0, :] = F
    L[np.arange(1, len(F)), np.arange(len(F) - 1)] = s
    return L


def simulate(L, n0, steps):
    """Покрокове моделювання: масив (steps+1) x m зі станом популяції на кожному кроці."""
    n = np.zeros((steps + 1, len(n0)))
    n[0] = n0
    for t in range(steps):
        n[t + 1] = L @ n[t]
    return n


def dominant(L):
    """lambda_1, стабільний розподіл w (сума 1), репродуктивні цінності v (v_1 = 1), |lambda_2|.
    Домінантне число матриці Леслі дійсне й додатне -> воно має найбільшу дійсну частину."""
    vals, vecs = np.linalg.eig(L)
    k = np.argmax(vals.real)
    lam = vals[k].real
    w = np.abs(vecs[:, k].real); w /= w.sum()
    vals_t, vecs_t = np.linalg.eig(L.T)
    v = np.abs(vecs_t[:, np.argmax(vals_t.real)].real); v /= v[0]
    lam2 = np.sort(np.abs(vals))[-2]
    return lam, w, v, lam2


def net_reproduction(F, s):
    l = np.concatenate([[1.0], np.cumprod(s)])            # імовірність дожити до групи i (від групи 0–4)
    return float(np.sum(F * l))


def elasticities(L, lam, w, v):
    """Еластичності lambda_1 до народжуваності (eF) і виживання (eS) кожної групи."""
    elas = np.outer(v, w) / (v @ w) * L / lam
    return elas[0, :], np.array([elas[i + 1, i] for i in range(len(L) - 1)])


def shares(n):
    """Частки вікових груп; якщо популяція зникла (сума 0), частки не визначені -> NaN."""
    total = n.sum(axis=1, keepdims=True)
    return np.divide(n, total, out=np.full(n.shape, np.nan, dtype=float), where=total > 0)


def broad(n):
    """Сумує 5-річні групи у широкі вікові групи."""
    return np.stack([n[..., (AGES >= a) & (AGES < b)].sum(axis=-1) for a, b in BROAD.values()], axis=-1)
