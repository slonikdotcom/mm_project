"""
Дискретна модель вікової структури популяції Леслі: жіноче населення України.

Популяцію поділено на m = 20 вікових груп по 5 років (0–4, 5–9, ..., 95–99), крок моделі -- 5 років.
Стан у момент t -- вектор n(t) = (n_1, ..., n_m), n_i -- кількість жінок у групі i (тис.).
За один крок:
    народжені дівчата:  n_1(t+1) = F_1 n_1(t) + ... + F_m n_m(t)
    перехід у старшу групу: n_{i+1}(t+1) = s_i n_i(t),  i = 1..m-1
У матричному вигляді n(t+1) = L n(t), L -- матриця Леслі.

Вхідні дані: UN World Population Prospects 2024 (Україна, середній варіант):
  - народжуваність за віком матері (ASFR, на 1000 жінок за рік),
  - скорочена таблиця смертності жінок (nLx -- кількість прожитих людино-років у віковому інтервалі),
  - чисельність жінок за 5-річними віковими групами.
Параметри моделі -- за умовами 2019 року (останній рік до пандемії і повномасштабної війни).
Міграція в моделі не врахована.
Функції моделі -- у модулі leslie_model.py (спільний зі застосунком app.py).
"""

import argparse
import json
import os
from math import gcd
from functools import reduce

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from leslie_model import (STEP, M, AGES, LABELS, BROAD, load_wpp, leslie_params, leslie_matrix,
                          simulate, dominant, net_reproduction, shares, broad)

OUT = "figs"
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"figure.dpi": 120, "font.size": 10, "axes.grid": True, "grid.alpha": 0.3})

# ---------------------------------------------------------------- параметри запуску
# Змінювані параметри задаються з командного рядка, наприклад:
#   python leslie.py --year 2015 --srb 1.05 --horizon 30
ap = argparse.ArgumentParser(description="Модель Леслі для жіночого населення України (дані WPP 2024)")
ap.add_argument("--year", type=int, default=2019, help="базовий рік: параметри і початковий склад (1960–2023)")
ap.add_argument("--srb", type=float, default=1.06, help="співвідношення хлопчиків і дівчат при народженні")
ap.add_argument("--horizon", type=int, default=20, help="горизонт моделювання, кроків по 5 років")
ap.add_argument("--forecast", type=int, default=10, help="горизонт прогнозу для аналізу чутливості, кроків")
ARGS = ap.parse_args()

BASE_YEAR = ARGS.year
SHARE_GIRLS = 1 / (1 + ARGS.srb)  # частка дівчат серед народжених
T = ARGS.horizon                 # горизонт моделювання, кроків (за замовчуванням 100 років)
T_FORECAST = ARGS.forecast       # горизонт прогнозу для п. 5 (за замовчуванням 50 років)



f, Lx, l0, N0 = load_wpp(BASE_YEAR)
F, S = leslie_params(f, Lx, l0, SHARE_GIRLS)
L = leslie_matrix(F, S)
lam, w, v, lam2 = dominant(L)
R0 = net_reproduction(F, S)
res = {"params": {"age": LABELS, "asfr": f.round(5).tolist(), "F": F.round(5).tolist(),
                  "s": S.round(5).tolist(), "N0": N0.round(1).tolist(),
                  "TFR": float(f.sum() * STEP)}}

# ---------------------------------------------------------------- 0. перевірка адекватності
# матриця з параметрів на 10 років раніше (2009), прогноз на 2 кроки порівнюється з даними базового року
f09, L09, l009, N09 = load_wpp(BASE_YEAR - 10)
n_check = simulate(leslie_matrix(*leslie_params(f09, L09, l009, SHARE_GIRLS)), N09, 2)[-1]
res["check"] = {"groups_err_pct": ((n_check / N0 - 1) * 100).round(1).tolist(),"N2009": float(N09.sum()), "model2019": float(n_check.sum()), "data2019": float(N0.sum()),
                "err_total_pct": float((n_check.sum() / N0.sum() - 1) * 100),
                "err_0_9_pct": float((n_check[:2].sum() / N0[:2].sum() - 1) * 100),
                "max_abs_err_group_pct": float(np.max(np.abs(n_check / N0 - 1)) * 100)}

# ---------------------------------------------------------------- 0б. верифікація
# (а) тест з відомим аналітичним розв'язком: дві групи, L = [[F1, F2], [s, 0]].
#     Рівняння (4): lambda^2 - F1*lambda - s*F2 = 0  ->  lambda_1 = (F1 + sqrt(F1^2 + 4 s F2)) / 2,
#     стабільний розподіл w ~ (lambda_1, s).
F1t, F2t, st = 0.5, 1.2, 0.6
Lt = leslie_matrix(np.array([F1t, F2t]), np.array([st]))
lam_exact = (F1t + np.sqrt(F1t ** 2 + 4 * st * F2t)) / 2
w_exact = np.array([lam_exact, st]) / (lam_exact + st)
lam_t, w_t, _, _ = dominant(Lt)
nt = simulate(Lt, np.array([100.0, 0.0]), 60)
test = {"lam_exact": lam_exact, "lam_eig": lam_t, "lam_sim": nt[-1].sum() / nt[-2].sum(),
        "w_exact": w_exact.tolist(), "w_eig": w_t.tolist(), "w_sim": (nt[-1] / nt[-1].sum()).tolist()}

# (б) граничні випадки
n_noF = simulate(leslie_matrix(np.zeros(M), S), N0, M)             # народжень немає
F_rep = F / R0                                                      # рівно простого відтворення, R0 = 1
lam_rep = dominant(leslie_matrix(F_rep, S))[0]
n_rep = simulate(leslie_matrix(F_rep, S), N0, 60)
F_two = F * 2 / R0                                                  # R0 = 2
lam_two = dominant(leslie_matrix(F_two, S))[0]
limits = {"noF_N": [round(float(x), 1) for x in n_noF.sum(axis=1)[[0, 5, 10, 15, 19, 20]]],
          "rep_lambda": lam_rep, "rep_N_200_250_300": [round(float(n_rep[k].sum()), 1) for k in [40, 50, 60]],
          "two_lambda": lam_two, "two_lambda_gen": lam_two ** (27.5 / STEP)}

# (в) точність обчислень
l_surv = np.concatenate([[1.0], np.cumprod(S)])
n_long = simulate(L, N0, 400)
acc = {"resid_w": float(np.linalg.norm(L @ w - lam * w) / np.linalg.norm(lam * w)),
       "resid_v": float(np.linalg.norm(v @ L - lam * v) / np.linalg.norm(lam * v)),
       "resid_char": float(abs(np.sum(F * l_surv * lam ** -np.arange(1, M + 1)) - 1)),
       "lam_power_diff": float(abs(n_long[-1].sum() / n_long[-2].sum() - lam)),
       }
res["verify"] = {"test": test, "limits": limits, "accuracy": acc}

# ---------------------------------------------------------------- 1. динаміка чисельності і складу
n = simulate(L, N0, T)
N = n.sum(axis=1)
years = BASE_YEAR + STEP * np.arange(T + 1)
nb = broad(n)
xb = nb / N[:, None]

fig, ax = plt.subplots(1, 2, figsize=(11, 4.4))
ax[0].plot(years, N / 1000, "k", lw=2, label="усього жінок")
for j, name in enumerate(BROAD):
    ax[0].plot(years, nb[:, j] / 1000, label=name)
ax[0].set_xlabel("рік"); ax[0].set_ylabel("млн осіб"); ax[0].set_ylim(bottom=0)
ax[0].set_title("Чисельність жіночого населення")
ax[0].legend(fontsize=8)
ax[1].stackplot(years, xb.T, labels=list(BROAD), alpha=0.85)
ax[1].set_xlabel("рік"); ax[1].set_ylabel("частка"); ax[1].set_ylim(0, 1); ax[1].set_xlim(years[0], years[-1])
ax[1].set_title("Віковий склад")
ax[1].legend(fontsize=8, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.15))
fig.tight_layout(); fig.savefig(f"{OUT}/1_dynamics.png"); plt.close(fig)

show = [0, 1, 2, 4, 6, 10, 14, 20]
res["task1"] = {"years": [int(years[k]) for k in show],
                "N": [round(float(N[k]), 0) for k in show],
                "broad_share": [xb[k].round(3).tolist() for k in show],
                "births_girls": [round(float(n[k + 1, 0] / STEP), 1) for k in show[:-1]]}

# ---------------------------------------------------------------- 2. довготривалий темп
ratio = N[1:] / N[:-1]
lam_year = lam ** (1 / STEP)
fig, ax = plt.subplots(figsize=(6.5, 3.6))
ax.plot(years[1:], ratio ** (1 / STEP), "o-", ms=4, label="середньорічний коефіцієнт з моделювання")
ax.axhline(lam_year, color="r", ls="--", label=f"λ₁^(1/5) = {lam_year:.4f}")
ax.axhline(1, color="gray", lw=0.8)
ax.set_xlabel("рік (кінець 5-річного кроку)"); ax.set_ylabel("N(t+1)/N(t) за рік")
ax.set_title("Темп зміни чисельності"); ax.legend(fontsize=8)
fig.tight_layout(); fig.savefig(f"{OUT}/2_growth_rate.png"); plt.close(fig)

res["task2"] = {"lambda5": lam, "lambda_year": lam_year, "r_year": float(np.log(lam) / STEP),
                "half_years": float(np.log(2) / -np.log(lam_year)) if lam < 1 else None,
                "R0": R0,
                "ratio_year": [round(float(x), 4) for x in ratio ** (1 / STEP)],
                "ratio_years": [int(y) for y in years[1:]]}

# ---------------------------------------------------------------- 3. стабільний віковий розподіл
fertile = [i + 1 for i in range(M) if F[i] > 0]
# контрприклад: усі народження зосереджені в одній групі 25–29 при тому ж R0
k25 = 25 // STEP
F_bad = np.zeros(M)
F_bad[k25] = R0 / np.concatenate([[1.0], np.cumprod(S)])[k25]
L_bad = leslie_matrix(F_bad, S)
TT = 40
x_bad = shares(simulate(L_bad, N0, TT))
x_real = shares(simulate(L, N0, TT))
yy = BASE_YEAR + STEP * np.arange(TT + 1)

fig, ax = plt.subplots(1, 2, figsize=(11, 4.6), gridspec_kw={"width_ratios": [1, 1.25]})
y = np.arange(M)
ax[0].barh(y - 0.2, N0 / N0.sum() * 100, height=0.4, label=f"факт {BASE_YEAR}")
ax[0].barh(y + 0.2, w * 100, height=0.4, label="стабільний розподіл w")
ax[0].set_yticks(y); ax[0].set_yticklabels(LABELS, fontsize=7)
ax[0].set_xlabel("% жінок"); ax[0].set_title("Вікова структура"); ax[0].legend(fontsize=8)
ax[1].plot(yy, x_real[:, 0] * 100, label="модель 2019 (народжують 10–54 роки)")
ax[1].plot(yy, x_bad[:, 0] * 100, label="усі народження у 25–29 років")
ax[1].set_xlabel("рік"); ax[1].set_ylabel("% дівчат 0–4 роки")
ax[1].set_title("Частка групи 0–4: стабілізація чи коливання"); ax[1].legend(fontsize=8)
fig.tight_layout(); fig.savefig(f"{OUT}/3_stable_structure.png"); plt.close(fig)

res["task3"] = {"w": w.round(4).tolist(), "fertile_groups": fertile, "gcd": reduce(gcd, fertile),
                "x2019": (N0 / N0.sum()).round(4).tolist(),
                "w_broad": broad(w).round(3).tolist(), "x2019_broad": (broad(N0) / N0.sum()).round(3).tolist(),
                "bad_F": float(F_bad[k25]),
                "bad_x0_last": (x_bad[-7:, 0] * 100).round(2).tolist(),
                "real_x0": {str(int(yy[k])): round(float(x_real[k, 0] * 100), 2) for k in [0, 4, 10, 20, 30, 40]}}

# ---------------------------------------------------------------- 4. вплив початкового складу
rho = lam / lam2
_, _, _, N1990 = load_wpp(1990)
starts = {
    "факт 2019": N0,
    "структура 1990": N1990 / N1990.sum() * N0.sum(),
    "стабільна w": w * N0.sum(),
    "рівномірна (0–99)": np.full(M, N0.sum() / M),
}
TT = 60
tt = BASE_YEAR + STEP * np.arange(TT + 1)
conv = {}
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
for name, s0 in starts.items():
    nn = simulate(L, s0, TT)
    d = 0.5 * np.abs(shares(nn) - w).sum(axis=1)       # частка населення "не на своєму місці"
    hit = np.where(d < 0.01)[0]
    conv[name] = {"d0": round(float(d[0]), 3),
                  "years_to_1pct": int(hit[0] * STEP) if len(hit) else None,
                  "N_2069": round(float(nn[T_FORECAST].sum()), 0),
                  "v_dot_n0": round(float(v @ s0), 0)}
    if name != "стабільна w":
        ax[0].semilogy(tt, d, label=name)
    ax[1].plot(tt[:21], nn[:21].sum(axis=1) / lam ** np.arange(21) / 1000, label=name)
ax[0].semilogy(tt, 0.3 * rho ** (-np.arange(TT + 1.0)), "k--", lw=1, label=f"нахил (|λ₂|/λ₁)ᵗ")
ax[0].axhline(0.01, color="gray", lw=0.8)
ax[0].set_xlabel("рік"); ax[0].set_ylabel("відхилення від стабільного складу")
ax[0].set_title("Швидкість виходу на стабільну структуру"); ax[0].legend(fontsize=7)
ax[1].set_xlabel("рік"); ax[1].set_ylabel("N(t) / λ₁ᵗ, млн")
ax[1].set_title("Чисельність без загального тренду"); ax[1].legend(fontsize=7)
fig.tight_layout(); fig.savefig(f"{OUT}/4_initial_structure.png"); plt.close(fig)

res["task4"] = {"lambda2_abs": float(lam2), "rho": float(rho),
                "half_years_deviation": float(np.log(2) / np.log(rho) * STEP), "cases": conv}

# ---------------------------------------------------------------- 5. чутливість прогнозу
sens = np.outer(v, w) / (v @ w)                         # d lambda / d a_ij
elas = sens * L / lam                                   # % зміни lambda на 1% зміни a_ij
eF = elas[0, :]
eS = np.array([elas[i + 1, i] for i in range(M - 1)])

N_base = simulate(L, N0, T_FORECAST)[-1].sum()


def scenario(F2, S2):
    L2 = leslie_matrix(F2, S2)
    return dominant(L2)[0] / lam - 1, simulate(L2, N0, T_FORECAST)[-1].sum() / N_base - 1


# народжуваність групи +10 %; смертність групи -10 % (s -> 1 - 0.9(1 - s))
dN_F = np.zeros(M); dN_S = np.zeros(M - 1)
for i in range(M):
    if F[i] > 0:
        F2 = F.copy(); F2[i] *= 1.1
        dN_F[i] = scenario(F2, S)[1]
for i in range(M - 1):
    S2 = S.copy(); S2[i] = 1 - 0.9 * (1 - S2[i])
    dN_S[i] = scenario(F, S2)[1]
whole = {"народжуваність усіх груп +10 %": scenario(F * 1.1, S),
         "смертність усіх груп −10 %": scenario(F, 1 - 0.9 * (1 - S)),
         "смертність до 50 років −10 %": scenario(F, np.where(AGES[:-1] < 50, 1 - 0.9 * (1 - S), S)),
         "смертність 50+ років −10 %": scenario(F, np.where(AGES[:-1] >= 50, 1 - 0.9 * (1 - S), S))}

x = np.arange(M)
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].bar(x - 0.2, eF, width=0.4, color="C0", label="народжуваність Fᵢ")
ax[0].bar(x[:-1] + 0.2, eS, width=0.4, color="C2", label="виживання sᵢ")
ax[0].set_xticks(x); ax[0].set_xticklabels(LABELS, rotation=90, fontsize=7)
ax[0].set_title("Еластичність λ₁"); ax[0].set_ylabel("% зміни λ₁ на 1% зміни параметра"); ax[0].legend(fontsize=8)
ax[1].bar(x - 0.2, dN_F * 100, width=0.4, color="C0", label="народжуваність групи +10 %")
ax[1].bar(x[:-1] + 0.2, dN_S * 100, width=0.4, color="C2", label="смертність групи −10 %")
ax[1].set_xticks(x); ax[1].set_xticklabels(LABELS, rotation=90, fontsize=7)
ax[1].set_title(f"Зміна прогнозу на {BASE_YEAR + STEP * T_FORECAST} р."); ax[1].set_ylabel("%"); ax[1].legend(fontsize=8)
fig.tight_layout(); fig.savefig(f"{OUT}/5_sensitivity.png"); plt.close(fig)

res["task5"] = {"N_base": float(N_base), "eF": eF.round(4).tolist(), "eS": eS.round(4).tolist(),
                "elas_sum": float(eF.sum() + eS.sum()), "elas_F_sum": float(eF.sum()),
                "dN_F_pct": (dN_F * 100).round(2).tolist(), "dN_S_pct": (dN_S * 100).round(3).tolist(),
                "whole": {k: {"dlam_pct": round(a * 100, 2), "dN_pct": round(b * 100, 2)} for k, (a, b) in whole.items()}}

# ---------------------------------------------------------------- 6. роль вікових груп
group_elas = eF.copy(); group_elas[:-1] += eS
fig, ax = plt.subplots(1, 2, figsize=(11, 3.9))
ax[0].bar(x, eF, color="C0", label="через народжуваність")
ax[0].bar(x[:-1], eS, bottom=eF[:-1], color="C2", label="через виживання")
ax[0].set_xticks(x); ax[0].set_xticklabels(LABELS, rotation=90, fontsize=7)
ax[0].set_title("Внесок вікових груп у λ₁ (еластичність)"); ax[0].legend(fontsize=8)
ax[1].bar(x, v, color="C4")
ax[1].set_xticks(x); ax[1].set_xticklabels(LABELS, rotation=90, fontsize=7)
ax[1].set_title("Репродуктивна цінність жінки групи (v₁ = 1)")
fig.tight_layout(); fig.savefig(f"{OUT}/6_groups.png"); plt.close(fig)

res["task6"] = {"group_elas": group_elas.round(4).tolist(), "v": v.round(4).tolist()}

# ---------------------------------------------------------------- вивід
with open("results.json", "w", encoding="utf-8") as fo:
    json.dump(res, fo, ensure_ascii=False, indent=1)

np.set_printoptions(precision=4, suppress=True, linewidth=120)
print("сумарна народжуваність (TFR) =", round(f.sum() * STEP, 3))
print("F =", F); print("s =", S)
print(f"перевірка 2009->2019: модель {n_check.sum():.0f}, дані {N0.sum():.0f} тис. "
      f"({res['check']['err_total_pct']:+.2f} %)")
print(f"λ1 (5 років) = {lam:.4f}, за рік = {lam_year:.4f}, |λ2| = {lam2:.4f}, R0 = {R0:.4f}")
print(f"N: {BASE_YEAR} {N[0]:.0f}, 2069 {N[10]:.0f}, 2119 {N[20]:.0f} тис.")
print(f"λ1/|λ2| = {rho:.4f}")
for k, c in conv.items():
    print(f"  {k:20s} {c}")
for k, (a, b) in whole.items():
    print(f"  {k:32s} Δλ {a*100:+.2f} %, ΔN(2069) {b*100:+.2f} %")
print("сума еластичностей =", round(eF.sum() + eS.sum(), 4))
print("тест 2 групи:", test["lam_exact"], test["lam_eig"], test["lam_sim"])
print("граничні:", limits)
print("точність:", acc)
