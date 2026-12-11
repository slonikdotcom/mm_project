"""
Застосунок для дослідження моделі Леслі (жіноче населення України, дані ООН WPP 2024).
Інтерфейс -- Tkinter, графіки -- Matplotlib. Запуск:  python app.py
"""

import tkinter as tk
from tkinter import ttk, filedialog, messagebox

import numpy as np
import matplotlib
matplotlib.use("TkAgg")
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

from leslie_model import (STEP, M, LABELS, BROAD, load_wpp, leslie_params, leslie_matrix, simulate,
                          dominant, net_reproduction, elasticities, shares, broad)

COLORS = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]
STARTS = ["фактичний (базовий рік)", "склад 1990 року", "стабільний w", "рівномірний"]


def f(x, d=2):
    """Число з десятковою комою."""
    return f"{x:.{d}f}".replace(".", ",")


_cache = {}


def data(year):
    if year not in _cache:
        _cache[year] = load_wpp(year)
    return _cache[year]


def build(year, fert_pct, mort_pct, boys, one_group, group, group_pct):
    """Вхідні дані + налаштування користувача -> коефіцієнти F, s і початковий склад базового року."""
    f_, Lx, l0, pop = data(year)
    f_ = f_ * fert_pct / 100
    f_[group] *= group_pct / 100
    F, S = leslie_params(f_, Lx, l0, 100 / (100 + boys))
    S = np.clip(1 - (1 - S) * mort_pct / 100, 0, 1)          # смертність = 1 - s
    if one_group:                                             # контрприклад: та сама R0, але народжує лише 25–29
        R0 = net_reproduction(F, S)
        l = np.concatenate([[1.0], np.cumprod(S)])
        F = np.zeros(M); F[5] = R0 / l[5]
    return F, S, pop


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Модель Леслі – жіноче населення України")
        self.geometry("1420x880")
        self._job = None

        left = ttk.Frame(self, padding=12)
        left.pack(side="left", fill="y")
        right = ttk.Frame(self, padding=(0, 12, 12, 12))
        right.pack(side="left", fill="both", expand=True)
        self.make_controls(left)

        top = ttk.Frame(right)
        top.pack(fill="x")
        self.kpi = []
        for k in range(5):
            fr = ttk.Frame(top, padding=(0, 0, 30, 0))
            fr.grid(row=0, column=k, sticky="w")
            a = ttk.Label(fr, foreground="gray"); a.pack(anchor="w")
            b = ttk.Label(fr, font=("Helvetica", 20)); b.pack(anchor="w")
            self.kpi.append((a, b))

        self.nb = ttk.Notebook(right)
        self.nb.pack(fill="both", expand=True, pady=(10, 0))
        self.make_tab_dynamics()
        self.make_tab_growth()
        self.make_tab_sensitivity()
        self.make_tab_params()
        self.make_tab_check()
        self.recompute()

    # ------------------------------------------------------------ панель параметрів
    def scale(self, parent, text, lo, hi, value, step=1):
        ttk.Label(parent, text=text).pack(anchor="w", pady=(8, 0))
        var = tk.IntVar(value=value)
        tk.Scale(parent, from_=lo, to=hi, resolution=step, orient="horizontal", length=260, variable=var,
                 command=lambda _: self.schedule()).pack(anchor="w")
        return var

    def make_controls(self, p):
        ttk.Label(p, text="Параметри моделі", font=("Helvetica", 15, "bold")).pack(anchor="w")
        self.v_year = self.scale(p, "Базовий рік (коефіцієнти і початковий склад)", 1960, 2023, 2019)
        self.v_fert = self.scale(p, "Народжуваність, % від базового року", 0, 250, 100, 5)
        self.v_mort = self.scale(p, "Смертність, % від базового року", 0, 200, 100, 5)
        self.v_hor = self.scale(p, "Горизонт моделювання, років", 25, 300, 100, 5)

        ttk.Label(p, text="Хлопчиків на 100 дівчат при народженні").pack(anchor="w", pady=(8, 0))
        self.v_boys = tk.IntVar(value=106)
        sb = ttk.Spinbox(p, from_=100, to=115, textvariable=self.v_boys, width=6, command=self.schedule)
        sb.pack(anchor="w"); sb.bind("<Return>", lambda e: self.schedule())

        ttk.Label(p, text="Початковий віковий склад").pack(anchor="w", pady=(10, 0))
        self.v_start = tk.StringVar(value=STARTS[0])
        cb = ttk.Combobox(p, textvariable=self.v_start, values=STARTS, state="readonly", width=26)
        cb.pack(anchor="w"); cb.bind("<<ComboboxSelected>>", lambda e: self.schedule())

        ttk.Label(p, text="Розподіл народжень за віком матері").pack(anchor="w", pady=(10, 0))
        self.v_one = tk.BooleanVar(value=False)
        ttk.Radiobutton(p, text="реальний", variable=self.v_one, value=False, command=self.schedule).pack(anchor="w")
        ttk.Radiobutton(p, text="усі народження у 25–29 років", variable=self.v_one, value=True,
                        command=self.schedule).pack(anchor="w")

        ttk.Label(p, text="Змінити народжуваність окремої групи").pack(anchor="w", pady=(10, 0))
        self.v_group = tk.StringVar(value="25–29")
        cb = ttk.Combobox(p, textvariable=self.v_group, values=LABELS[2:10], state="readonly", width=8)
        cb.pack(anchor="w"); cb.bind("<<ComboboxSelected>>", lambda e: self.schedule())
        self.v_gpct = self.scale(p, "Народжуваність цієї групи, %", 0, 300, 100, 5)

        ttk.Button(p, text="Скинути параметри", command=self.reset).pack(anchor="w", pady=(14, 0))
        ttk.Label(p, text="Дані: UN World Population Prospects 2024\n(Україна, жінки). Крок моделі – 5 років.",
                  foreground="gray").pack(anchor="w", side="bottom")

    def reset(self):
        for var, val in [(self.v_year, 2019), (self.v_fert, 100), (self.v_mort, 100), (self.v_hor, 100),
                         (self.v_boys, 106), (self.v_gpct, 100)]:
            var.set(val)
        self.v_start.set(STARTS[0]); self.v_one.set(False); self.v_group.set("25–29")
        self.schedule()

    def schedule(self):
        """Перерахунок з невеликою затримкою, щоб не рахувати на кожен піксель руху повзунка."""
        if self._job:
            self.after_cancel(self._job)
        self._job = self.after(150, self.recompute)

    # ------------------------------------------------------------ вкладки
    def canvas(self, frame, fig):
        c = FigureCanvasTkAgg(fig, master=frame)
        c.get_tk_widget().pack(fill="both", expand=True)
        return c

    def make_tab_dynamics(self):
        fr = ttk.Frame(self.nb, padding=6); self.nb.add(fr, text="Чисельність і склад")
        self.fig1 = Figure(figsize=(11, 6.2), layout="constrained")
        self.ax_N, self.ax_x, self.ax_p = self.fig1.subplots(1, 3, width_ratios=[1.1, 1.1, 0.9])
        self.c1 = self.canvas(fr, self.fig1)
        row = ttk.Frame(fr); row.pack(fill="x")
        ttk.Label(row, text="Рік для вікової піраміди:").pack(side="left")
        self.v_pyr = tk.IntVar(value=2069)
        self.s_pyr = tk.Scale(row, from_=2019, to=2119, orient="horizontal", resolution=5, length=500, variable=self.v_pyr,
                              command=lambda _: self.draw_pyramid())
        self.s_pyr.pack(side="left")

    def make_tab_growth(self):
        fr = ttk.Frame(self.nb, padding=6); self.nb.add(fr, text="Темп і стабільна структура")
        self.fig2 = Figure(figsize=(11, 5.6), layout="constrained")
        self.ax_r, self.ax_d = self.fig2.subplots(1, 2)
        self.c2 = self.canvas(fr, self.fig2)
        self.lbl_growth = ttk.Label(fr, font=("Helvetica", 13), justify="left")
        self.lbl_growth.pack(anchor="w", pady=6)

    def make_tab_sensitivity(self):
        fr = ttk.Frame(self.nb, padding=6); self.nb.add(fr, text="Чутливість")
        self.fig3 = Figure(figsize=(11, 6.2), layout="constrained")
        self.ax_e, self.ax_s = self.fig3.subplots(2, 1)
        self.c3 = self.canvas(fr, self.fig3)
        row = ttk.Frame(fr); row.pack(fill="x")
        ttk.Label(row, text="Горизонт прогнозу для сценаріїв, років:").pack(side="left")
        self.v_fc = tk.IntVar(value=50)
        tk.Scale(row, from_=10, to=150, resolution=5, orient="horizontal", length=300, variable=self.v_fc,
                 command=lambda _: self.schedule()).pack(side="left")

    def make_tab_params(self):
        fr = ttk.Frame(self.nb, padding=6); self.nb.add(fr, text="Параметри моделі")
        cols = ["Вік", "Fᵢ", "sᵢ", "nᵢ(0), тис.", "стабільний wᵢ, %", "репродуктивна цінність vᵢ"]
        self.tree = ttk.Treeview(fr, columns=cols, show="headings", height=21)
        for c in cols:
            self.tree.heading(c, text=c); self.tree.column(c, width=170, anchor="center")
        self.tree.pack(fill="both", expand=True)
        ttk.Button(fr, text="Зберегти n(t) у CSV…", command=self.save_csv).pack(anchor="w", pady=6)

    def make_tab_check(self):
        fr = ttk.Frame(self.nb, padding=10); self.nb.add(fr, text="Перевірка")
        ttk.Label(fr, text="Тестовий приклад з відомим розв’язком (дві групи)",
                  font=("Helvetica", 14, "bold")).pack(anchor="w")
        row = ttk.Frame(fr); row.pack(anchor="w", pady=6)
        self.test_vars = []
        for name, val in [("F₁", "0.5"), ("F₂", "1.2"), ("s₁", "0.6")]:
            ttk.Label(row, text=name).pack(side="left", padx=(0, 4))
            v = tk.StringVar(value=val); self.test_vars.append(v)
            ttk.Entry(row, textvariable=v, width=7).pack(side="left", padx=(0, 14))
        ttk.Button(row, text="Порахувати", command=self.run_test).pack(side="left")
        self.lbl_test = ttk.Label(fr, font=("Menlo", 13), justify="left")
        self.lbl_test.pack(anchor="w", pady=(0, 16))

        ttk.Label(fr, text="Перевірка на реальних даних: прогноз з року (базовий − 10) на базовий рік",
                  font=("Helvetica", 14, "bold")).pack(anchor="w")
        self.lbl_real = ttk.Label(fr, font=("Helvetica", 13), justify="left")
        self.lbl_real.pack(anchor="w", pady=6)
        cols = ["Вік", "модель, тис.", "дані, тис.", "похибка, %"]
        self.tree_chk = ttk.Treeview(fr, columns=cols, show="headings", height=20)
        for c in cols:
            self.tree_chk.heading(c, text=c); self.tree_chk.column(c, width=140, anchor="center")
        self.tree_chk.pack(anchor="w")
        self.run_test()

    # ------------------------------------------------------------ розрахунок
    def recompute(self):
        self._job = None
        try:
            boys = int(self.v_boys.get())
        except (tk.TclError, ValueError):
            boys = 106
        year = self.v_year.get()
        F, S, pop = build(year, self.v_fert.get(), self.v_mort.get(), boys, self.v_one.get(),
                          LABELS.index(self.v_group.get()), self.v_gpct.get())
        L = leslie_matrix(F, S)
        lam, w, v, lam2 = dominant(L)
        start = self.v_start.get()
        if start == STARTS[0]:
            n0 = pop
        elif start == STARTS[1]:
            n0 = data(1990)[3] / data(1990)[3].sum() * pop.sum()
        elif start == STARTS[2]:
            n0 = w * pop.sum()
        else:
            n0 = np.full(M, pop.sum() / M)
        steps = self.v_hor.get() // STEP
        n = simulate(L, n0, steps)
        self.r = dict(year=year, boys=boys, F=F, S=S, L=L, lam=lam, w=w, v=v, lam2=lam2, pop=pop, n0=n0, n=n,
                      N=n.sum(axis=1), years=year + STEP * np.arange(steps + 1), R0=net_reproduction(F, S))
        self.draw_kpi(); self.draw_dynamics(); self.draw_growth(); self.draw_sensitivity()
        self.fill_params(); self.fill_real_check()

    def draw_kpi(self):
        r = self.r; N, years = r["N"], r["years"]
        lam_y = r["lam"] ** (1 / STEP)
        if lam_y < 1e-9:
            last = ("Без народжень", f"вимирає за {STEP * M} років")
        elif abs(lam_y - 1) < 1e-6:
            last = ("У довгостроковій перспективі", "стала")
        elif lam_y < 1:
            last = ("Скорочення вдвічі за", f"{np.log(2) / -np.log(lam_y):.0f} років")
        else:
            last = ("Подвоєння за", f"{np.log(2) / np.log(lam_y):.0f} років")
        vals = [(f"Жінок у {years[0]} р.", f"{f(N[0] / 1000)} млн"),
                (f"Жінок у {years[-1]} р.", f"{f(N[-1] / 1000)} млн ({(N[-1] / N[0] - 1) * 100:+.0f} %)"),
                ("Темп зміни за рік", f"{(lam_y - 1) * 100:+.2f} %".replace(".", ",")),
                ("R₀ (дочок на одну жінку)", f(r["R0"], 3)), last]
        for (a, b), (t1, t2) in zip(self.kpi, vals):
            a.config(text=t1); b.config(text=t2)

    def draw_dynamics(self):
        r = self.r; years, N = r["years"], r["N"]
        nb = broad(r["n"])
        ax = self.ax_N; ax.clear()
        ax.plot(years, N / 1000, "k", lw=2.5, label="усього жінок")
        for j, name in enumerate(BROAD):
            ax.plot(years, nb[:, j] / 1000, color=COLORS[j], label=name)
        ax.set(title="Чисельність, млн", xlabel="рік", ylabel="млн"); ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
        ax = self.ax_x; ax.clear()
        ax.stackplot(years, (nb / N[:, None] * 100).T, labels=list(BROAD), colors=COLORS, alpha=0.85)
        ax.set(title="Віковий склад, %", xlabel="рік", ylim=(0, 100), xlim=(years[0], years[-1]))
        ax.legend(fontsize=8, loc="lower left")
        self.s_pyr.config(from_=years[0], to=years[-1])
        self.v_pyr.set(min(max(self.v_pyr.get(), years[0]), years[-1]))
        self.draw_pyramid()

    def draw_pyramid(self):
        r = self.r
        k = (self.v_pyr.get() - r["years"][0]) // STEP
        x = r["n"][k] / r["n"][k].sum() * 100
        y = np.arange(M)
        ax = self.ax_p; ax.clear()
        ax.barh(y + 0.2, x, height=0.4, color="#1f77b4", label=f"{self.v_pyr.get()} р.")
        ax.barh(y - 0.2, r["w"] * 100, height=0.4, color="#bbbbbb", label="стабільний w")
        ax.set_yticks(y, LABELS, fontsize=7)
        ax.set(title="Вікова структура, % жінок", xlabel="%"); ax.legend(fontsize=8)
        self.c1.draw_idle()

    def draw_growth(self):
        r = self.r; years, N, n, w = r["years"], r["N"], r["n"], r["w"]
        lam, lam2 = r["lam"], r["lam2"]
        ax = self.ax_r; ax.clear()
        with np.errstate(divide="ignore", invalid="ignore"):
            ax.plot(years[1:], (N[1:] / N[:-1]) ** (1 / STEP), "o-", ms=3, label="з моделювання")
        ax.axhline(lam ** (1 / STEP), color="r", ls="--", label="λ₁^(1/5)")
        ax.set(title="Середньорічний коефіцієнт зміни N(t+1)/N(t)", xlabel="рік"); ax.grid(alpha=0.3); ax.legend()
        with np.errstate(divide="ignore", invalid="ignore"):
            d = 0.5 * np.abs(shares(n) - w).sum(axis=1)
        ax = self.ax_d; ax.clear()
        ax.semilogy(years, np.maximum(d, 1e-12))
        ax.axhline(0.01, color="gray", ls=":", label="1 %")
        ax.set(title="Відхилення складу від стабільного d(t)", xlabel="рік"); ax.grid(alpha=0.3); ax.legend()
        self.c2.draw_idle()

        hit = np.where(d < 0.01)[0]
        fertile = [i + 1 for i in range(M) if r["F"][i] > 1e-12]
        g = int(np.gcd.reduce(fertile)) if fertile else 0
        lines = [f"|λ₂| / λ₁ = {f(lam2 / lam, 3)}" if lam > 0 else "λ₁ = 0"]
        if lam > 0 and lam2 < lam * (1 - 1e-9):
            lines.append(f"Відхилення від стабільної структури зменшується вдвічі за "
                         f"{STEP * np.log(2) / np.log(lam / lam2):.0f} років")
        lines.append(f"Відхилення < 1 % через {hit[0] * STEP} років" if len(hit)
                     else f"Відхилення < 1 % не досягається за {self.v_hor.get()} років")
        if g > 1:
            lines.append(f"Народжують лише групи з номерами {fertile}: НСД = {g} > 1, стабільного розподілу немає – "
                         f"склад коливається з періодом {g * STEP} років.")
        elif g == 1:
            lines.append("НСД номерів груп, що народжують, дорівнює 1 – склад прямує до стабільного розподілу w.")
        self.lbl_growth.config(text="\n".join(lines))

    def draw_sensitivity(self):
        r = self.r; F, S, L, n0 = r["F"], r["S"], r["L"], r["n0"]
        ax = self.ax_e; ax.clear()
        x = np.arange(M)
        if r["lam"] > 0:
            eF, eS = elasticities(L, r["lam"], r["w"], r["v"])
            ax.bar(x - 0.2, eF, 0.4, label="народжуваність Fᵢ")
            ax.bar(x[:-1] + 0.2, eS, 0.4, label="виживання sᵢ")
        ax.set_xticks(x, LABELS, fontsize=7)
        ax.set(title="Еластичність λ₁: на скільки % зміниться λ₁ при зміні параметра групи на 1 %")
        ax.grid(alpha=0.3, axis="y"); ax.legend(fontsize=8)

        k = self.v_fc.get() // STEP
        base = simulate(L, n0, k)[-1].sum()
        dF, dS = np.zeros(M), np.zeros(M)
        if base > 0:
            for i in range(M):
                if F[i] > 0:
                    F2 = F.copy(); F2[i] *= 1.1
                    dF[i] = (simulate(leslie_matrix(F2, S), n0, k)[-1].sum() / base - 1) * 100
                if i < M - 1:
                    S2 = S.copy(); S2[i] = 1 - 0.9 * (1 - S2[i])
                    dS[i] = (simulate(leslie_matrix(F, S2), n0, k)[-1].sum() / base - 1) * 100
        ax = self.ax_s; ax.clear()
        ax.bar(x - 0.2, dF, 0.4, label="народжуваність групи +10 %")
        ax.bar(x + 0.2, dS, 0.4, label="смертність групи −10 %")
        ax.set_xticks(x, LABELS, fontsize=7)
        ax.set(title=f"Зміна прогнозу чисельності на {r['year'] + k * STEP} р. при зміні параметрів однієї групи",
               ylabel="%")
        ax.grid(alpha=0.3, axis="y"); ax.legend(fontsize=8)
        self.c3.draw_idle()

    def fill_params(self):
        r = self.r
        self.tree.delete(*self.tree.get_children())
        for i in range(M):
            self.tree.insert("", "end", values=[LABELS[i], f(r["F"][i], 4), f(r["S"][i], 4) if i < M - 1 else "–",
                                                f(r["n0"][i], 0), f(r["w"][i] * 100), f(r["v"][i], 3)])

    def save_csv(self):
        path = filedialog.asksaveasfilename(defaultextension=".csv", initialfile=f"leslie_{self.r['year']}.csv",
                                            filetypes=[("CSV", "*.csv")])
        if not path:
            return
        r = self.r
        with open(path, "w", encoding="utf-8-sig") as fh:
            fh.write("рік;усього;" + ";".join(LABELS) + "\n")
            for y, row in zip(r["years"], r["n"]):
                fh.write(f"{y};" + ";".join(f(x, 1) for x in [row.sum(), *row]) + "\n")
        messagebox.showinfo("Збережено", f"Файл збережено:\n{path}")

    def run_test(self):
        try:
            F1, F2, s1 = (float(v.get().replace(",", ".")) for v in self.test_vars)
        except ValueError:
            self.lbl_test.config(text="Введіть числа."); return
        L2 = leslie_matrix(np.array([F1, F2]), np.array([s1]))
        exact = (F1 + np.sqrt(F1 ** 2 + 4 * s1 * F2)) / 2
        nt = simulate(L2, np.array([100.0, 0.0]), 60)
        self.lbl_test.config(text=f"λ₁ аналітично (F₁ + √(F₁² + 4s₁F₂))/2 = {exact:.12f}\n"
                                  f"λ₁ numpy.linalg.eig                 = {dominant(L2)[0]:.12f}\n"
                                  f"λ₁ моделювання, 60 кроків           = {nt[-1].sum() / nt[-2].sum():.12f}")

    def fill_real_check(self):
        r = self.r
        self.tree_chk.delete(*self.tree_chk.get_children())
        changed = (self.v_fert.get() != 100 or self.v_mort.get() != 100 or self.v_one.get()
                   or self.v_gpct.get() != 100)
        if changed or r["year"] - 10 < 1950:
            self.lbl_real.config(text="Перевірка виконується лише для незмінених параметрів "
                                      "(народжуваність і смертність 100 %, реальний розподіл народжень).")
            return
        f0, L0, l00, p0 = data(r["year"] - 10)
        F0, S0 = leslie_params(f0, L0, l00, 100 / (100 + r["boys"]))
        pred = simulate(leslie_matrix(F0, S0), p0, 2)[-1]
        pop = r["pop"]
        self.lbl_real.config(text=f"Загальна чисельність {r['year']} р.: модель {f(pred.sum() / 1000)} млн, "
                                  f"дані {f(pop.sum() / 1000)} млн, похибка {f((pred.sum() / pop.sum() - 1) * 100)} %")
        for i in range(M):
            self.tree_chk.insert("", "end", values=[LABELS[i], f(pred[i], 0), f(pop[i], 0),
                                                    f((pred[i] / pop[i] - 1) * 100, 1)])


if __name__ == "__main__":
    App().mainloop()
