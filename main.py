from __future__ import annotations

import csv
import math
from decimal import Decimal, localcontext
from html import escape
from pathlib import Path
from typing import Callable


EPSILONS = (1e-2, 1e-4, 1e-6)
OUT = Path(__file__).resolve().parent / "output"
METHODS = ("grid", "dichotomy", "golden", "fibonacci")
NAMES = {"grid": "Сетка", "dichotomy": "Дихотомия", "golden": "Золотое сечение",
         "fibonacci": "Фибоначчи", "brent": "Брент"}
C = 0.37
R = 0.4


def f0(x: float) -> float: return 1.0
def f1(x: float) -> float: return x
def f2(x: float) -> float: return -x
def f3(x: float) -> float: return (x - C) ** 2
def f4(x: float) -> float: return abs(x - C)
def f5(x: float) -> float: return (x - C) ** 4
def f6(x: float) -> float: return max(abs(x - C) - R, 0.0) ** 2
def boundary(x: float) -> float: return (x - 2.0) ** 2
def g(x: float) -> float: return min((x - 1.2) ** 2, (x + 0.8) ** 2 + 0.15)


class Search:
    def __init__(self, fun: Callable[[float], float], a: float, b: float,
                 budget: int | None = None, reserve_final: bool = False):
        self.fun, self.a, self.b = fun, float(a), float(b)
        self.budget = budget
        self.reserve_final = reserve_final
        self.cache: dict[float, float] = {}
        self.calls = 0
        self.history: list[dict] = []
        self.trials: list[dict] = []
        self.iterations = 0
        self.stop = ""
        if self.a >= self.b:
            raise ValueError("Требуется a < b")
        self.eval(self.a, endpoint=True)
        self.eval(self.b, endpoint=True)

    def eval(self, x: float, endpoint: bool = False, final: bool = False) -> float:
        x = float(x)
        if x in self.cache:
            return self.cache[x]
        cap = self.budget
        if cap is not None and self.reserve_final and not endpoint and not final:
            cap -= 1
        if cap is not None and self.calls >= cap:
            raise BudgetStop
        y = float(self.fun(x))
        self.cache[x] = y
        self.calls += 1
        return y

    def log(self, a: float, b: float, pts=(), step=""):
        row = {"iteration": self.iterations, "a": a, "b": b,
               "length": b - a, "step": step}
        self.history.append(row)
        for x, y, label in pts:
            self.trials.append({"iteration": self.iterations, "x": x,
                                "fx": y, "point": label, "step": step})

    def finish(self, a: float, b: float, desired: float | None = None) -> dict:
        bx = (a + b) / 2.0
        try:
            fb = self.eval(bx, final=True)
            if self.stop == "":
                self.stop = "длина интервала достигла заданной точности"
        except BudgetStop:
            known = self.cache.get(bx)
            if known is None:
                self.stop = "бюджет исчерпан; не хватило вызова для проверки середины"
                fb = self.cache.get(min(self.cache, key=lambda z: abs(z - bx)), float("nan"))
            else:
                fb = known
        return {"x": bx, "fx": fb, "a": a, "b": b, "length": b - a,
                "iterations": self.iterations, "nf": self.calls, "stop": self.stop,
                "domain_a": self.a, "domain_b": self.b,
                "history": self.history, "trials": self.trials,
                "cache": self.cache, "desired": desired}


class BudgetStop(Exception): pass


def sequential(fun, a, b, eps, method, budget=None, delta=None) -> dict:
    s = Search(fun, a, b, budget, reserve_final=budget is not None)
    if budget is not None and budget < 3:
        s.stop = "бюджет исчерпан до начала итераций"
        s.log(a, b)
        return s.finish(a, b, eps)
    L = b - a
    fib = [0, 1]
    while fib[-1] < max(1, L / (2 * eps)):
        fib.append(fib[-1] + fib[-2])
    m = max(3, len(fib) - 1)
    if method == "dichotomy":
        delta = float(delta if delta is not None else min(eps / 4, L / 1000))
        delta = max(delta, math.ulp((a + b) / 2.0) * 2)
    if method == "fibonacci" and m >= len(fib):
        while len(fib) <= m:
            fib.append(fib[-1] + fib[-2])

    def has_room(coords):
        if budget is None:
            return True
        new = len({float(x) for x in coords if float(x) not in s.cache})
        used_internal = s.calls - 2
        return used_internal + new <= max(0, budget - 3)

    def initial(a0, b0, idx=None):
        width = b0 - a0
        if method == "dichotomy":
            mid = a0 + width / 2
            return mid - delta, mid + delta
        if method == "golden":
            t = (math.sqrt(5.0) - 1.0) / 2.0
            return b0 - t * width, a0 + t * width
        if method == "fibonacci":
            mm = max(3, idx or 3)
            left = fib[mm - 2] / fib[mm]
            right = fib[mm - 1] / fib[mm]
            if right - left <= 8 * math.ulp((a0 + b0) / 2.0):
                mid = a0 + width / 2
                d = max(width * 1e-12, 4 * math.ulp(mid))
                return max(a0, mid - d), min(b0, mid + d)
            return a0 + left * width, a0 + right * width
        raise ValueError(method)

    try:
        c, d = initial(a, b, m)
        if not has_room((c, d)):
            raise BudgetStop
        fc, fd = s.eval(c), s.eval(d)
    except BudgetStop:
        s.stop = "бюджет исчерпан до первого шага"
        s.log(a, b)
        return s.finish(a, b, eps)
    s.log(a, b, [(c, fc, "c"), (d, fd, "d")], "начальные точки")
    while b - a > 2 * eps:
        if not has_room((0, 1) if method == "dichotomy" else (0,)):
            s.stop = "бюджет исчерпан до следующего шага"
            break
        olda, oldb = a, b
        try:
            if fc <= fd:
                b = d
                if method == "golden":
                    d, fd = c, fc
                    c = b - ((math.sqrt(5.0) - 1.0) / 2.0) * (b - a)
                    fc = s.eval(c)
                elif method == "fibonacci":
                    d, fd = c, fc
                    m = max(3, m - 1)
                    c, _ = initial(a, b, m)
                    fc = s.eval(c)
                else:
                    c, d = initial(a, b)
                    fc, fd = s.eval(c), s.eval(d)
            else:
                a = c
                if method == "golden":
                    c, fc = d, fd
                    d = a + ((math.sqrt(5.0) - 1.0) / 2.0) * (b - a)
                    fd = s.eval(d)
                elif method == "fibonacci":
                    c, fc = d, fd
                    m = max(3, m - 1)
                    _, d = initial(a, b, m)
                    fd = s.eval(d)
                else:
                    c, d = initial(a, b)
                    fc, fd = s.eval(c), s.eval(d)
        except BudgetStop:
            a, b = olda, oldb
            s.stop = "бюджет исчерпан до следующего шага"
            break
        except (OverflowError, ZeroDivisionError):
            s.stop = "округление чисел остановило поиск"
            break
        if not (a < b) or b - a >= oldb - olda:
            s.stop = "округление чисел остановило сокращение интервала"
            break
        s.iterations += 1
        s.log(a, b, [(c, fc, "c"), (d, fd, "d")], "сравнение")
    if s.stop == "":
        if b - a <= 2 * eps:
            s.stop = "длина интервала достигла заданной точности"
        else:
            s.stop = "округление чисел остановило поиск"
    return s.finish(a, b, eps)


def grid_search(fun, a, b, eps=None, budget=None, max_nodes=100_000) -> dict:
    total_length = b - a
    if eps is not None:
        n = max(1, math.ceil(total_length / eps))
        nodes = n + 1
        if nodes > max_nodes:
            return {"x": (a+b)/2, "fx": float("nan"), "a": a, "b": b,
                    "length": b-a, "iterations": n, "nf": nodes,
                    "stop": f"превышен лимит: теоретически нужно {nodes} узлов, предел {max_nodes}",
                    "domain_a": a, "domain_b": b,
                    "history": [], "trials": [], "cache": {}, "desired": eps}
    elif budget is not None:
        nodes = max(2, budget - 1)
        n = nodes - 1
    else:
        raise ValueError("Укажите eps или budget")
    s = Search(fun, a, b, budget=budget, reserve_final=budget is not None)
    xs = [a + total_length * i / n for i in range(n + 1)]
    try:
        vals = [s.eval(x, endpoint=(i == 0 or i == n)) for i, x in enumerate(xs)]
    except BudgetStop:
        s.stop = "бюджет исчерпан во время построения сетки"
        return s.finish(a, b, eps)
    k = min(range(len(xs)), key=lambda i: vals[i])
    lo, hi = xs[max(0, k - 1)], xs[min(n, k + 1)]
    s.iterations = n
    s.log(a, b, step="построение равномерной сетки")
    s.trials.extend({"iteration": 0, "x": x, "fx": y, "point": "узел сетки", "step": "равномерная сетка"}
                    for x, y in zip(xs, vals))
    s.log(lo, hi, [(xs[k], vals[k], "минимальный узел")], "равномерная сетка")
    s.stop = "длина интервала достигла заданной точности" if eps is not None else "бюджет использован: максимальная равномерная сетка"
    return s.finish(lo, hi, eps)


def brent(fun, a, b, eps, budget=None) -> dict:
    s = Search(fun, a, b, budget, reserve_final=budget is not None)
    if budget is not None and budget < 3:
        s.stop = "бюджет исчерпан до начала итераций"
        s.log(a, b)
        return s.finish(a, b, eps)
    golden = (3.0 - math.sqrt(5.0)) / 2.0
    x = w = v = a + (b - a) / 2.0
    try:
        fx = fw = fv = s.eval(x)
    except BudgetStop:
        s.stop = "бюджет исчерпан до первого шага"
        return s.finish(a, b, eps)
    d = e = 0.0
    s.log(a, b, [(x, fx, "x")], "начальная точка")
    while b - a > 2 * eps:
        olda, oldb = a, b
        midpoint = (a + b) / 2.0
        tol = max(4 * math.ulp(x), eps * 1e-3)
        parabolic = False
        if x != w and x != v and w != v and fx != fw and fx != fv and fw != fv:
            r = (x - w) * (fx - fv)
            q = (x - v) * (fx - fw)
            p = (x - v) * q - (x - w) * r
            q = 2.0 * (q - r)
            if q > 0: p = -p
            else: q = -q
            prev_e = e
            e = d
            if q > 0 and abs(p) < abs(0.5 * q * prev_e) and q * (a - x) < p < q * (b - x):
                d = p / q
                u = x + d
                if min(u - a, b - u) < 2 * tol:
                    d = math.copysign(tol, midpoint - x)
                parabolic = True
        if not parabolic:
            e = (a - x) if x >= midpoint else (b - x)
            d = golden * e
        u = x + (d if abs(d) >= tol else math.copysign(tol, d if d else midpoint - x))
        u = min(max(u, a + math.ulp(a)), b - math.ulp(b))
        try:
            fu = s.eval(u)
        except BudgetStop:
            s.stop = "бюджет исчерпан до следующего шага"
            break
        label = "парабола" if parabolic else "золотое сечение"
        if fu <= fx:
            if u >= x: a = x
            else: b = x
            v, fv = w, fw
            w, fw = x, fx
            x, fx = u, fu
        else:
            if u < x: a = u
            else: b = u
            if fu <= fw or w == x:
                v, fv = w, fw
                w, fw = u, fu
            elif fu <= fv or v == x or v == w:
                v, fv = u, fu
        if b - a >= oldb - olda:
            s.stop = "округление чисел остановило сокращение интервала"
            break
        s.iterations += 1
        s.log(a, b, [(u, fu, label)], label)
    if not s.stop:
        s.stop = "длина интервала достигла заданной точности" if b - a <= 2 * eps else "округление чисел остановило поиск"
    return s.finish(a, b, eps)


def run(method, fun, a=-2.0, b=2.0, eps=1e-6, budget=None, delta=None):
    if method == "grid":
        return grid_search(fun, a, b, eps=eps if budget is None else None, budget=budget)
    if method == "brent":
        return brent(fun, a, b, eps, budget)
    return sequential(fun, a, b, eps, method, budget, delta)


def fibs_until(n: int) -> list[int]:
    z = [0, 1]
    while len(z) <= n:
        z.append(z[-1] + z[-2])
    return z


def ex_error(name, x):
    if name == "f0": return 0.0
    if name == "f1": return abs(x + 2.0)
    if name == "f2": return abs(x - 2.0)
    if name in ("f3", "f4", "f5"): return abs(x - C)
    if name == "f6": return max(abs(x - C) - R, 0.0)
    if name == "boundary": return abs(x - 2.0)
    if name == "g": return abs(x - 1.2)
    return float("nan")


def reference_min(name, a=-2.0, b=2.0):
    if name == "g":
        candidates = [a, b]
        for x in (1.2, -0.8):
            if a <= x <= b: candidates.append(x)
        return min(g(x) for x in candidates)
    if name == "f0": return 1.0
    if name == "f1": return a
    if name == "f2": return -b
    if name == "boundary": return 0.0 if a <= 2 <= b else min(boundary(a), boundary(b))
    if name in ("f3", "f4", "f5", "f6"):
        if name == "f6" and b < C-R: return (abs(b-C)-R)**2
        if name == "f6" and a > C+R: return (abs(a-C)-R)**2
        return 0.0
    raise KeyError(name)


def row_for(name, method, control, res, a=-2.0, b=2.0):
    fm = reference_min(name, a, b)
    if "превышен лимит" in res["stop"]:
        return {"функция": name, "метод": NAMES[method], "режим": control,
                "Nf": res["nf"], "длина": "не запускался", "bx": "не вычислялась",
                "Ex": "не вычислялась", "Ef": "не вычислялась", "остановка": res["stop"]}
    return {"функция": name, "метод": NAMES[method], "режим": control,
            "Nf": res["nf"], "длина": res["length"], "bx": res["x"],
            "Ex": ex_error(name, res["x"]), "Ef": res["fx"] - fm,
            "остановка": res["stop"]}


def save_csv(name, rows):
    if not rows:
        return
    OUT.mkdir(exist_ok=True)
    with (OUT / name).open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def save_svg(name, title, series, x_label, y_label, log_x=False, log_y=False):
    width, height = 900, 520
    left, right, top, bottom = 80, 30, 45, 70
    points = [(x, y) for _, data in series for x, y in data
              if isinstance(x, (int, float)) and isinstance(y, (int, float))
              and math.isfinite(x) and math.isfinite(y)
              and (x > 0 or not log_x) and (y > 0 or not log_y)]
    if not points:
        return
    tx = lambda x: math.log10(x) if log_x else x
    ty = lambda y: math.log10(y) if log_y else y
    xs, ys = [tx(x) for x, _ in points], [ty(y) for _, y in points]
    xmin, xmax, ymin, ymax = min(xs), max(xs), min(ys), max(ys)
    if xmin == xmax: xmax += 1
    if ymin == ymax: ymax += 1
    px = lambda x: left + (tx(x)-xmin)*(width-left-right)/(xmax-xmin)
    py = lambda y: height-bottom - (ty(y)-ymin)*(height-top-bottom)/(ymax-ymin)
    colors = ("#1769aa", "#c43c39", "#18864b", "#8b55a1", "#d27817")
    svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}">',
           f'<rect width="100%" height="100%" fill="white"/>',
           f'<text x="{width/2}" y="25" text-anchor="middle" font-size="18">{escape(title)}</text>']
    for i in range(6):
        x = left + i*(width-left-right)/5
        y = top + i*(height-top-bottom)/5
        xv, yv = xmin + i*(xmax-xmin)/5, ymax - i*(ymax-ymin)/5
        xlabel = 10**xv if log_x else xv
        ylabel = 10**yv if log_y else yv
        svg.append(f'<path d="M{x:.1f},{top} V{height-bottom} M{left},{y:.1f} H{width-right}" stroke="#ddd"/>')
        svg.append(f'<text x="{x:.1f}" y="{height-bottom+20}" text-anchor="middle" font-size="12">{xlabel:.3g}</text>')
        svg.append(f'<text x="{left-8}" y="{y+4:.1f}" text-anchor="end" font-size="12">{ylabel:.3g}</text>')
    for index, (label, data) in enumerate(series):
        color = colors[index % len(colors)]
        valid = [(x, y) for x, y in data
                 if isinstance(x, (int, float)) and isinstance(y, (int, float))
                 and math.isfinite(x) and math.isfinite(y)
                 and (x > 0 or not log_x) and (y > 0 or not log_y)]
        coords = " ".join(f"{px(x):.2f},{py(y):.2f}" for x, y in valid)
        if coords:
            svg.append(f'<polyline points="{coords}" fill="none" stroke="{color}" stroke-width="2"/>')
        ly = top + 18 + 19*index
        svg.append(f'<text x="{width-right-5}" y="{ly}" text-anchor="end" fill="{color}" font-size="13">{escape(label)}</text>')
    svg.extend([
        f'<text x="{(left+width-right)/2}" y="{height-15}" text-anchor="middle">{escape(x_label)}</text>',
        f'<text transform="translate(18 {(height+top-bottom)/2}) rotate(-90)" text-anchor="middle">{escape(y_label)}</text>',
        '</svg>',
    ])
    OUT.mkdir(exist_ok=True)
    (OUT / name).write_text("\n".join(svg), encoding="utf-8")


def make_results():
    functions = {"f0": f0, "f1": f1, "f2": f2, "f3": f3,
                 "f4": f4, "f5": f5, "f6": f6}
    accuracy, budgets, special = [], [], []
    accuracy_runs, interval_runs, g_runs = {}, {}, {}
    scaling, rounding, brent_runs = [], [], {}
    histories, trial_points = [], []

    def record(result, function, method, control):
        histories.extend({"функция": function, "метод": NAMES[method], "режим": control, **step}
                         for step in result["history"])
        labels = {point["x"]: point for point in result["trials"]}
        for x, fx in result["cache"].items():
            point = labels.get(x, {})
            if point:
                label, iteration, step = point["point"], point["iteration"], point["step"]
            elif x == result["domain_a"]:
                label, iteration, step = "левый конец", 0, "инициализация"
            elif x == result["domain_b"]:
                label, iteration, step = "правый конец", 0, "инициализация"
            elif x == result["x"]:
                label, iteration, step = "bx", result["iterations"], "итоговая проверка"
            else:
                label, iteration, step = "вычисление", result["iterations"], "поиск"
            trial_points.append({
                "функция": function, "метод": NAMES[method], "режим": control,
                "iteration": iteration, "x": x, "fx": fx,
                "point": label, "step": step,
            })

    for name in ("f1", "f2", "f3", "f4", "f5", "f6"):
        for eps in EPSILONS:
            for method in METHODS:
                result = run(method, functions[name], eps=eps)
                record(result, name, method, f"eps={eps:g}")
                accuracy.append(row_for(name, method, f"eps={eps:g}", result))
                accuracy_runs[name, eps, method] = result
                if name == "f3":
                    interval_runs[method, eps] = result

    for name in ("f3", "f6"):
        for budget in (10, 20, 40):
            for method in METHODS:
                result = run(method, functions[name], eps=1e-12, budget=budget)
                record(result, name, method, f"N={budget}")
                budgets.append(row_for(name, method, f"N={budget}", result))

    for name, fun in (("f0", f0), ("boundary", boundary)):
        for method in METHODS:
            result = run(method, fun, eps=1e-4)
            record(result, name, method, "eps=1e-4")
            special.append(row_for(name, method, "eps=1e-4", result))

    interval_rows, theory_rows = [], []
    for method in ("dichotomy", "golden", "fibonacci"):
        result = run(method, f3, eps=0.02, delta=0.01)
        record(result, "f3", method, "анализ сокращения интервала")
        previous_length = None
        for step in result["history"]:
            length = step["length"]
            interval_rows.append({
                "метод": NAMES[method], "k": step["iteration"], "L_k": length,
                "L_next/L": "" if previous_length is None else length / previous_length,
            })
            previous_length = length

    length0, delta = 4.0, 0.01
    for k in range(15):
        length = 2 * delta + (length0 - 2 * delta) / 2**k
        previous = 2 * delta + (length0 - 2 * delta) / 2**(k - 1) if k else None
        theory_rows.append({"k": k, "L_k": length,
                            "L_next/L": "" if previous is None else length / previous})

    nonunimodal, g_history = [], []
    for a, b in ((-2.0, 2.0), (0.5, 2.0)):
        for method in METHODS:
            result = run(method, g, a, b, eps=1e-4)
            record(result, "g", method, f"eps=1e-4; [{a:g},{b:g}]")
            g_runs[a, b, method] = result
            excluded = next((step for step in result["history"]
                             if not step["a"] <= 1.2 <= step["b"]), None)
            row = row_for("g", method, f"[{a:g},{b:g}]", result, a, b)
            row["первое исключение x*=1.2"] = (
                f"k={excluded['iteration']}, [{excluded['a']:.6g}, {excluded['b']:.6g}]"
                if excluded else "нет"
            )
            trial_step = excluded["iteration"] - 1 if excluded else None
            points = [point for point in result["trials"]
                      if point["iteration"] == trial_step and point["point"] in ("c", "d")]
            points.sort(key=lambda point: point["x"])
            row["сравнение"] = (
                f"{points[0]['fx']:.6g} ≤ {points[1]['fx']:.6g}"
                if len(points) == 2 else "—"
            )
            nonunimodal.append(row)

            if method != "grid":
                for step in result["history"]:
                    g_history.append({
                        "отрезок": f"[{a:g},{b:g}]", "метод": NAMES[method],
                        "k": step["iteration"], "a": step["a"], "b": step["b"],
                        "длина": step["length"], "шаг": step["step"],
                    })

    g_plot = []
    for a, b, n in ((-2.0, 2.0, 40), (0.5, 2.0, 15)):
        for i in range(n + 1):
            x = a + (b - a) * i / n
            g_plot.append({
                "отрезок": f"[{a:g},{b:g}]", "x": x, "g(x)": g(x),
                "ветвь 1": (x - 1.2)**2, "ветвь 2": (x + 0.8)**2 + 0.15,
            })

    for name, base in (("f3", f3), ("f5", f5)):
        for scale in (1e-12, 1.0, 1e12):
            for shift in (0.0, 1e16):
                transformed = lambda x, A=scale, B=shift, f=base: A * f(x) + B
                result = run("golden", transformed, eps=1e-6)
                record(result, name, "golden", f"A={scale:g}; B={shift:g}")
                baseline = accuracy_runs[name, 1e-6, "golden"]
                scaling.append({
                    "функция": name, "A": scale, "B": shift, "Nf": result["nf"],
                    "длина": result["length"], "bx": result["x"],
                    "ошибка исходной f": base(result["x"]),
                    "совпала история": [
                        (h["a"], h["b"]) for h in result["history"]
                    ] == [(h["a"], h["b"]) for h in baseline["history"]],
                })
                with localcontext() as context:
                    context.prec = 80
                    power = 2 if name == "f3" else 4
                    A, B = Decimal(str(scale)), Decimal(str(shift))
                    y0 = A * (Decimal("0.37") - Decimal("0.37"))**power + B
                    y1 = A * (Decimal("0.3701") - Decimal("0.37"))**power + B
                    fy0 = float(scale * base(0.37) + shift)
                    fy1 = float(scale * base(0.3701) + shift)
                    rounding.append({
                        "функция": name, "A": scale, "B": shift,
                        "float y(0.37)": fy0, "float y(0.3701)": fy1,
                        "float равны": fy0 == fy1,
                        "Decimal y0 < y1": y0 < y1,
                    })

    brent_rows, brent_steps = [], []
    for name, fun in (("f3", f3), ("f4", f4), ("f5", f5)):
        for eps in (1e-4, 1e-6):
            for method in ("golden", "brent"):
                if method == "golden":
                    result = accuracy_runs[name, eps, method]
                else:
                    result = run(method, fun, eps=eps)
                    record(result, name, method, f"eps={eps:g}")
                brent_rows.append(row_for(name, method, f"eps={eps:g}", result))
                if method == "brent":
                    brent_runs[name, eps] = result
                    for step in result["history"]:
                        if step["step"] in ("парабола", "золотое сечение"):
                            brent_steps.append({
                                "функция": name, "eps": eps, "k": step["iteration"],
                                "тип шага": "параболический" if step["step"] == "парабола" else "золотое сечение",
                                "a": step["a"], "b": step["b"], "длина": step["length"],
                            })

    grid_limit = [{
        "eps": eps, "узлов нужно": math.ceil(4 / eps) + 1,
        "предел": 100000,
        "результат": "выполнено" if math.ceil(4 / eps) + 1 <= 100000 else "превышен лимит",
    } for eps in EPSILONS]

    return {
        "accuracy": accuracy, "budgets": budgets, "special": special,
        "interval_rows": interval_rows, "theory_rows": theory_rows,
        "nonunimodal": nonunimodal, "g_history": g_history, "g_plot": g_plot,
        "scaling": scaling, "rounding": rounding, "brent": brent_rows,
        "brent_steps": brent_steps, "grid_limit": grid_limit,
        "interval_runs": interval_runs, "brent_runs": brent_runs,
        "histories": histories, "trial_points": trial_points,
    }


def save_outputs(data):
    tables = {
        "accuracy.csv": data["accuracy"],
        "budgets.csv": data["budgets"],
        "grid_limit.csv": data["grid_limit"],
        "interval_contraction.csv": data["interval_rows"],
        "dichotomy_theory.csv": data["theory_rows"],
        "non_unimodal.csv": data["nonunimodal"],
        "history_g.csv": data["g_history"],
        "g_graph_points.csv": data["g_plot"],
        "scaling.csv": data["scaling"],
        "scaling_precision.csv": data["rounding"],
        "brent.csv": data["brent"],
        "brent_steps.csv": data["brent_steps"],
        "special_cases.csv": data["special"],
        "histories.csv": data["histories"],
        "trial_points.csv": data["trial_points"],
    }
    for filename, rows in tables.items():
        save_csv(filename, rows)

    interval_length, interval_ratio = [], []
    for method in ("dichotomy", "golden", "fibonacci"):
        rows = [row for row in data["interval_rows"] if row["метод"] == NAMES[method]]
        interval_length.append((NAMES[method], [(row["k"], row["L_k"]) for row in rows]))
        interval_ratio.append((NAMES[method], [(row["k"], row["L_next/L"])
                                               for row in rows if row["L_next/L"] != ""]))

    full = [row for row in data["g_plot"] if row["отрезок"] == "[-2,2]"]
    right = [row for row in data["g_plot"] if row["отрезок"] == "[0.5,2]"]
    g_series = [
        ("g на [-2,2]", [(row["x"], row["g(x)"]) for row in full]),
        ("g на [0.5,2]", [(row["x"], row["g(x)"]) for row in right]),
        ("ветвь 1", [(row["x"], row["ветвь 1"]) for row in full]),
        ("ветвь 2", [(row["x"], row["ветвь 2"]) for row in full]),
    ]

    eps_chart, length_chart, error_chart = [], [], []
    for method in METHODS:
        rows = [row for row in data["accuracy"]
                if row["функция"] == "f3" and row["метод"] == NAMES[method]
                and isinstance(row["Nf"], int) and isinstance(row["длина"], (int, float))]
        rows.sort(key=lambda row: float(row["режим"].split("=")[1]))
        eps_chart.append((NAMES[method], [
            (float(row["режим"].split("=")[1]), row["Nf"]) for row in rows]))
        length_chart.append((NAMES[method], [
            (row["Nf"], row["длина"]) for row in rows]))
        error_chart.append((NAMES[method], [
            (row["Nf"], row["Ex"]) for row in rows]))

    save_svg("interval_lengths.svg", "Длина интервала f3", interval_length,
             "Итерация k", "Длина L_k", log_y=True)
    save_svg("interval_ratios.svg", "Отношение соседних длин f3", interval_ratio,
             "Итерация k", "L_(k+1) / L_k")
    save_svg("g_graph.svg", "Неунимодальная функция и её ветви", g_series,
             "x", "g(x)")
    save_svg("nf_vs_epsilon.svg", "Число вызовов от точности f3", eps_chart,
             "Требуемая точность eps", "Число вызовов Nf", log_x=True)
    save_svg("length_vs_nf.svg", "Длина интервала от Nf для f3", length_chart,
             "Число вызовов Nf", "Длина интервала", log_x=True, log_y=True)
    save_svg("error_vs_nf.svg", "Ошибка точки от Nf для f3", error_chart,
             "Число вызовов Nf", "Ошибка Ex", log_x=True, log_y=True)


def main():
    data = make_results()
    save_outputs(data)
    print(f"Готово.")


if __name__ == "__main__":
    main()
