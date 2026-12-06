"""Plain-language recommendation and day plan from the forecast (city-level; no station stock in the data)."""
import numpy as np
from src.explain import hour_label


def _part(h):
    return "morning" if h < 11 else ("midday" if h < 16 else "evening")


def _windows(fx, frac=0.7):
    """Groups of consecutive busy hours: every hour >= frac * the day's max, plus the top 3 hours."""
    hot = sorted(set(h for h in range(24) if fx[h] >= frac * fx.max()) | set(np.argsort(-fx)[:3].tolist()))
    wins, cur = [], [hot[0]]
    for h in hot[1:]:
        if h - cur[-1] <= 1:
            cur.append(h)
        else:
            wins.append(cur); cur = [h]
    wins.append(cur)
    return wins


def _low_day(fx, typ):
    return typ is not None and fx.sum() < 0.6 * np.sum(typ)


def phases(fx, typ=None, frac=0.7):
    """Label each hour: peak / ready (hour before a peak) / move (gap between peaks) / normal / quiet."""
    fx = np.asarray(fx, float)
    if _low_day(fx, typ):
        return ["quiet"] * 24
    ph, wins = ["normal"] * 24, _windows(fx, frac)
    for w in wins:
        for h in w:
            ph[h] = "peak"
    for w in wins:
        if w[0] - 1 >= 0 and ph[w[0] - 1] == "normal":
            ph[w[0] - 1] = "ready"
    if len(wins) >= 2:
        gap = list(range(wins[0][-1] + 1, wins[1][0]))
        if len(gap) >= 2:
            for h in gap:
                if ph[h] == "normal":
                    ph[h] = "move"
    return ph


def recommend(fx, lo=None, hi=None, level="normal", typ=None, frac=0.7):
    """fx: 24 forecast values. typ: what the model expects on a typical comparable day (optional)."""
    fx = np.asarray(fx, float)
    out = []
    if _low_day(fx, typ):
        out.append(f"Demand is expected to be much lower than a typical day (about {fx.sum():.0f} rentals "
                   f"against {np.sum(typ):.0f}). Large peak preparations are probably not needed; a quiet day "
                   "can be a good time to rebalance without time pressure.")
    else:
        wins = _windows(fx, frac)
        for w in wins:
            top = max(w, key=lambda h: fx[h])
            start = max(w[0] - 1, 0)
            span = hour_label(w[0]) if len(w) == 1 else f"{hour_label(w[0])} to {hour_label(w[-1] + 1 if w[-1] < 23 else 23)}"
            out.append(f"{_part(w[0]).capitalize()} peak around {span} (busiest hour {hour_label(top)}, "
                       f"about {fx[top]:.0f} rentals). Have extra bikes in place by {hour_label(start)}.")
        if len(wins) >= 2:
            gap = range(wins[0][-1] + 1, wins[1][0])
            if len(gap) >= 2:
                out.append(f"Best window to move bikes between the peaks: {hour_label(gap[0])} to {hour_label(gap[-1] + 1)}.")
    if level != "normal" and hi is not None:
        top = int(np.argmax(fx))
        out.append(f"Confidence is {'LOW' if level == 'low' else 'lower'} today: plan a buffer (the upper range "
                   f"at {hour_label(top)} is about {hi[top]:.0f}) and compare with live rentals in the first hours.")
    out.append("These are city-wide numbers. The data has no station stock levels, so choose which stations "
               "to top up using your own station data.")
    return out