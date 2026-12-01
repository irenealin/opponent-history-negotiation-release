# write plots of the mean agent payoff w 95% CIs for each agent scenario
from html import escape

import numpy as np

COLORS = ("#1765a2", "#087e6a", "#a34b14", "#7c3aad")


def save_plot(path, caption, levels, series):
    """Write an SVG line plot with one payoff series and interval per agent."""
    width, height = 760, 400
    xs = np.linspace(80, 700, len(levels))
    lower = min(bounds[0].min() for _, bounds in series.values())
    upper = max(bounds[1].max() for _, bounds in series.values())
    low, high = np.floor(lower - 1), np.ceil(upper + 1)

    def y(value):
        return 286 - 218 * (value - low) / (high - low)

    svg = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}">',
           '<rect width="100%" height="100%" fill="white"/>',
           '<g font-family="sans-serif" font-size="13" fill="#222">',
           '<text x="28" y="31" font-size="20" font-weight="bold">Mean agent payoff</text>',
           '<text x="28" y="51">Controlled logistic opponents · points per episode · 95% scenario intervals</text>']
    for tick in np.linspace(low, high, 5):
        pos = y(tick)
        svg.extend((f'<path d="M60 {pos} H724" stroke="#ddd"/>',
                    f'<text x="51" y="{pos + 4}" text-anchor="end">{tick:g}</text>'))
    for x, level in zip(xs, levels):
        svg.append(f'<text x="{x}" y="311" text-anchor="middle">{level}</text>')
    svg.append(f'<text x="390" y="336" text-anchor="middle">{escape(caption)}</text>')
    for i, ((agent, (mean, bounds)), color) in enumerate(zip(series.items(), COLORS)):
        positions = xs + (i - 1.5) * 8
        points = " ".join(f"{x},{y(value)}" for x, value in zip(positions, mean))
        svg.append(f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="2"/>')
        for x, value, low_ci, high_ci in zip(positions, mean, *bounds):
            bottom, top = y(low_ci), y(high_ci)
            svg.append(f'<path d="M{x} {bottom} V{top} M{x-3} {bottom} h6 M{x-3} {top} h6" stroke="{color}"/>')
            svg.append(f'<circle cx="{x}" cy="{y(value)}" r="4" fill="{color}"/>')
        x = 31 + i * 181
        svg.append(f'<circle cx="{x}" cy="372" r="4" fill="{color}"/>')
        svg.append(f'<text x="{x+9}" y="376">{escape(agent.replace("_", "-").capitalize())}</text>')
    path.write_text("\n".join([*svg, "</g></svg>", ""]), encoding="utf-8")


def save_contrast_plot(path, rows):
    """Plot the three primary paired contrasts for every scenario condition."""
    comparisons = (
        ("history_with_updating", "History when both agents update",
         "Personalized adaptive − population adaptive"),
        ("updating_with_history", "Updating with history",
         "Personalized adaptive − personalized fixed"),
        ("updating_without_history", "Updating without history",
         "Population adaptive − population fixed"),
    )
    columns = (
        ("controlled_logistic", -1, "Harder · shift −1"),
        ("controlled_logistic", 0, "Stable · shift 0"),
        ("controlled_logistic", 1, "Easier · shift +1"),
        ("human_trained", 0, "Human-trained"),
        ("noisy_threshold", 0, "Noisy threshold"),
    )
    sizes, budgets = (0, 1, 3, 5), (1, 3, 5)
    lookup = {(r["contrast"], r["family"], r["shift"], r["history_size"], r["max_offers"]): r
              for r in rows}
    x_start, panel_width, panel_height = 62, 248, 200
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1320 746" '
           'role="img" aria-labelledby="title description">',
           '<title id="title">Paired differences in agent payoff</title>',
           '<desc id="description">Three payoff comparisons by reference history size, offer budget, '
           'and opponent rule, with pointwise 95% scenario-bootstrap intervals.</desc>',
           '<rect width="100%" height="100%" fill="white"/>',
           '<g font-family="sans-serif" font-size="13" fill="#222">',
           '<text x="25" y="30" font-size="22" font-weight="bold">Paired differences in agent payoff</text>',
           '<text x="25" y="54">Points per episode, including failures · pointwise 95% scenario-bootstrap intervals</text>']
    for j, (_, _, label) in enumerate(columns):
        if j == 0:
            svg.append('<text x="423" y="79" text-anchor="middle" font-weight="bold">Controlled logistic</text>')
        svg.append(f'<text x="{x_start + j * panel_width + 113}" y="103" '
                   f'text-anchor="middle" font-weight="bold">{escape(label)}</text>')

    for i, (contrast, row_title, detail) in enumerate(comparisons):
        top = 112 + i * panel_height
        subset = [r for r in rows if r["contrast"] == contrast]
        span = max(2, np.ceil(max(max(abs(r["ci_low"]), abs(r["ci_high"])) for r in subset)))
        half_height = 58

        def y(value):
            return top + 99 - half_height * value / span

        svg.append(f'<text x="25" y="{top+16}" font-size="15" font-weight="bold">'
                   f'{escape(row_title)} · {escape(detail)}</text>')
        for j, (family, shift, _) in enumerate(columns):
            x = x_start + j * panel_width
            xs = [x + 16 + index * 64 for index in range(len(sizes))]
            for tick in (-span, 0, span):
                pos = y(tick)
                stroke = "#707985" if tick == 0 else "#e2e6eb"
                svg.append(f'<path d="M{x} {pos:.2f} h224" stroke="{stroke}"/>')
                if j == 0:
                    svg.append(f'<text x="{x-6}" y="{pos+4:.2f}" text-anchor="end">{tick:g}</text>')
            for index, budget in enumerate(budgets):
                color = COLORS[index]
                positions = [p + (index - 1) * 6 for p in xs]
                estimates = [lookup[contrast, family, shift, size, budget] for size in sizes]
                points = " ".join(f"{pos},{y(r['mean_difference']):.2f}"
                                  for pos, r in zip(positions, estimates))
                svg.append(f'<polyline points="{points}" stroke="{color}" fill="none" stroke-width="1.5"/>')
                for pos, r in zip(positions, estimates):
                    low, high = y(r["ci_low"]), y(r["ci_high"])
                    svg.append(f'<path d="M{pos} {low:.2f} V{high:.2f} M{pos-3} {low:.2f} h6 '
                               f'M{pos-3} {high:.2f} h6" stroke="{color}"/>')
                    svg.append(f'<circle cx="{pos}" cy="{y(r["mean_difference"]):.2f}" r="3.4" fill="{color}"/>')
            for pos, size in zip(xs, sizes):
                svg.append(f'<text x="{pos}" y="{top+176}" text-anchor="middle">{size}</text>')
    svg.append('<text x="620" y="713" text-anchor="end">Reference decisions</text>')
    for i, budget in enumerate(budgets):
        x = 656 + 108 * i
        svg.append(f'<circle cx="{x}" cy="709" r="4" fill="{COLORS[i]}"/>')
        svg.append(f'<text x="{x+9}" y="713">{budget} {"offer" if budget == 1 else "offers"}</text>')
    path.write_text("\n".join([*svg, "</g></svg>", ""]), encoding="utf-8")
