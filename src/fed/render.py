"""Three comparable PNG meters plus email-safe HTML and plain text."""
from html import escape
import math

VIEWS = [('observed', 'Observed data'), ('nowcast', 'With nowcasts'), ('market', 'Market pricing')]



ORDER = ('cut', 'hold', 'hike')


def _available(record):
    return [v for v in record.get('views', {}).values() if v.get('available')]


def focus_outcomes(record):
    """The two outcomes every dial headlines: most likely on average across views, in cut-hold-hike order."""
    views = _available(record)
    if not views:
        return ('hold', 'hike')
    mean = {k: sum(v['probabilities'][k] for v in views) / len(views) for k in ORDER}
    top = sorted(ORDER, key=lambda k: -mean[k])[:2]
    return tuple(k for k in ORDER if k in top)


def headline(view, focus=None):
    """Same outcomes on every dial, e.g. 'Hold 29% · Hike 70%' (not the 0-100 balance score)."""
    p = view['probabilities']
    focus = focus or tuple(k for k in ORDER if k in sorted(ORDER, key=lambda k: -p[k])[:2])
    return ' · '.join(f"{k.capitalize()} {p[k]:.0%}" for k in focus)


def others(view, focus=None):
    p = view['probabilities']
    focus = focus or ()
    rest = [k for k in ORDER if k not in focus]
    return ' · '.join(f"{k} {p[k]:.0%}" for k in rest)


def disagreement(record):
    """One line when the observed-data model and the market favor different outcomes."""
    views = record.get('views', {})
    model, market = views.get('observed', {}), views.get('market', {})
    if not (model.get('available') and market.get('available')) or model['call'] == market['call']:
        return None
    return (f"Models favor {model['call'].upper()} ({model['probabilities'][model['call']]:.0%}); "
            f"market favors {market['call'].upper()} ({market['probabilities'][market['call']]:.0%}).")


def _dial(ax, view, label, focus=None):
    from matplotlib.patches import Wedge, Circle
    ax.set_xlim(-1.3, 1.3)
    ax.set_ylim(-.65, 1.5)
    ax.set_aspect('equal')
    ax.axis('off')
    available = view.get('available', False)
    ax.text(0, 1.4, label, ha='center', fontsize=12, weight='bold', color='#17263d')
    for start, end, color in ((0, 20, '#059669'), (20, 40, '#6dc8a5'), (40, 60, '#e3bc58'),
                              (60, 80, '#ed9874'), (80, 100, '#dc5057')):
        ax.add_patch(Wedge((0, 0), 1, 180-end*1.8, 180-start*1.8, width=.20,
                           facecolor=color if available else '#e2e8f0', edgecolor='white', linewidth=2))
    # The needle is the cut-hold-hike balance, not a probability: label the axis by outcome.
    ax.text(0, 1.15, 'HOLD', ha='center', va='center', fontsize=9, weight='bold', color='#64748b')
    if available:
        theta = math.radians(180-view['score']*1.8)
        ax.annotate('', xy=(.78*math.cos(theta), .78*math.sin(theta)), xytext=(0,0),
                    arrowprops=dict(arrowstyle='-|>', color='#17263d', lw=2.5, mutation_scale=17))
        ax.add_patch(Circle((0,0), .055, color='#17263d'))
        ax.text(0, -.42, headline(view, focus), ha='center', fontsize=13, weight='bold', color='#17263d')
        ax.text(0, -.66, others(view, focus), ha='center', fontsize=10, color='#475569')
    else:
        ax.text(0, .3, 'Unavailable', ha='center', fontsize=12, color='#64748b')
        ax.text(0, -.3, '—', ha='center', fontsize=25, color='#94a3b8')
    ax.text(-.94, -.18, 'CUT', ha='center', fontsize=9, weight='bold', color='#047857')
    ax.text(.94, -.18, 'HIKE', ha='center', fontsize=9, weight='bold', color='#be343d')


def render_comparison(record, path):
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    fig = Figure(figsize=(8.4, 3.1), dpi=160, facecolor='white')
    FigureCanvasAgg(fig)
    focus = focus_outcomes(record)
    for i, (key, label) in enumerate(VIEWS):
        ax = fig.add_axes([.01+i*.33, .02, .32, .96])
        _dial(ax, record.get('views', {}).get(key, {}), label, focus)
    fig.savefig(path, facecolor='white', dpi=160)


def text_section(record):
    lines = ['FED DECISION MONITOR', f"Next decision: {record.get('meeting_date') or 'unavailable'}"]
    focus = focus_outcomes(record)
    for key, label in VIEWS:
        view = record.get('views', {}).get(key, {})
        if view.get('available'):
            p = view['probabilities']
            lines += [f"{label}: {headline(view, focus)}",
                      f"  Cut {p['cut']:.0%} | Hold {p['hold']:.0%} | Hike {p['hike']:.0%}"]
            if view.get('market_as_of'):
                lines.append(f"  Settlement: {view['market_as_of']}")
        else:
            lines.append(f"{label}: unavailable — {view.get('reason', 'No forecast available.')}")
    if disagreement(record):
        lines.append(disagreement(record))
    lines += record.get('commentary', [])
    review = record.get('postmortem')
    if review:
        lines.append(f"Postmortem ({review['meeting_date']}): {review['text']}")
        for view in review.get('views', {}).values():
            lines.append(f"  {view['label']}: {view['text']}")
    lines.append(record['method'])
    return '\n'.join(lines)


def html_card(record, email=False):
    esc = lambda value: escape(str(value), quote=True)
    content = ''
    if record.get('gauge_file'):
        src = ('cid:' if email else '') + record['gauge_file']
        content += (f'<img src="{esc(src)}" width="568" alt="Fed decision: observed data, with nowcasts, market pricing; details below" '
                    'style="display:block;width:100%;max-width:568px;height:auto;border:0">')
    cells = []
    focus = focus_outcomes(record)
    for key, label in VIEWS:
        view = record.get('views', {}).get(key, {})
        if view.get('available'):
            p = view['probabilities']
            detail = (f'<b>{esc(headline(view, focus))}</b><br>'
                      f'Cut {p["cut"]:.0%}<br>Hold {p["hold"]:.0%}<br>Hike {p["hike"]:.0%}')
            note = ('Settlement '+view['market_as_of']) if view.get('market_as_of') else ('Experimental nowcast inputs' if key == 'nowcast' else 'Research model')
        else:
            detail = 'Unavailable'
            note = view.get('reason', 'No forecast available.')
        cells.append(f'<td width="33%" valign="top" style="padding:8px 6px;border:1px solid #e2e8f0;'
                     f'font-size:12px;line-height:1.5;color:#334155"><b>{esc(label)}</b><br>{detail}'
                     f'<div style="font-size:10px;color:#64748b;margin-top:6px">{esc(note)}</div></td>')
    content += '<table role="presentation" width="100%" cellpadding="0" cellspacing="0" style="border-collapse:collapse"><tr>'+''.join(cells)+'</tr></table>'
    if disagreement(record):
        content += ('<div style="background:#fff7ed;border-left:3px solid #ea580c;padding:10px 14px;'
                    'font-size:12px;line-height:1.5;color:#7c2d12;margin-top:12px">'
                    f'<b>Models and market disagree.</b> {esc(disagreement(record))}</div>')
    content += ('<div style="background:#f1f5f9;border-left:3px solid #64748b;padding:12px 14px;'
                'font-size:12px;line-height:1.6;color:#334155;margin-top:12px"><b>What changed</b><br>'
                + '<br>'.join(esc(s) for s in record.get('commentary', [])) + '</div>')
    review = record.get('postmortem')
    if review:
        detail = '<br>'.join(f"<b>{esc(v['label'])}:</b> {esc(v['text'])}" for v in review.get('views', {}).values())
        content += (f'<div style="background:#eff6ff;border-left:3px solid #2563eb;padding:12px 14px;'
                    f'font-size:12px;line-height:1.6;color:#1e3a5f;margin-top:10px">'
                    f'<b>Postmortem · {esc(review["meeting_date"])}</b><br>{esc(review["text"])}<br>{detail}</div>')
    content += ('<div style="font-size:10px;line-height:1.6;color:#64748b;margin-top:12px">'
                '0 = certain cut · 50 = neutral · 100 = certain hike. Score = P(hike) + ½ P(hold), scaled to 100.<br>'
                'Model probabilities are under evaluation. Market estimates assume adjacent 25bp outcomes and a stable EFFR/target spread; not an official FedWatch quote.</div>')
    return ('<table role="presentation" width="100%" cellpadding="0" cellspacing="0" '
            'style="background:#fff;border:1px solid #e2e8f0;border-top:3px solid #475569;'
            'border-radius:12px;margin:0 0 16px"><tr><td style="padding:16px 18px">'
            '<div style="font-size:16px;font-weight:800;color:#0f172a">Fed decision monitor</div>'
            f'<div style="font-size:12px;color:#64748b;margin-top:4px">Next decision: '
            f'{esc(record.get("meeting_date") or "calendar unavailable")} · as of {esc(record["as_of"])}</div>'
            f'{content}</td></tr></table>')
