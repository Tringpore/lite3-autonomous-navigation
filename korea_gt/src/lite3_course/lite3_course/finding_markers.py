"""What cv_findings shows in RViz (/findings/markers): one marker per finding. No ROS (plain dicts).

  room       a flat square over the room's cell, with its scene type ('clinic') above it
  survivor   red ball        hazard  orange ball      object  green ball
  qr         blue ball       curtain grey ball        other   grey ball
Each ball has its label above it ('survivor 0.90', 'flammable 0.80', 'QR: go left'). A finding whose
position is not known ('seen from the robot's pose') is drawn faint, its label ending in ' ?'.

Everything a room photo files in the room (19 Nov: what it saw along a ray through the room's cell)
sits at the room's centre: those balls are spread on a small circle round
it (SPREAD m, more when many: GAP m between neighbours), so they don't hide each other.
"""
import math

COLOURS = {'survivor': (0.90, 0.20, 0.20), 'hazard': (1.00, 0.55, 0.00), 'object': (0.20, 0.70, 0.25),
           'qr': (0.20, 0.45, 1.00), 'room': (0.55, 0.35, 0.80), 'curtain': (0.60, 0.60, 0.60),
           'person': (0.90, 0.50, 0.60), 'other': (0.55, 0.55, 0.55)}
ORDER = ('survivor', 'hazard', 'object', 'qr', 'person', 'curtain', 'other')
SPREAD = 0.25          # m: the circle round a shared point (larger with more findings:
GAP = 0.3              # m between neighbours on it, so their labels don't run together)
SAME = 0.05            # m: findings this close share a point
BALL = 0.16            # m
ROOM_SIZE = 0.9        # m: the room's square (a cell is 1.02 m)


def label(f):
    """The text shown above a finding."""
    k, lab, c = f.get('kind'), str(f.get('label') or ''), float(f.get('confidence') or 0.0)
    if k == 'room':
        text = lab
    elif k == 'qr':
        text = 'QR: ' + (lab if len(lab) <= 24 else lab[:23] + '...')
    elif k == 'survivor':
        text = f'survivor {c:.2f}'
    else:
        text = f'{lab} {c:.2f}'
    return text + ('' if f.get('position_known', True) else ' ?')


def layout(finds):
    """finds: Finding dicts (id, kind, label, x, y, confidence, position_known). Returns marker specs:
    {'ns', 'shape' ('sphere' | 'cube' | 'text'), 'x', 'y', 'z', 'scale' (sx, sy, sz), 'rgba', 'text'},
    two per finding (the shape, then its label)."""
    groups = {}
    for f in finds:
        key = (round(float(f['x']) / SAME), round(float(f['y']) / SAME))
        groups.setdefault(key, []).append(f)
    out = []
    for key in sorted(groups):
        g = groups[key]
        rooms = sorted((f for f in g if f.get('kind') == 'room'), key=lambda f: str(f.get('id')))
        balls = sorted((f for f in g if f.get('kind') != 'room'),
                       key=lambda f: (ORDER.index(f['kind']) if f.get('kind') in ORDER else len(ORDER),
                                      str(f.get('id'))))
        for f in rooms:
            r, gr, b = COLOURS['room']
            x, y = float(f['x']), float(f['y'])
            out.append({'ns': 'room', 'shape': 'cube', 'x': x, 'y': y, 'z': 0.01,
                        'scale': (ROOM_SIZE, ROOM_SIZE, 0.02), 'rgba': (r, gr, b, 0.25), 'text': ''})
            out.append({'ns': 'room', 'shape': 'text', 'x': x, 'y': y, 'z': 0.75, 'scale': (0.0, 0.0, 0.14),
                        'rgba': (r, gr, b, 1.0), 'text': label(f)})
        n = len(balls)
        radius = max(SPREAD, GAP / (2 * math.sin(math.pi / n))) if n > 1 else 0.0
        for k, f in enumerate(balls):
            x, y = float(f['x']), float(f['y'])
            if n > 1:
                a = math.pi / 2 + 2 * math.pi * k / n
                x, y = x + radius * math.cos(a), y + radius * math.sin(a)
            kind = f.get('kind') if f.get('kind') in COLOURS else 'other'
            r, gr, b = COLOURS[kind]
            alpha = 1.0 if f.get('position_known', True) else 0.35
            out.append({'ns': kind, 'shape': 'sphere', 'x': x, 'y': y, 'z': 0.3, 'scale': (BALL, BALL, BALL),
                        'rgba': (r, gr, b, alpha), 'text': ''})
            out.append({'ns': kind, 'shape': 'text', 'x': x, 'y': y, 'z': 0.5, 'scale': (0.0, 0.0, 0.1),
                        'rgba': (1.0, 1.0, 1.0, max(alpha, 0.6)), 'text': label(f)})
    return out
