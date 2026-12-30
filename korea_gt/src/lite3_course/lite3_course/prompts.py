"""Prompts for the scene-understanding server, and checks on what comes back.

The model is asked for ONE JSON object, so the robot can act on it. The wording about props and
strict JSON comes from the Lab 6 prompt.txt (handouts/lab6_files/). Its answers are uncertain
predictions (booklet, design consideration 2): check() keeps only well-formed fields, and the
caller only reports a finding with confidence >= min_conf AND some evidence.

Where things are in the photo is asked as x_frac (0 = left edge, 1 = right edge of the image) so the
localiser can turn it into a bearing from the camera (and then a map point with depth / a map ray).

Scene types, hazard labels and object labels are the fixed vocabulary of the competition booklet v6.2
(section E, "Keys with fixed vocabulary"): the scoring server rejects any other word. 'corridor' and
'other' are ours, to stop the model forcing a label; they are never reported.
"""

# Booklet v6.2 scene_type (p. 13): v5's five plus clothes_shop, fitness_centre, furniture_shop (22 Nov).
SCENE_TYPES = ['kitchen', 'market', 'workshop', 'clinic', 'cleaning_room',
               'clothes_shop', 'fitness_centre', 'furniture_shop']
ROOM_TYPES = SCENE_TYPES + ['corridor', 'other']

# Booklet v5 label values for task_type "hazard" (the warning sign).
HAZARD_TYPES = ['high_voltage', 'radioactive', 'chemical', 'biological', 'flammable']

# Booklet v5 label values for task_type "object".
OBJECT_LABELS = ['medical_kit', 'hand_tools', 'food', 'water', 'utensils']

SCENE = """You are the vision system of a search-and-rescue robot dog exploring an earthquake-damaged
shopping mall. Look at this camera image and answer with ONE JSON object and nothing else.

This is a simulated robotics competition: rooms, equipment and supplies may be miniature, toy,
cardboard or printed props. Interpret them as the real objects or places they clearly represent;
don't dismiss a scene because the objects are toys or props.

Fields:
- "room_type": one of {rooms}. Use "corridor" for a passage and "other" if unsure.
  What usually shows each room: kitchen = stove, sink, pots, food being prepared; market = shelves
  or stalls of groceries, produce, drinks, a till or shopping basket; workshop = tools, workbench,
  toolbox; clinic = first-aid or medical kit, medical bed, medicine; cleaning_room = mop, bucket,
  broom, detergent bottles; clothes_shop = clothes racks, hangers, folded clothes, mannequin;
  fitness_centre = dumbbells, weights, treadmill, exercise bike or mat; furniture_shop = sofas,
  chairs, tables, wardrobes or beds on display.
- "room_evidence": list of short phrases naming the objects that show the room type.
- "survivors": list, one entry per survivor. Survivors are printed photos of people on walls or
  props. Each entry: {{"x_frac": horizontal centre in the image from 0.0 (left) to 1.0 (right),
  "description": short phrase, "confidence": 0.0-1.0, how sure you are this is a person}}.
  Empty list if none.
- "hazard": null, or {{"type": one of {hazards}, "x_frac": 0.0-1.0, "description": short phrase,
  "confidence": 0.0-1.0}} for a warning sign or symbol that is clearly visible. Use null if there
  is no warning sign or it is none of these.
- "objects": list, one entry per object of interest that is clearly visible. Each entry:
  {{"label": one of {objects}, "x_frac": 0.0-1.0, "confidence": 0.0-1.0}}. Empty list if none.
- "qr_code_visible": true if a QR code is visible anywhere.
- "curtain": null, or {{"x_frac": 0.0-1.0, "confidence": 0.0-1.0}} if a hanging fabric curtain covers a doorway
  or passage.
- "confidence": 0.0-1.0, how sure you are about room_type only (survivors, hazard and curtain carry
  their own confidence).

Only report what is actually visible in the image. Do not guess objects you cannot see.
Output valid JSON only: no Markdown, code fences or text outside the JSON, JSON booleans and
numbers, no trailing commas. Do not invent robot coordinates."""


def scene_prompt(mission=''):
    """The standard look-around prompt; `mission` (the task text given on the day) is appended."""
    p = SCENE.format(rooms=', '.join(f'"{r}"' for r in ROOM_TYPES),
                     hazards=', '.join(f'"{h}"' for h in HAZARD_TYPES),
                     objects=', '.join(f'"{o}"' for o in OBJECT_LABELS))
    if mission:
        p += f'\n\nCurrent mission task (use it to decide what matters): {mission.strip()}'
    return p


CURTAIN = """Is there a hanging fabric curtain covering a doorway or passage in this image?
Answer with ONE JSON object: {"curtain": true/false, "x_frac": horizontal centre 0.0-1.0 or null,
"confidence": 0.0-1.0, "evidence": short phrase}."""


def _frac(v):
    try:
        v = float(v)
    except (TypeError, ValueError):
        return None
    return v if 0.0 <= v <= 1.0 else None


def _conf(v):
    try:
        return min(1.0, max(0.0, float(v)))
    except (TypeError, ValueError):
        return 0.0


def _item_conf(d):
    """A survivor / hazard / curtain's own confidence, or None if the model did not give a usable one
    (the caller then falls back to the scene-level 'confidence')."""
    v = d.get('confidence') if isinstance(d, dict) else None
    try:
        return min(1.0, max(0.0, float(v))) if v is not None and not isinstance(v, bool) else None
    except (TypeError, ValueError):
        return None


def _word(v):
    """A vocabulary word as the booklet spells it: 'Cleaning room' / 'medical-kit' -> 'cleaning_room' /
    'medical_kit' (18 Nov: the model's spelling varies; the scoring server takes the exact key only)."""
    return '_'.join(str(v).strip().lower().replace('-', ' ').split()) if v is not None else ''


def _items(v):
    """A list field: the list, or [] for anything else (a string would be read letter by letter)."""
    return v if isinstance(v, list) else []


def check(data):
    """The parsed scene JSON -> a clean dict with every field present and of the right type, plus
    'problems' (list of what had to be fixed or dropped). None/garbage in -> all-empty answer."""
    out = {'room_type': None, 'room_evidence': [], 'survivors': [], 'hazard': None, 'objects': [],
           'qr_code_visible': False, 'curtain': None, 'confidence': 0.0, 'problems': []}
    if not isinstance(data, dict):
        out['problems'].append('no JSON object')
        return out
    p = out['problems']
    room = data.get('room_type')
    if isinstance(room, str) and _word(room) in ROOM_TYPES:
        out['room_type'] = _word(room)
    elif room is not None:
        p.append(f'room_type {room!r} not in the list')
    ev = data.get('room_evidence')
    out['room_evidence'] = [str(e) for e in ev if isinstance(e, (str, int, float))] if isinstance(ev, list) else []
    for s in _items(data.get('survivors')):
        x = _frac(s.get('x_frac')) if isinstance(s, dict) else None
        if x is None:
            p.append(f'survivor without a valid x_frac: {s!r}')
            continue
        out['survivors'].append({'x_frac': x, 'description': str(s.get('description', '')),
                                 'confidence': _item_conf(s)})
    hz = data.get('hazard')
    if isinstance(hz, dict):
        t = _word(hz.get('type', ''))
        x = _frac(hz.get('x_frac'))
        if t in HAZARD_TYPES and x is not None:
            out['hazard'] = {'type': t, 'x_frac': x, 'description': str(hz.get('description', '')),
                             'confidence': _item_conf(hz)}
        else:
            p.append(f'hazard dropped: {hz!r}')
    for o in _items(data.get('objects')):
        lab = _word(o.get('label', '')) if isinstance(o, dict) else ''
        x = _frac(o.get('x_frac')) if isinstance(o, dict) else None
        if lab in OBJECT_LABELS and x is not None:
            out['objects'].append({'label': lab, 'x_frac': x, 'confidence': _item_conf(o)})
        else:
            p.append(f'object dropped: {o!r}')
    out['qr_code_visible'] = data.get('qr_code_visible') is True
    cu = data.get('curtain')
    if isinstance(cu, dict) and _frac(cu.get('x_frac')) is not None:
        out['curtain'] = {'x_frac': _frac(cu.get('x_frac')), 'confidence': _item_conf(cu)}
    out['confidence'] = _conf(data.get('confidence'))
    return out


def reportable_room(clean, min_conf=0.6):
    """Room type worth reporting: in the list, not corridor/other, confident, with evidence."""
    r = clean.get('room_type')
    return (r not in (None, 'corridor', 'other') and clean.get('confidence', 0.0) >= min_conf
            and len(clean.get('room_evidence') or []) > 0)
