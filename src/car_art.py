"""Simple side-view car illustrations (SVG) by body type and colour -- drawn here, no photos."""

COLOURS = {
    "white": "#f3f3f0", "silver": "#c3c7cc", "grey": "#8a9099", "gray": "#8a9099", "black": "#2a2c30",
    "red": "#c23b32", "blue": "#2e5ea8", "brown": "#7a5638", "maroon": "#7a2030", "orange": "#e07a2a",
    "green": "#3d7a4c", "yellow": "#e8c33a", "beige": "#d8c9a6", "gold": "#c9a54a", "purple": "#6a4a8f",
    "bronze": "#9c6b3c", "violet": "#6a4a8f",
}
DEFAULT = "#5d6b7d"

# body outline, window outline -- front of the car on the right; ground at y = 100
SHAPES = {
    "Hatchback": (
        "M30,91 L30,56 Q31,42 46,38 L66,33 Q72,31 80,31 L168,31 Q178,31 186,38 L212,58 "
        "L262,63 Q276,65 278,76 L280,88 Q280,92 275,92 L34,92 Q30,92 30,91 Z",
        "M44,56 L48,44 Q50,39 58,37 L82,36 L82,56 Z M88,36 L164,36 Q172,36 178,42 L196,56 L88,56 Z"),
    "Sedan": (
        "M14,90 L14,69 Q16,62 30,61 L72,58 L104,37 Q110,33 120,33 L176,33 Q186,33 194,39 L220,58 "
        "L270,63 Q284,65 286,75 L288,88 Q288,92 283,92 L18,92 Q14,92 14,90 Z",
        "M80,57 L106,40 Q111,37 120,37 L140,37 L140,57 Z M146,37 L174,37 Q182,37 188,42 L208,57 L146,57 Z"),
    "SUV": (
        "M16,90 L16,47 Q17,32 33,30 L182,28 Q192,28 199,35 L224,56 L274,60 Q287,62 288,73 L288,88 "
        "Q288,92 283,92 L20,92 Q16,92 16,90 Z",
        "M28,52 L30,40 Q31,35 38,35 L90,34 L90,52 Z M96,34 L140,33 L140,52 L96,52 Z "
        "M146,33 L180,33 Q188,33 194,39 L210,52 L146,52 Z"),
    "MUV": (
        "M12,90 L12,44 Q13,30 29,29 L194,27 Q204,27 211,34 L238,58 L276,62 Q288,64 289,74 L289,88 "
        "Q289,92 284,92 L16,92 Q12,92 12,90 Z",
        "M24,50 L26,38 Q27,33 34,33 L84,32 L84,50 Z M90,32 L140,31 L140,50 L90,50 Z "
        "M146,31 L192,31 Q199,31 204,37 L220,50 L146,50 Z"),
    "Pickup": (
        "M12,90 L12,58 L118,58 L118,34 Q119,29 127,29 L180,29 Q189,29 195,35 L220,56 L272,60 "
        "Q286,62 287,73 L288,88 Q288,92 283,92 L16,92 Q12,92 12,90 Z",
        "M126,52 L127,38 Q128,34 134,34 L176,34 Q183,34 188,39 L204,52 Z"),
    "Coupe": (
        "M16,90 L16,72 Q18,65 34,63 L82,59 L120,41 Q127,37 138,37 L170,37 Q181,38 191,45 L224,61 "
        "L276,66 Q287,68 288,78 L288,88 Q288,92 283,92 L20,92 Q16,92 16,90 Z",
        "M92,58 L122,44 Q128,41 138,41 L168,41 Q177,42 185,48 L204,58 Z"),
}
ALIASES = {"Minivans": "MUV", "Pickup Trucks": "Pickup", "Convertibles": "Coupe", "Wagon": "Hatchback"}
WHEELS = {"Hatchback": (78, 228), "Sedan": (74, 232), "SUV": (74, 234), "MUV": (72, 236),
          "Pickup": (72, 234), "Coupe": (76, 234)}
REAR = {"Hatchback": 30, "Sedan": 14, "SUV": 16, "MUV": 12, "Pickup": 12, "Coupe": 16}


def car_svg(body_type, colour, width=340):
    kind = ALIASES.get(body_type, body_type)
    kind = kind if kind in SHAPES else "Sedan"
    body, windows = SHAPES[kind]
    fill = COLOURS.get(str(colour).strip().lower(), DEFAULT)
    rw, fw = WHEELS[kind]
    wheel = lambda x: (f'<circle cx="{x}" cy="92" r="17" fill="#1e2024"/>'
                       f'<circle cx="{x}" cy="92" r="8.5" fill="#b9bec5"/>'
                       f'<circle cx="{x}" cy="92" r="3" fill="#6b7078"/>')
    return f"""
<svg viewBox="0 0 300 120" width="{width}" xmlns="http://www.w3.org/2000/svg" role="img"
     aria-label="{kind} illustration">
  <ellipse cx="150" cy="110" rx="138" ry="6" fill="rgba(0,0,0,0.13)"/>
  <path d="{body}" fill="{fill}" stroke="rgba(0,0,0,0.30)" stroke-width="1.4" stroke-linejoin="round"/>
  <path d="{windows}" fill="#2c3a4a" fill-opacity="0.85" stroke="rgba(255,255,255,0.35)" stroke-width="0.8"/>
  <path d="M{REAR[kind] + 4},74 L282,74" stroke="rgba(0,0,0,0.12)" stroke-width="1.2"/>
  <rect x="276" y="68" width="10" height="5" rx="2" fill="#f5e6a8"/>
  <rect x="{REAR[kind]}" y="66" width="6" height="5" rx="2" fill="#c0392b"/>
  <circle cx="{rw}" cy="92" r="21" fill="rgba(0,0,0,0.18)"/><circle cx="{fw}" cy="92" r="21" fill="rgba(0,0,0,0.18)"/>
  {wheel(rw)}{wheel(fw)}
</svg>"""
