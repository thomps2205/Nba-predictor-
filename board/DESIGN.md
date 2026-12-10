# DESIGN.md — NBA model board

> A night-time control desk for one slate of games: every number visible at once, glowing only where the model has something to say.

Made with the xiaopu-ai/web-design skill. Scene: **Dashboard / data panel**. Style seed: **Dark Tech (暗黑科技)**, held to the restrained motion of "dark but restrained" (seed blend rule: palette and type from Dark Tech, motion and decoration from Minimal Pure).

## 1. Visual Theme & Atmosphere

**Style**: Dark Tech, restrained
**Keywords**: night, precise, instrument panel, glow on signal, dense, calm, numeric
**Tone**: confident and exact, NOT casino, neon-noisy or hype
**Feel**: a broadcast truck's stat monitor during the 7pm tip-offs. Dark glass, cyan readouts, nothing moving unless it means something.

**Interaction Tier**: L1 (polished static). The dashboard scene baseline forbids scroll reveal because information must be visible immediately.
**Dependencies**: CSS only, plus about 40 lines of vanilla JS (count-up numbers, spotlight hover, market tabs, section nav).

## 2. Color Palette & Roles

```css
:root {
  /* Backgrounds */
  --bg: #0B0B0F;                         /* page */
  --surface: rgba(255,255,255,0.03);     /* cards */
  --surface-alt: #111118;                /* nav strip, table heads */
  --surface-hover: rgba(255,255,255,0.06);

  /* Borders */
  --border: rgba(255,255,255,0.08);
  --border-hover: rgba(0,212,255,0.45);

  /* Text */
  --text: #F0F0F0;
  --text-secondary: #B4B4BC;
  --text-tertiary: #8B8B8B;

  /* Accent: model = cyan, secondary = violet */
  --accent: #00D4FF;
  --accent-hover: #5BE4FF;
  --accent-2: #8B5CF6;
  --vegas: #E6E6EA;                      /* the market: neutral, bright */
  --vegas-dim: #2A2A33;
  --accent-dim: #0E3A47;

  /* RGB variants for rgba() */
  --bg-rgb: 11,11,15;
  --accent-rgb: 0,212,255;
  --accent-2-rgb: 139,92,246;

  /* Semantic */
  --success: #22D39B;
  --error: #FF5470;
  --warning: #FFB547;
}
```

**Color Rules:**
- Every colour is referenced via a variable; no hex in components.
- Cyan always means **the model**, and neutral white always means **Vegas**. They are never swapped.
- Overs are cyan and unders are violet. Warning amber is used only for disagreement verdicts.
- One glow per card at most (verdict or spotlight), never both at rest.

## 3. Typography Rules

**Font Stack:**
```css
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@500;700&family=Inter:wght@400;500;600&family=Fira+Code:wght@500&display=swap');
--font-head: "Space Grotesk", system-ui, sans-serif;
--font-body: "Inter", system-ui, sans-serif;
--font-mono: "Fira Code", ui-monospace, monospace;
```

| Role | Font | Size | Weight | Line Height | Letter Spacing |
|------|------|------|--------|-------------|----------------|
| Page H1 | Space Grotesk | clamp(1.5rem, 3vw, 2rem) | 700 | 1.1 | -0.02em |
| Section H2 | Space Grotesk | 1.25rem | 700 | 1.2 | -0.01em |
| Card title (matchup) | Space Grotesk | 1.125rem | 700 | 1.2 | — |
| KPI number | Fira Code | clamp(1.5rem, 3vw, 2rem) | 500 | 1 | -0.02em |
| Body | Inter | 0.875rem (dashboard) / 0.9375rem phone | 400 | 1.5 | — |
| Label | Inter | 0.75rem | 500 | 1.3 | 0.01em |
| Numbers in tables | Fira Code | 0.8125rem | 500 | 1.4 | — (tabular) |

**Typography Rules:**
- Headings use weight 700 or more and body text 400 or more; nothing is set below 12px.
- All figures use Fira Code or tabular-nums so columns align.
- Labels use sentence case, never tracked capitals.
- **NEVER use**: Bricolage Grotesque, Orbitron, any script font, or a system serif.

**Text Decoration** (from text-decoration-rules.md, Dark Tech column):
- Hero h1: gradient applies only to the key number phrase (cyan → violet). No glow, because it's below 80px.
- Section h2: no gradient (optional in the table; skipped to keep the restraint).
- Body text: no decoration.

## 4. Component Stylings

### Buttons (market tabs, nav links)
```css
.btn{font:500 .875rem var(--font-body);min-height:44px;padding:0 16px;border-radius:999px;border:1px solid var(--border);background:transparent;color:var(--text-secondary);cursor:pointer;transition:border-color .15s,color .15s,background .15s}
.btn:hover{border-color:var(--border-hover);color:var(--text)}
.btn:active{background:var(--surface-hover)}
.btn:focus-visible{outline:2px solid var(--accent);outline-offset:2px}
.btn[aria-pressed=true]{background:var(--accent);border-color:var(--accent);color:var(--bg)}
.btn:disabled{opacity:.4;cursor:not-allowed}
```

### Cards (games, KPI)
```css
.card{position:relative;background:var(--surface);border:1px solid var(--border);border-radius:12px;padding:16px;transition:border-color .2s}
.card::before{content:"";position:absolute;inset:0;border-radius:inherit;pointer-events:none;opacity:0;transition:opacity .2s;
  background:radial-gradient(320px circle at var(--mx,50%) var(--my,50%),rgba(var(--accent-rgb),.08),transparent 60%)}
.card:hover{border-color:var(--border-hover)}          /* dashboard rule: border highlight, no lift */
.card:hover::before{opacity:1}                         /* SpotlightCard, rAF-throttled pointermove */
.card:focus-within{border-color:var(--border-hover)}
```

### Navigation (sticky section strip)
```css
.nav{position:sticky;top:0;z-index:5;background:rgba(var(--bg-rgb),.85);backdrop-filter:blur(10px);border-bottom:1px solid var(--border)}
.nav a{color:var(--text-tertiary);text-decoration:none;min-height:44px;display:inline-flex;align-items:center;padding:0 12px}
.nav a:hover,.nav a[aria-current=true]{color:var(--text)}
.nav a:focus-visible{outline:2px solid var(--accent)}
```

### Links
```css
a{color:var(--accent);text-underline-offset:3px}
a:hover{color:var(--accent-hover)}
```

### Tags / Badges (verdicts, O/U)
```css
.tag{display:inline-flex;align-items:center;gap:6px;font:500 .75rem var(--font-body);padding:4px 10px;border-radius:999px;border:1px solid var(--border);color:var(--text-secondary)}
.tag.warn{border-color:rgba(255,181,71,.5);color:var(--warning);background:rgba(255,181,71,.08)}
.o{color:var(--accent)} .u{color:var(--accent-2)}
```

### Probability split bar
A 28px track split into an away segment and a home segment, each labelled inside with team and %. The favoured segment is solid (cyan for the model, white for Vegas), the other is dim. Model and Vegas rows sit on the same width so the split points can be compared vertically.

### Data grid (Winner by / Total / Model score)
A three-column CSS grid (label | Model | Vegas) with 1px `--border` hairlines between rows. Values are right-aligned in Fira Code; the model-score value spans both value columns.

### Tables (props)
Rows get `--surface-hover` on hover. The header row uses `--surface-alt`. Numeric cells are right-aligned and tabular.

## 5. Layout Principles

**Container:** max width 1240px; padding max(4vw,16px).
**Spacing scale:** sections 24–32px, component gap 12–16px, card padding 16px (12px on phones).
**Grid:**
```css
.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:12px}
.games{display:grid;grid-template-columns:repeat(auto-fill,minmax(min(100%,360px),1fr));gap:14px}
.split{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1fr);gap:16px}
```
The scene asks for a sidebar, but a sidebar can't fit a phone, so it is replaced by a sticky top strip of section links (allowed in the scene's collapse rule).

## 6. Depth & Elevation

| Level | Treatment | Use |
|-------|-----------|-----|
| Flat | none | page, tables |
| Surface | `--surface` fill + 1px `--border` | cards, KPI tiles |
| Hover | border → `--border-hover` + spotlight gradient | cards under pointer |
| Signal | `box-shadow:0 0 0 1px rgba(var(--accent-rgb),.35), 0 0 24px rgba(var(--accent-rgb),.12)` | the one headline KPI |
| Overlay | `rgba(var(--bg-rgb),.85)` + blur(10px) | sticky nav only |

## 7. Animation & Interaction

**Motion Philosophy**: only opacity and transform; motion confirms data, never decorates it.
**Tier**: L1

### Dependencies
None.

- **Entrance**: the page fades in over 0.4s, and cards stagger 30ms each (opacity plus translateY 6px), all within 0.6s.
- **Numbers**: KPI figures count up over 0.8s on load (the dashboard "number roll" rule).
- **Bars**: split-bar segments grow from 50/50 to their value over 0.6s (scaleX).
- **Hover**: card border highlight plus a spotlight that follows the pointer (rAF-throttled, `(hover:hover)` only); table rows change background on hover.
- **Click**: the market tabs swap the table instantly. Prop drawers open with a native `<details>`.
- **Reduced motion**: `@media (prefers-reduced-motion: reduce)` turns off every animation and transition; numbers show their final value.

## 8. Do's and Don'ts

**Do**
1. Keep cyan = model and white = Vegas everywhere.
2. Show every number at load; nothing waits on scroll.
3. Right-align and tabular-align every figure.
4. Label estimates (italic lines) and untested signals (prop leans) in plain words.
5. Give every interactive element hover and focus-visible states and 44px targets.

**Don't**
1. Don't use scroll-reveal animations (dashboard rule).
2. Don't lift cards on hover; it shifts dense data.
3. Don't apply `filter: blur()` to anything that moves.
4. Don't use more than one glowing element at rest.
5. Don't use tracked-caps eyebrows, emoji icons or gradient body text.
6. Don't use colour alone for meaning: O/U and verdicts carry text too.
7. Don't let any table or bar widen a 360px screen.
8. Don't present leans as bets.

## 9. Responsive Behavior

| Breakpoint | Behaviour |
|-----------|-----------|
| ≥ 1024px | KPI row of 4, game cards 3-up, Elo and record side by side |
| 600–1023px | KPI 2–4 up (auto-fit), game cards 2-up, sections stacked |
| < 600px | KPI 2×2, cards 1-up with 12px padding, nav strip scrolls sideways, prop tables in their own horizontal scroller, body 15px |

Touch targets are at least 44×44px. Spotlight hover is off on touch devices. Nothing may overflow sideways at 360px.

## 10. Prop research view (added)

The default view, modelled on prop-research tools: player header with line stepper (book line, estimated line, or alt line), market tabs (12 markets incl. combos), window segmented control (L5 / L10 / L20 / H2H / Season), hit-rate summary, a bar chart of every game in the window against a dashed line (green = over, red = under, combo markets stacked by component with values inside), supporting averages, and a side panel with Matchup (opponent allowances and rank by position group), Injuries (both teams), and Insights (model projection and chance, streaks, home/away, minutes trend, H2H, injury boost).
Below it, a Prop finder table with search, game filter and sort, and hit-rate cells tinted on a five-step green-to-red scale (`.h0`–`.h4`). Tapping a row loads that player into the view above.
Views switch on the URL hash (#research, #boosts, #games, #props, #model), and only one is shown at a time. Data loads from `data.json`, with a loading line shown first.
