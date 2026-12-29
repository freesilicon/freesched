<!-- Copyright 2026 FreeSilicon Contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->
# FreeSched Workbench — Tactile Precision Design Specification (`v0.1`)

## 1. Surface Architecture

`FreeSched Workbench` uses **Borderless Tonal Surface Architecture (`Edge.NONE`)**. Hierarchy is communicated strictly through calibrated tonal luminance steps rather than card borders, neon outlines, or drop shadows:

- Canvas backdrop (`background`) holds flat `24.dp` tonal cards (`surfaceContainer`), recessed `16.dp` wells (`surfaceContainerLow`), borderless `8.dp` chips and sticky segmented switcher tracks (`surfaceContainerHigh`), and active capsules / focused inputs (`surfaceContainerHighest`).
- `Edge.NONE` (zero borders) is enforced on cards, chips, pills, banners, and secondary buttons. Only `0.5.dp` hairline dividers separate key/value spec rows, and `1.5.dp` focus rings mark active input focus.

## 2. Color Palette

All primary and secondary ink pairings clear WCAG 2.1 AA (`>= 4.5:1`) across the dark and light surface ladders. Android 12+ supports `dynamicDarkColorScheme` / `dynamicLightColorScheme`, falling back to Obsidian Stone (Dark) and Warm Alabaster (Light). Window splash `windowBackground` matches `background` (`#0E0F12` dark / `#F7F7F5` light) for zero-flash launch.

| Role | Obsidian Stone (Dark) | Warm Alabaster (Light) |
| --- | --- | --- |
| `background` | `#0E0F12` | `#F7F7F5` |
| `surfaceContainerLow` | `#14161A` | `#F1F1EE` |
| `surfaceContainer` | `#1B1E24` | `#EAEAE6` |
| `surfaceContainerHigh` | `#23272F` | `#E0E0DA` |
| `surfaceContainerHighest` | `#2D323C` | `#D6D6CE` |
| `inkPrimary` (`onSurface`) | `#F2F3F5` | `#14161A` |
| `inkSecondary` (`onSurfaceVariant`) | `#9BA1AE` | `#5A606D` |

## 3. Mineral Accents & CIELCh Harmonisation

Accents follow the **Mineral Optical Triad** and appear strictly on `6.dp` status dots, `1.5.dp` micro-indicators, active focus rings, and the single primary CTA per viewport:

| Semantic Role | Dark Hex | Light Hex | Authorized Use |
| --- | --- | --- | --- |
| Primary Focus (Slate-Cobalt) | `#7B9ED9` | `#335C99` | Primary CTA, active focus ring (`1.5.dp`) |
| Optical Ready (Sage Emerald) | `#5BB98C` | `#228B5B` | `6.dp` verified driver / pass dot |
| Hardware / Thermal (Warm Quartz) | `#D99B52` | `#B46924` | Thermal caution / app-sandbox EACCES / Stock Vulkan dot |
| Signal Error (Muted Coral) | `#E06C75` | `#C93B47` | Fail-closed mismatch / OOM refusal / crash dot |

Under Material You dynamic theming, when `scheme.primary` chroma `C >= 5.0`, semantic hues rotate toward `scheme.primary` by at most `15.0 deg` in CIELCh (`L=92, C=24` light container / `L=30, C=45` light ink; `L=30, C=30` dark container / `L=90, C=20` dark ink). `tertiary` is reserved strictly for non-status structural markers.

## 4. Typography

Ship **zero bundled fonts**; pair native platform fonts in two registers:

- **Prose Register:** System sans-serif (`FontFamily.Default`), `1.45x` line height, reading measure `<= 680.dp`.
- **Instrument Register:** Sentence-case `FontFamily.Monospace`, `0.sp` letter spacing, `fontFeatureSettings = "tnum"` (tabular numerals) so live tok/s and TTFT counters never jitter:
  - `section`: `12.sp` `SemiBold` | `chip`: `12.5.sp` `Normal` | `meta`: `11.sp` `Normal` | `button`: `14.sp` `Medium`.
- **Anti-Truncation Invariant:** Never place two unbounded `Text` elements in `Arrangement.SpaceBetween`. Every key/value row uses `Arrangement.spacedBy(8.dp)` with `Modifier.weight(1f)` + `maxLines = 1, overflow = TextOverflow.Ellipsis` on the leading label.

## 5. Adaptive Layout & Two-Tier HUD

- **3-Screen Scope (`v0.1`):** Sticky borderless capsule switcher across `Workbench`, `Compare`, and `Hardware` (using `rememberSaveable` + `firstVisibleItemIndex > 0` pinned overlay fallback).
- **`600.dp` Breakpoint:**
  - **Compact (`< 600.dp`):** Single column (`16.dp` gutters) + `24.dp` tonal `ModalBottomSheet` for the Tier-2 Hardware HUD.
  - **Expanded (`>= 600.dp`, unfolded foldables):** Centered `680.dp` measure when solo, transitioning smoothly into a **65/35 dual-pane split rail** when the Hardware HUD is open.
- **Two-Tier Telemetry HUD:** Tier 1 is a glanceable top-chrome pill (`[6.dp dot + backend · tok/s]`); tapping opens Tier 2 (2x2 hero tile grid over hairline key/value spec table).
- **Reduced Motion & Haptics:** Respect `ANIMATOR_DURATION_SCALE == 0f` and use restrained `TextHandleMove` haptics on segment switches.

## 6. Anti-Slop Guardrails

- Reject muddy navy-slate backdrops, neon-cyan borders, rainbow pill soup, raw terminal dumps duplicated above summary chips, promo banners, login walls, and faux-cyberpunk ALL-CAPS tracking.
- Explicitly excluded from `v0.1`: chat history DB/autosave, markdown renderer/syntax highlighter, in-app GGUF downloader, localhost API server, accounts/sync, and marketing copy.
