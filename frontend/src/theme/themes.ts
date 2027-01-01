/** Surface theme & accent color definitions persisted in localStorage. */

export type SurfaceThemeId =
  | 'pure-black'
  | 'carbon-graphite'
  | 'midnight-navy'
  | 'forest-onyx'
  | 'crimson-noir'
  | 'crisp-white'
  | 'warm-paper';

export type AccentColorId =
  | 'electric-blue'
  | 'emerald-green'
  | 'violet-purple'
  | 'crimson-red'
  | 'amber-gold'
  | 'cyan-teal'
  | 'monochrome';

export interface SurfaceThemeMeta {
  id: SurfaceThemeId;
  label: string;
  description: string;
  isDark: boolean;
  canvasHex: string;
  cardHex: string;
  panelHex: string;
  borderHex: string;
  textHex: string;
  mutedHex: string;
}

export interface AccentColorMeta {
  id: AccentColorId;
  label: string;
  swatchHex: string;
  darkHex: string;
  lightHex: string;
  secondaryDarkHex: string;
  secondaryLightHex: string;
}

export const STORAGE_KEYS = {
  surfaceTheme: 'veritrace-surface-theme',
  accentColor: 'veritrace-accent',
  lastDarkTheme: 'veritrace-last-dark-theme',
  lastLightTheme: 'veritrace-last-light-theme',
} as const;

export const DEFAULT_SURFACE_THEME: SurfaceThemeId = 'pure-black';
export const DEFAULT_ACCENT_COLOR: AccentColorId = 'electric-blue';

export const SURFACE_THEMES: SurfaceThemeMeta[] = [
  {
    id: 'pure-black',
    label: 'Pure Black',
    description: 'OLED #000000 canvas, neutral zinc cards',
    isDark: true,
    canvasHex: '#000000',
    cardHex: '#09090b',
    panelHex: '#111113',
    borderHex: '#222226',
    textHex: '#f4f4f5',
    mutedHex: '#a1a1aa',
  },
  {
    id: 'carbon-graphite',
    label: 'Carbon Graphite',
    description: 'Deep neutral charcoal gray',
    isDark: true,
    canvasHex: '#0c0c0e',
    cardHex: '#141417',
    panelHex: '#1b1b20',
    borderHex: '#2a2a32',
    textHex: '#f4f4f6',
    mutedHex: '#a1a1aa',
  },
  {
    id: 'midnight-navy',
    label: 'Midnight Navy',
    description: 'Original slate/navy dark lab palette',
    isDark: true,
    canvasHex: '#090d16',
    cardHex: '#0f1624',
    panelHex: '#141d2f',
    borderHex: '#1e293b',
    textHex: '#f1f5f9',
    mutedHex: '#94a3b8',
  },
  {
    id: 'forest-onyx',
    label: 'Forest Onyx',
    description: 'Subtle emerald-black depth',
    isDark: true,
    canvasHex: '#050a08',
    cardHex: '#0b120f',
    panelHex: '#111b16',
    borderHex: '#1f3129',
    textHex: '#eef5f1',
    mutedHex: '#96b0a4',
  },
  {
    id: 'crimson-noir',
    label: 'Crimson Noir',
    description: 'Subtle warm noir-black depth',
    isDark: true,
    canvasHex: '#0a0607',
    cardHex: '#120b0d',
    panelHex: '#1a1114',
    borderHex: '#2f1e23',
    textHex: '#f7eff1',
    mutedHex: '#b49ba2',
  },
  {
    id: 'crisp-white',
    label: 'Crisp White',
    description: 'Pure high-contrast light mode',
    isDark: false,
    canvasHex: '#f8fafc',
    cardHex: '#ffffff',
    panelHex: '#f1f5f9',
    borderHex: '#e2e8f0',
    textHex: '#0f172a',
    mutedHex: '#475569',
  },
  {
    id: 'warm-paper',
    label: 'Warm Paper',
    description: 'Soft cream reading mode',
    isDark: false,
    canvasHex: '#faf8f5',
    cardHex: '#fffdf9',
    panelHex: '#f3efe8',
    borderHex: '#e3dcd0',
    textHex: '#1c1917',
    mutedHex: '#57534e',
  },
];

export const ACCENT_COLORS: AccentColorMeta[] = [
  {
    id: 'electric-blue',
    label: 'Electric Blue',
    swatchHex: '#2563eb',
    darkHex: '#3b82f6',
    lightHex: '#2563eb',
    secondaryDarkHex: '#6366f1',
    secondaryLightHex: '#4f46e5',
  },
  {
    id: 'emerald-green',
    label: 'Emerald Green',
    swatchHex: '#10b981',
    darkHex: '#10b981',
    lightHex: '#059669',
    secondaryDarkHex: '#14b8a6',
    secondaryLightHex: '#0d9488',
  },
  {
    id: 'violet-purple',
    label: 'Violet Purple',
    swatchHex: '#8b5cf6',
    darkHex: '#8b5cf6',
    lightHex: '#7c3aed',
    secondaryDarkHex: '#a855f7',
    secondaryLightHex: '#9333ea',
  },
  {
    id: 'crimson-red',
    label: 'Crimson Red',
    swatchHex: '#e11d48',
    darkHex: '#f43f5e',
    lightHex: '#e11d48',
    secondaryDarkHex: '#ec4899',
    secondaryLightHex: '#db2777',
  },
  {
    id: 'amber-gold',
    label: 'Amber Gold',
    swatchHex: '#d97706',
    darkHex: '#f59e0b',
    lightHex: '#d97706',
    secondaryDarkHex: '#f97316',
    secondaryLightHex: '#ea580c',
  },
  {
    id: 'cyan-teal',
    label: 'Cyan Teal',
    swatchHex: '#06b6d4',
    darkHex: '#06b6d4',
    lightHex: '#0891b2',
    secondaryDarkHex: '#0ea5e9',
    secondaryLightHex: '#0284c7',
  },
  {
    id: 'monochrome',
    label: 'Monochrome',
    swatchHex: '#e4e4e7',
    darkHex: '#e4e4e7',
    lightHex: '#18181b',
    secondaryDarkHex: '#a1a1aa',
    secondaryLightHex: '#52525b',
  },
];

const THEME_MAP = new Map<SurfaceThemeId, SurfaceThemeMeta>(
  SURFACE_THEMES.map((t) => [t.id, t]),
);
const ACCENT_MAP = new Map<AccentColorId, AccentColorMeta>(
  ACCENT_COLORS.map((a) => [a.id, a]),
);

export function getSurfaceThemeMeta(id: SurfaceThemeId): SurfaceThemeMeta {
  return THEME_MAP.get(id) ?? THEME_MAP.get(DEFAULT_SURFACE_THEME)!;
}

export function getAccentColorMeta(id: AccentColorId): AccentColorMeta {
  return ACCENT_MAP.get(id) ?? ACCENT_MAP.get(DEFAULT_ACCENT_COLOR)!;
}

export function isValidSurfaceTheme(value: string | null): value is SurfaceThemeId {
  return Boolean(value && THEME_MAP.has(value as SurfaceThemeId));
}

export function isValidAccentColor(value: string | null): value is AccentColorId {
  return Boolean(value && ACCENT_MAP.has(value as AccentColorId));
}

export function loadInitialSurfaceTheme(): SurfaceThemeId {
  if (typeof window === 'undefined') return DEFAULT_SURFACE_THEME;
  const saved = window.localStorage.getItem(STORAGE_KEYS.surfaceTheme);
  if (isValidSurfaceTheme(saved)) return saved;
  return DEFAULT_SURFACE_THEME;
}

export function loadInitialAccentColor(): AccentColorId {
  if (typeof window === 'undefined') return DEFAULT_ACCENT_COLOR;
  const saved = window.localStorage.getItem(STORAGE_KEYS.accentColor);
  if (isValidAccentColor(saved)) return saved;
  return DEFAULT_ACCENT_COLOR;
}

export function applyThemeToDocument(themeId: SurfaceThemeId, accentId: AccentColorId): void {
  if (typeof document === 'undefined') return;
  const root = document.documentElement;
  const meta = getSurfaceThemeMeta(themeId);
  root.dataset.theme = themeId;
  root.dataset.accent = accentId;
  root.classList.toggle('dark', meta.isDark);
}
