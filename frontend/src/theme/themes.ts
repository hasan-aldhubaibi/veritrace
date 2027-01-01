/** Smooth, low-glare matte surface themes & muted accent swatches persisted in localStorage. */

export type SurfaceThemeId =
  | 'soft-obsidian'
  | 'warm-charcoal'
  | 'deep-graphite'
  | 'midnight-forest'
  | 'nordic-light'
  | 'warm-paper';

export type AccentColorId =
  | 'soft-indigo'
  | 'sage-emerald'
  | 'sky-cyan'
  | 'warm-amber'
  | 'muted-rose'
  | 'soft-violet';

export interface SurfaceThemeMeta {
  id: SurfaceThemeId;
  label: string;
  description: string;
  isDark: boolean;
  canvasHex: string;
  cardHex: string;
  panelHex: string;
  inputHex: string;
  borderHex: string;
  gridHex: string;
  tooltipBorderHex: string;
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

export const DEFAULT_SURFACE_THEME: SurfaceThemeId = 'soft-obsidian';
export const DEFAULT_ACCENT_COLOR: AccentColorId = 'soft-indigo';

export const SURFACE_THEMES: SurfaceThemeMeta[] = [
  {
    id: 'soft-obsidian',
    label: 'Soft Obsidian',
    description: 'Velvety matte black, zero glare',
    isDark: true,
    canvasHex: '#0B0C0F',
    cardHex: '#12141A',
    panelHex: '#181B23',
    inputHex: '#161922',
    borderHex: 'rgba(255, 255, 255, 0.08)',
    gridHex: '#232734',
    tooltipBorderHex: '#2E3342',
    textHex: '#E4E6EB',
    mutedHex: '#8E95A5',
  },
  {
    id: 'warm-charcoal',
    label: 'Warm Charcoal',
    description: 'Ultra-gentle warm dark gray',
    isDark: true,
    canvasHex: '#121110',
    cardHex: '#1A1917',
    panelHex: '#22201D',
    inputHex: '#1D1B19',
    borderHex: 'rgba(255, 255, 255, 0.08)',
    gridHex: '#2D2A26',
    tooltipBorderHex: '#3B3732',
    textHex: '#E7E4DF',
    mutedHex: '#9A948C',
  },
  {
    id: 'deep-graphite',
    label: 'Deep Graphite',
    description: 'Cool neutral dark studio',
    isDark: true,
    canvasHex: '#111318',
    cardHex: '#181C24',
    panelHex: '#1F242F',
    inputHex: '#1A1E28',
    borderHex: 'rgba(255, 255, 255, 0.08)',
    gridHex: '#2A303E',
    tooltipBorderHex: '#373F50',
    textHex: '#E4E7EE',
    mutedHex: '#9098AA',
  },
  {
    id: 'midnight-forest',
    label: 'Midnight Forest',
    description: 'Subtle deep charcoal-emerald',
    isDark: true,
    canvasHex: '#0B100E',
    cardHex: '#111916',
    panelHex: '#17221E',
    inputHex: '#131C19',
    borderHex: 'rgba(255, 255, 255, 0.08)',
    gridHex: '#21302A',
    tooltipBorderHex: '#2D4139',
    textHex: '#E2ECE7',
    mutedHex: '#8CA399',
  },
  {
    id: 'nordic-light',
    label: 'Nordic Light',
    description: 'Soft cool off-white studio',
    isDark: false,
    canvasHex: '#F6F7F9',
    cardHex: '#FFFFFF',
    panelHex: '#EEF0F4',
    inputHex: '#FFFFFF',
    borderHex: '#E2E5EC',
    gridHex: '#E2E5EC',
    tooltipBorderHex: '#CBD0DC',
    textHex: '#18181B',
    mutedHex: '#52525B',
  },
  {
    id: 'warm-paper',
    label: 'Warm Paper',
    description: 'Eye-friendly cream reading mode',
    isDark: false,
    canvasHex: '#F8F5F0',
    cardHex: '#FFFDF9',
    panelHex: '#EFEAE1',
    inputHex: '#FFFDF9',
    borderHex: '#E2DDD3',
    gridHex: '#E2DDD3',
    tooltipBorderHex: '#CFC8BA',
    textHex: '#1F1D1A',
    mutedHex: '#665F56',
  },
];

export const ACCENT_COLORS: AccentColorMeta[] = [
  {
    id: 'soft-indigo',
    label: 'Soft Indigo',
    swatchHex: '#6366F1',
    darkHex: '#6366F1',
    lightHex: '#4F46E5',
    secondaryDarkHex: '#818CF8',
    secondaryLightHex: '#6366F1',
  },
  {
    id: 'sage-emerald',
    label: 'Sage Emerald',
    swatchHex: '#10B981',
    darkHex: '#10B981',
    lightHex: '#059669',
    secondaryDarkHex: '#34D399',
    secondaryLightHex: '#0D9488',
  },
  {
    id: 'sky-cyan',
    label: 'Sky Cyan',
    swatchHex: '#0EA5E9',
    darkHex: '#0EA5E9',
    lightHex: '#0284C7',
    secondaryDarkHex: '#38BDF8',
    secondaryLightHex: '#0891B2',
  },
  {
    id: 'warm-amber',
    label: 'Warm Amber',
    swatchHex: '#F59E0B',
    darkHex: '#F59E0B',
    lightHex: '#D97706',
    secondaryDarkHex: '#FBBF24',
    secondaryLightHex: '#EA580C',
  },
  {
    id: 'muted-rose',
    label: 'Muted Rose',
    swatchHex: '#F43F5E',
    darkHex: '#F43F5E',
    lightHex: '#E11D48',
    secondaryDarkHex: '#FB7185',
    secondaryLightHex: '#DB2777',
  },
  {
    id: 'soft-violet',
    label: 'Soft Violet',
    swatchHex: '#8B5CF6',
    darkHex: '#8B5CF6',
    lightHex: '#7C3AED',
    secondaryDarkHex: '#A78BFA',
    secondaryLightHex: '#9333EA',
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
  root.style.colorScheme = meta.isDark ? 'dark' : 'light';
}
