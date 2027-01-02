/** Google Gemini-style borderless tonal themes & accent swatches persisted in localStorage. */

export type SurfaceThemeId =
  | 'gemini-matte'
  | 'warm-charcoal'
  | 'soft-obsidian'
  | 'crisp-light';

export type AccentColorId =
  | 'google-blue'
  | 'soft-indigo'
  | 'sage-emerald'
  | 'warm-amber'
  | 'soft-rose';

export interface SurfaceThemeMeta {
  id: SurfaceThemeId;
  label: string;
  description: string;
  isDark: boolean;
  canvasHex: string;
  cardHex: string;
  panelHex: string;
  inputHex: string;
  popoverHex: string;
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

export const DEFAULT_SURFACE_THEME: SurfaceThemeId = 'gemini-matte';
export const DEFAULT_ACCENT_COLOR: AccentColorId = 'google-blue';

export const SURFACE_THEMES: SurfaceThemeMeta[] = [
  {
    id: 'gemini-matte',
    label: 'Gemini Matte',
    description: 'Borderless tonal dark studio',
    isDark: true,
    canvasHex: '#131314',
    cardHex: '#1E1F20',
    panelHex: '#282A2C',
    inputHex: '#282A2C',
    popoverHex: '#282A2C',
    borderHex: 'rgba(255, 255, 255, 0.06)',
    gridHex: '#2E3033',
    tooltipBorderHex: '#3C4043',
    textHex: '#E3E3E3',
    mutedHex: '#9AA0A6',
  },
  {
    id: 'warm-charcoal',
    label: 'Warm Charcoal',
    description: 'Relaxing warm dark gray',
    isDark: true,
    canvasHex: '#151413',
    cardHex: '#1F1E1C',
    panelHex: '#2A2826',
    inputHex: '#2A2826',
    popoverHex: '#2A2826',
    borderHex: 'rgba(255, 255, 255, 0.06)',
    gridHex: '#35322F',
    tooltipBorderHex: '#43403B',
    textHex: '#E7E4DF',
    mutedHex: '#A09A92',
  },
  {
    id: 'soft-obsidian',
    label: 'Soft Obsidian',
    description: 'Deep slate-free matte dark',
    isDark: true,
    canvasHex: '#0E0F12',
    cardHex: '#16181D',
    panelHex: '#20232B',
    inputHex: '#20232B',
    popoverHex: '#20232B',
    borderHex: 'rgba(255, 255, 255, 0.06)',
    gridHex: '#282C36',
    tooltipBorderHex: '#353A46',
    textHex: '#E4E6EB',
    mutedHex: '#939AA9',
  },
  {
    id: 'crisp-light',
    label: 'Crisp Light',
    description: 'Clean white daylight canvas',
    isDark: false,
    canvasHex: '#F8F9FA',
    cardHex: '#FFFFFF',
    panelHex: '#F1F3F4',
    inputHex: '#FFFFFF',
    popoverHex: '#FFFFFF',
    borderHex: 'rgba(0, 0, 0, 0.08)',
    gridHex: '#E0E3E7',
    tooltipBorderHex: '#DADCE0',
    textHex: '#1F1F1F',
    mutedHex: '#5F6368',
  },
];

export const ACCENT_COLORS: AccentColorMeta[] = [
  {
    id: 'google-blue',
    label: 'Google Blue',
    swatchHex: '#8AB4F8',
    darkHex: '#8AB4F8',
    lightHex: '#1A73E8',
    secondaryDarkHex: '#669DF6',
    secondaryLightHex: '#1967D2',
  },
  {
    id: 'soft-indigo',
    label: 'Soft Indigo',
    swatchHex: '#818CF8',
    darkHex: '#818CF8',
    lightHex: '#4F46E5',
    secondaryDarkHex: '#6366F1',
    secondaryLightHex: '#4338CA',
  },
  {
    id: 'sage-emerald',
    label: 'Sage Emerald',
    swatchHex: '#34D399',
    darkHex: '#34D399',
    lightHex: '#059669',
    secondaryDarkHex: '#10B981',
    secondaryLightHex: '#047857',
  },
  {
    id: 'warm-amber',
    label: 'Warm Amber',
    swatchHex: '#FBBF24',
    darkHex: '#FBBF24',
    lightHex: '#D97706',
    secondaryDarkHex: '#F59E0B',
    secondaryLightHex: '#B45309',
  },
  {
    id: 'soft-rose',
    label: 'Soft Rose',
    swatchHex: '#FB7185',
    darkHex: '#FB7185',
    lightHex: '#E11D48',
    secondaryDarkHex: '#F43F5E',
    secondaryLightHex: '#BE123C',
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
