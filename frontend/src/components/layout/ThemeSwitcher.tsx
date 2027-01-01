import React, { useEffect, useRef, useState } from 'react';
import { Check, Palette } from 'lucide-react';
import {
  ACCENT_COLORS,
  SURFACE_THEMES,
  getAccentColorMeta,
  getSurfaceThemeMeta,
  type AccentColorId,
  type SurfaceThemeId,
} from '../../theme/themes';

interface ThemeSwitcherProps {
  surfaceTheme: SurfaceThemeId;
  accentColor: AccentColorId;
  onSelectSurface: (theme: SurfaceThemeId) => void;
  onSelectAccent: (accent: AccentColorId) => void;
}

export const ThemeSwitcher: React.FC<ThemeSwitcherProps> = ({
  surfaceTheme,
  accentColor,
  onSelectSurface,
  onSelectAccent,
}) => {
  const [open, setOpen] = useState(false);
  const containerRef = useRef<HTMLDivElement | null>(null);

  const activeSurface = getSurfaceThemeMeta(surfaceTheme);
  const activeAccent = getAccentColorMeta(accentColor);
  const accentDotHex = activeSurface.isDark ? activeAccent.darkHex : activeAccent.lightHex;

  useEffect(() => {
    if (!open) return;

    const handleClickOutside = (event: MouseEvent): void => {
      if (containerRef.current && !containerRef.current.contains(event.target as Node)) {
        setOpen(false);
      }
    };
    const handleKeyDown = (event: KeyboardEvent): void => {
      if (event.key === 'Escape') {
        setOpen(false);
      }
    };

    document.addEventListener('mousedown', handleClickOutside);
    document.addEventListener('keydown', handleKeyDown);
    return () => {
      document.removeEventListener('mousedown', handleClickOutside);
      document.removeEventListener('keydown', handleKeyDown);
    };
  }, [open]);

  const darkThemes = SURFACE_THEMES.filter((t) => t.isDark);
  const lightThemes = SURFACE_THEMES.filter((t) => !t.isDark);

  return (
    <div ref={containerRef} className="relative">
      <button
        type="button"
        onClick={() => setOpen((prev) => !prev)}
        aria-expanded={open}
        aria-label="Open Theme & Accent Color Switcher"
        className={`flex items-center gap-2 px-2.5 py-2 rounded-lg border transition-colors text-xs font-medium ${
          open
            ? 'border-accent/60 bg-accent/10 text-accent-text'
            : 'border-surface-border bg-surface-card text-content-secondary hover:bg-surface-panel'
        }`}
      >
        <Palette className="w-4 h-4 shrink-0" />
        <span className="inline-flex items-center -space-x-1">
          <span
            className="w-2.5 h-2.5 rounded-full ring-1 ring-surface-border-strong"
            style={{ backgroundColor: activeSurface.canvasHex }}
          />
          <span
            className="w-2.5 h-2.5 rounded-full ring-1 ring-black/20"
            style={{ backgroundColor: accentDotHex }}
          />
        </span>
        <span className="hidden sm:inline whitespace-nowrap">{activeSurface.label}</span>
      </button>

      {open && (
        <div
          role="dialog"
          aria-label="Theme and Accent Selector"
          className="absolute right-0 mt-2 w-80 rounded-2xl border border-surface-border-strong bg-surface-card shadow-2xl shadow-black/50 p-3.5 z-50 space-y-3.5"
        >
          {/* Dark Surface Themes */}
          <div className="space-y-2">
            <div className="flex items-center justify-between">
              <span className="text-[11px] font-semibold uppercase tracking-wider text-content-muted">
                Dark Surface Themes
              </span>
              <span className="text-[10px] font-mono text-content-muted">Matte Default</span>
            </div>
            <div className="grid grid-cols-1 gap-1">
              {darkThemes.map((t) => {
                const selected = t.id === surfaceTheme;
                return (
                  <button
                    key={t.id}
                    type="button"
                    onClick={() => onSelectSurface(t.id)}
                    className={`w-full flex items-center justify-between gap-2.5 px-2.5 py-2 rounded-xl border text-left transition-all ${
                      selected
                        ? 'border-accent/60 bg-accent/10'
                        : 'border-transparent hover:border-surface-border hover:bg-surface-panel'
                    }`}
                  >
                    <div className="flex items-center gap-2.5 min-w-0">
                      <span
                        className="w-7 h-5 rounded-md border flex items-center justify-end p-0.5 shrink-0"
                        style={{
                          backgroundColor: t.canvasHex,
                          borderColor: t.borderHex,
                        }}
                      >
                        <span
                          className="w-3.5 h-full rounded-[3px] border"
                          style={{
                            backgroundColor: t.cardHex,
                            borderColor: t.borderHex,
                          }}
                        />
                      </span>
                      <div className="min-w-0">
                        <p className="text-xs font-semibold text-content-primary leading-tight">
                          {t.label}
                        </p>
                        <p className="text-[10px] text-content-muted truncate">{t.description}</p>
                      </div>
                    </div>
                    {selected && <Check className="w-3.5 h-3.5 text-accent-text shrink-0" />}
                  </button>
                );
              })}
            </div>
          </div>

          {/* Light Surface Themes */}
          <div className="space-y-1.5 pt-2 border-t border-surface-border">
            <span className="text-[11px] font-semibold uppercase tracking-wider text-content-muted">
              Light Surface Themes
            </span>
            <div className="grid grid-cols-2 gap-1.5">
              {lightThemes.map((t) => {
                const selected = t.id === surfaceTheme;
                return (
                  <button
                    key={t.id}
                    type="button"
                    onClick={() => onSelectSurface(t.id)}
                    className={`flex items-center gap-2 px-2.5 py-2 rounded-xl border text-left transition-all ${
                      selected
                        ? 'border-accent/60 bg-accent/10'
                        : 'border-surface-border bg-surface-panel/50 hover:bg-surface-panel'
                    }`}
                  >
                    <span
                      className="w-4 h-4 rounded-full border shrink-0"
                      style={{
                        backgroundColor: t.canvasHex,
                        borderColor: t.borderHex,
                      }}
                    />
                    <span className="text-xs font-medium text-content-primary truncate">
                      {t.label}
                    </span>
                  </button>
                );
              })}
            </div>
          </div>

          {/* Accent Colors */}
          <div className="space-y-2 pt-2 border-t border-surface-border">
            <div className="flex items-center justify-between">
              <span className="text-[11px] font-semibold uppercase tracking-wider text-content-muted">
                Accent Color
              </span>
              <span className="text-[10px] font-mono text-accent-text">{activeAccent.label}</span>
            </div>
            <div className="flex flex-wrap gap-1.5">
              {ACCENT_COLORS.map((a) => {
                const selected = a.id === accentColor;
                const displayHex = activeSurface.isDark ? a.darkHex : a.lightHex;
                return (
                  <button
                    key={a.id}
                    type="button"
                    onClick={() => onSelectAccent(a.id)}
                    title={a.label}
                    className={`inline-flex items-center gap-1.5 px-2 py-1 rounded-lg border text-[11px] font-medium transition-all ${
                      selected
                        ? 'border-accent bg-accent/15 text-accent-text ring-1 ring-accent/40'
                        : 'border-surface-border bg-surface-panel/60 text-content-secondary hover:border-surface-border-strong'
                    }`}
                  >
                    <span
                      className="w-2.5 h-2.5 rounded-full shrink-0 border border-black/20"
                      style={{ backgroundColor: displayHex }}
                    />
                    <span>{a.label.split(' ')[0]}</span>
                  </button>
                );
              })}
            </div>
          </div>
        </div>
      )}
    </div>
  );
};
