import React, { useState } from 'react';
import { Download, Loader2, CheckCircle2 } from 'lucide-react';
import { downloadReportBundleZip } from '../../services/apiClient';

interface ExportReportButtonProps {
  disabled: boolean;
}

export const ExportReportButton: React.FC<ExportReportButtonProps> = ({ disabled }) => {
  const [exporting, setExporting] = useState(false);
  const [done, setDone] = useState(false);
  const [err, setErr] = useState<string | null>(null);

  const handleExport = async (): Promise<void> => {
    setExporting(true);
    setErr(null);
    setDone(false);
    try {
      await downloadReportBundleZip();
      setDone(true);
      window.setTimeout(() => setDone(false), 3000);
    } catch (e) {
      setErr(e instanceof Error ? e.message : 'Export failed.');
    } finally {
      setExporting(false);
    }
  };

  return (
    <div className="flex flex-col items-end gap-1">
      <button
        type="button"
        disabled={disabled || exporting}
        onClick={() => void handleExport()}
        className="inline-flex items-center gap-2 px-4 py-2 rounded-xl text-xs font-semibold border border-teal-500/40 bg-teal-600 hover:bg-teal-500 disabled:opacity-45 text-white shadow-md shadow-teal-600/20 transition-all"
      >
        {exporting ? (
          <>
            <Loader2 className="w-4 h-4 animate-spin" />
            Rendering 300-DPI Bundle...
          </>
        ) : done ? (
          <>
            <CheckCircle2 className="w-4 h-4" />
            Downloaded ZIP Bundle!
          </>
        ) : (
          <>
            <Download className="w-4 h-4" />
            Export Print-Ready Report Bundle (.zip)
          </>
        )}
      </button>
      {err && <span className="text-[11px] text-rose-500">{err}</span>}
    </div>
  );
};
