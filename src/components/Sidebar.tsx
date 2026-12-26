import React from 'react';
import {
  LayoutDashboard,
  FileSpreadsheet,
  ScanSearch,
  Radar,
  BrainCircuit,
  BellRing,
  FileText,
  X,
} from 'lucide-react';
import type { AppPage } from '../ml/types';

interface SidebarProps {
  activePage: AppPage;
  onSelectPage: (page: AppPage) => void;
  alertCount: number;
  datasetName: string | null;
  activeModelName: string | null;
  rowCount: number;
  mobileOpen: boolean;
  onCloseMobile: () => void;
}

const NAV_ITEMS: { id: AppPage; label: string; icon: React.ComponentType<{ className?: string }> }[] = [
  { id: 'dashboard', label: 'Dashboard', icon: LayoutDashboard },
  { id: 'analysis', label: 'Transaction Analysis', icon: FileSpreadsheet },
  { id: 'prediction', label: 'Fraud Prediction', icon: ScanSearch },
  { id: 'anomaly', label: 'Anomaly Detection', icon: Radar },
  { id: 'training', label: 'Model Training', icon: BrainCircuit },
  { id: 'alerts', label: 'Fraud Alerts', icon: BellRing },
  { id: 'reports', label: 'Fraud Reports', icon: FileText },
];

export const Sidebar: React.FC<SidebarProps> = ({
  activePage,
  onSelectPage,
  alertCount,
  datasetName,
  activeModelName,
  rowCount,
  mobileOpen,
  onCloseMobile,
}) => {
  const content = (
    <div className="flex flex-col h-full bg-[#0B1628] text-slate-100 select-none">
      {/* Logo & Brand Area */}
      <div className="px-5 pt-6 pb-5 border-b border-slate-800/80 flex items-start justify-between gap-2">
        <div className="flex items-start gap-3 min-w-0">
          <div className="w-9 h-9 rounded-lg bg-blue-600/20 border border-blue-500/40 flex items-center justify-center shrink-0 mt-0.5">
            <svg viewBox="0 0 24 24" className="w-5 h-5 text-blue-400" fill="none" stroke="currentColor" strokeWidth="1.9" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
              <path d="M12 2.5L4.5 5.8v5.7c0 5.1 3.2 8.7 7.5 10 4.3-1.3 7.5-4.9 7.5-10V5.8L12 2.5z" />
              <path d="M8.8 12.2l2.1 2.1 4.4-4.4" />
            </svg>
          </div>
          <div className="min-w-0">
            <div className="text-[16px] font-semibold tracking-tight text-white leading-tight whitespace-nowrap">
              FraudShield AI
            </div>
            <p className="text-[12px] text-slate-400 leading-snug mt-0.5">
              Financial security &amp; fraud detection workspace
            </p>
          </div>
        </div>
        <button
          type="button"
          onClick={onCloseMobile}
          className="lg:hidden p-1.5 rounded-md text-slate-400 hover:text-white hover:bg-slate-800 cursor-pointer"
          aria-label="Close navigation menu"
        >
          <X className="w-5 h-5" />
        </button>
      </div>

      {/* Navigation Links */}
      <nav className="flex-1 overflow-y-auto sidebar-scroll px-3 py-4 space-y-1" aria-label="Main navigation">
        {NAV_ITEMS.map((item) => {
          const Icon = item.icon;
          const isActive = activePage === item.id;
          return (
            <button
              key={item.id}
              type="button"
              onClick={() => {
                onSelectPage(item.id);
                onCloseMobile();
              }}
              className={`w-full flex items-center justify-between gap-2 px-3 py-2.5 rounded-md text-[13.5px] font-medium transition-colors cursor-pointer text-left whitespace-nowrap ${
                isActive
                  ? 'bg-blue-600 text-white'
                  : 'text-slate-300 hover:text-white hover:bg-slate-800/75'
              }`}
            >
              <span className="flex items-center gap-2.5 min-w-0 truncate">
                <Icon className={`w-4 h-4 shrink-0 ${isActive ? 'text-white' : 'text-slate-400'}`} />
                <span className="truncate">{item.label}</span>
              </span>
              {item.id === 'alerts' && alertCount > 0 && (
                <span
                  className={`text-[11px] font-mono tabular-nums shrink-0 ${
                    isActive ? 'text-blue-100' : 'text-slate-400'
                  }`}
                >
                  {alertCount}
                </span>
              )}
            </button>
          );
        })}
      </nav>

      {/* Active Workspace Context Footer (Quiet real facts only) */}
      <div className="px-5 py-4 border-t border-slate-800/80 text-xs space-y-2.5">
        <div>
          <div className="text-slate-500">Active Dataset</div>
          <div className="text-slate-200 font-medium truncate mt-0.5">
            {datasetName ?? 'None loaded'}
          </div>
          {datasetName && (
            <div className="text-slate-400 font-mono tabular-nums mt-0.5">
              {rowCount.toLocaleString()} rows
            </div>
          )}
        </div>
        <div className="pt-2 border-t border-slate-800/70">
          <div className="text-slate-500">Active Classifier</div>
          <div className="text-slate-200 font-medium truncate mt-0.5">
            {activeModelName ?? 'Not trained yet'}
          </div>
        </div>
      </div>
    </div>
  );

  return (
    <>
      {/* Desktop fixed sidebar */}
      <aside className="hidden lg:block w-[260px] shrink-0 h-full border-r border-slate-800">
        {content}
      </aside>

      {/* Mobile slide-in sidebar */}
      {mobileOpen && (
        <div className="fixed inset-0 z-50 lg:hidden flex">
          <button
            type="button"
            onClick={onCloseMobile}
            className="fixed inset-0 bg-slate-950/55 cursor-default"
            aria-label="Dismiss navigation"
          />
          <aside className="relative z-10 w-[264px] max-w-[85vw] h-full">{content}</aside>
        </div>
      )}
    </>
  );
};
