import React from 'react';

interface KpiCardProps {
  label: string;
  value: string;
  detail?: string;
  tone?: 'default' | 'danger' | 'warning' | 'success' | 'accent';
}

const VALUE_TONE: Record<NonNullable<KpiCardProps['tone']>, string> = {
  default: 'text-slate-900',
  danger: 'text-red-700',
  warning: 'text-amber-700',
  success: 'text-emerald-700',
  accent: 'text-blue-700',
};

export const KpiCard: React.FC<KpiCardProps> = ({
  label,
  value,
  detail,
  tone = 'default',
}) => {
  return (
    <div className="bg-white border border-slate-200 rounded-lg p-5 flex flex-col justify-between gap-2 min-w-0">
      <div className="text-[13px] font-medium text-slate-500 truncate">{label}</div>
      <div className={`text-2xl font-semibold tracking-tight font-mono tabular-nums ${VALUE_TONE[tone]}`}>
        {value}
      </div>
      {detail && (
        <div className="text-xs text-slate-500 leading-snug truncate">{detail}</div>
      )}
    </div>
  );
};
