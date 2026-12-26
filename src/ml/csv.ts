import type { RawRow } from './types';

export interface ParsedCSV {
  headers: string[];
  rows: RawRow[];
  errors: string[];
}

/**
 * RFC-4180 compliant CSV parser handling quoted fields, escaped quotes,
 * UTF-8 BOM, CRLF/LF newlines, and trailing blank lines.
 */
export function parseCSV(text: string): ParsedCSV {
  const errors: string[] = [];
  if (!text || !text.trim()) {
    return { headers: [], rows: [], errors: ['CSV file is empty.'] };
  }

  // Strip UTF-8 BOM if present
  const content = text.charCodeAt(0) === 0xfeff ? text.slice(1) : text;

  const matrix: string[][] = [];
  let row: string[] = [];
  let field = '';
  let inQuotes = false;

  for (let i = 0; i < content.length; i++) {
    const ch = content[i];
    const next = content[i + 1];

    if (inQuotes) {
      if (ch === '"' && next === '"') {
        field += '"';
        i++;
      } else if (ch === '"') {
        inQuotes = false;
      } else {
        field += ch;
      }
    } else {
      if (ch === '"') {
        inQuotes = true;
      } else if (ch === ',') {
        row.push(field.trim());
        field = '';
      } else if (ch === '\r' && next === '\n') {
        row.push(field.trim());
        if (row.some((cell) => cell !== '')) {
          matrix.push(row);
        }
        row = [];
        field = '';
        i++;
      } else if (ch === '\n' || ch === '\r') {
        row.push(field.trim());
        if (row.some((cell) => cell !== '')) {
          matrix.push(row);
        }
        row = [];
        field = '';
      } else {
        field += ch;
      }
    }
  }

  if (inQuotes) {
    errors.push('Detected unclosed quote in CSV file; parsed best-effort rows.');
  }

  row.push(field.trim());
  if (row.some((cell) => cell !== '')) {
    matrix.push(row);
  }

  if (matrix.length === 0) {
    return { headers: [], rows: [], errors: ['No readable rows found in CSV.'] };
  }

  const rawHeaders = matrix[0].map((h, idx) => (h.trim() ? h.trim() : `Column_${idx + 1}`));
  // Deduplicate header names if collisions exist
  const seen = new Map<string, number>();
  const headers = rawHeaders.map((h) => {
    const count = seen.get(h) ?? 0;
    seen.set(h, count + 1);
    return count === 0 ? h : `${h}_${count + 1}`;
  });

  if (matrix.length < 2) {
    return {
      headers,
      rows: [],
      errors: ['CSV contains header row only and no transaction records.'],
    };
  }

  const rows: RawRow[] = [];
  let mismatchCount = 0;

  for (let r = 1; r < matrix.length; r++) {
    const cells = matrix[r];
    if (cells.length !== headers.length) {
      mismatchCount++;
    }
    const obj: RawRow = {};
    for (let c = 0; c < headers.length; c++) {
      obj[headers[c]] = cells[c] ?? '';
    }
    rows.push(obj);
  }

  if (mismatchCount > 0) {
    errors.push(
      `${mismatchCount} row(s) had a different column count than the header (${headers.length}). Missing cells were left blank.`
    );
  }

  return { headers, rows, errors };
}

function escapeCSVField(value: unknown): string {
  if (value === null || value === undefined) return '';
  const str = String(value);
  if (str.includes(',') || str.includes('"') || str.includes('\n') || str.includes('\r')) {
    return `"${str.replace(/"/g, '""')}"`;
  }
  return str;
}

export function serializeCSV(headers: string[], rows: Record<string, unknown>[]): string {
  const lines: string[] = [headers.map(escapeCSVField).join(',')];
  for (const row of rows) {
    lines.push(headers.map((h) => escapeCSVField(row[h])).join(','));
  }
  return lines.join('\n');
}

export function downloadTextFile(content: string, filename: string, mimeType: string): void {
  const blob = new Blob([content], { type: mimeType });
  const url = URL.createObjectURL(blob);
  const anchor = document.createElement('a');
  anchor.href = url;
  anchor.download = filename;
  document.body.appendChild(anchor);
  anchor.click();
  document.body.removeChild(anchor);
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

export function downloadCSV(
  headers: string[],
  rows: Record<string, unknown>[],
  filename: string
): void {
  const csv = serializeCSV(headers, rows);
  downloadTextFile(csv, filename, 'text/csv;charset=utf-8;');
}

export function downloadJSON(data: unknown, filename: string): void {
  const json = JSON.stringify(data, null, 2);
  downloadTextFile(json, filename, 'application/json;charset=utf-8;');
}
