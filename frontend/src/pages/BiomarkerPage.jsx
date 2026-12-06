import React, { useState } from 'react';
import { Dna, Upload, Table as TableIcon } from 'lucide-react';
import { api } from '../api';

export default function BiomarkerPage({ biomarkerResult, setBiomarkerResult }) {
  const [loading, setLoading] = useState(false);
  const [rowIndex, setRowIndex] = useState(0);
  const [lastFile, setLastFile] = useState(null);
  const [error, setError] = useState('');

  const handleFile = async (e) => {
    const file = e.target.files?.[0];
    if (!file) return;
    setLastFile(file);
    setLoading(true);
    setError('');
    try {
      const data = await api.analyzeBiomarkers(file, false, rowIndex);
      setBiomarkerResult(data);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  };

  const loadDemo = async (idx = rowIndex) => {
    setLastFile(null);
    setLoading(true);
    setError('');
    try {
      const data = await api.analyzeBiomarkers(null, true, idx);
      setBiomarkerResult(data);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  };

  const handleRowChange = async (newIdx) => {
    const idx = Math.max(0, Number(newIdx) || 0);
    setRowIndex(idx);
    if (biomarkerResult) {
      if (lastFile) {
        const data = await api.analyzeBiomarkers(lastFile, false, idx);
        setBiomarkerResult(data);
      } else {
        await loadDemo(idx);
      }
    }
  };

  return (
    <div className="space-y-6">
      <div className="rounded-2xl bg-[#FFFCF5] border border-[#E6DEC8] p-6 shadow-sm">
        <div className="flex flex-col md:flex-row md:items-center md:justify-between gap-4">
          <div>
            <h2 className="text-2xl font-bold text-[#315C4C] flex items-center gap-2">
              <Dna className="w-6 h-6" /> Molecular &amp; Blood Biomarker Analysis
            </h2>
            <p className="text-sm text-[#1E3A30]/80 mt-1">
              Upload a biomarker <code className="font-mono">.csv</code> dataset containing Alpha-Synuclein, Dopamine markers,
              Gene Expression (SNCA, LRRK2, PARK7, PINK1), and Blood panels for missing value imputation &amp; scaling.
            </p>
          </div>
          <div className="flex items-center gap-3">
            <label className="text-xs font-semibold text-[#315C4C]">
              Patient Row:
              <input
                type="number"
                min="0"
                value={rowIndex}
                onChange={(e) => handleRowChange(e.target.value)}
                className="ml-2 w-16 px-2 py-1.5 rounded-lg border border-[#315C4C]/40 bg-[#FFF7E8] text-xs"
              />
            </label>
            <button
              onClick={() => loadDemo(rowIndex)}
              disabled={loading}
              className="px-4 py-2 rounded-xl bg-[#315C4C] hover:bg-[#224236] text-[#FFF7E8] font-semibold text-xs transition"
            >
              Load Demo Biomarker CSV
            </button>
          </div>
        </div>

        <label className="mt-5 flex flex-col items-center justify-center border-2 border-dashed border-[#315C4C]/40 hover:border-[#315C4C] rounded-2xl p-8 bg-[#FFF7E8] cursor-pointer transition">
          <Upload className="w-8 h-8 text-[#315C4C] mb-2" />
          <span className="text-sm font-semibold text-[#315C4C]">
            {loading ? 'Cleaning & scaling biomarkers...' : 'Click to upload molecular biomarker CSV'}
          </span>
          <input type="file" accept=".csv,text/csv" onChange={handleFile} className="hidden" />
        </label>

        {error && <p className="mt-3 text-sm text-red-700 font-medium">{error}</p>}
      </div>

      {biomarkerResult && (
        <div className="space-y-6">
          {/* Cleaning Telemetry */}
          <div className="grid grid-cols-2 sm:grid-cols-4 gap-4">
            {[
              { label: 'Rows Analyzed', val: biomarkerResult.cleaning_summary.rows_analyzed },
              { label: 'Missing Imputed', val: biomarkerResult.cleaning_summary.missing_values_imputed },
              { label: 'Outliers Clipped', val: biomarkerResult.cleaning_summary.outliers_clipped },
              { label: 'Duplicates Removed', val: biomarkerResult.cleaning_summary.duplicates_removed },
            ].map((stat) => (
              <div key={stat.label} className="rounded-2xl bg-[#FFFCF5] border border-[#E6DEC8] p-4 text-center">
                <div className="text-2xl font-bold text-[#315C4C]">{stat.val}</div>
                <div className="text-xs font-medium text-[#1E3A30]/75 mt-1">{stat.label}</div>
              </div>
            ))}
          </div>

          {/* Cohort Statistics Table */}
          <div className="rounded-2xl bg-[#FFFCF5] border border-[#E6DEC8] p-6 overflow-x-auto">
            <h3 className="font-bold text-lg text-[#315C4C] flex items-center gap-2 mb-4">
              <TableIcon className="w-5 h-5" /> Biomarker Cohort Statistics &amp; Selected Patient (Row #{biomarkerResult.selected_row_index})
            </h3>
            <table className="w-full text-left text-xs border-collapse">
              <thead>
                <tr className="border-b-2 border-[#315C4C] text-[#315C4C]">
                  <th className="py-2.5 px-3">Biomarker</th>
                  <th className="py-2.5 px-3">Category</th>
                  <th className="py-2.5 px-3">Patient Value</th>
                  <th className="py-2.5 px-3">Cohort Mean ± Std</th>
                  <th className="py-2.5 px-3">Median</th>
                  <th className="py-2.5 px-3">Range [Min – Max]</th>
                </tr>
              </thead>
              <tbody>
                {biomarkerResult.statistics.map((row) => (
                  <tr key={row.feature} className="border-b border-[#E6DEC8] hover:bg-[#FFF7E8]">
                    <td className="py-2.5 px-3 font-mono font-semibold text-[#315C4C]">{row.feature}</td>
                    <td className="py-2.5 px-3">
                      <span className="px-2 py-0.5 rounded-full bg-[#F2A7B5]/30 text-[#1E3A30] font-semibold">
                        {row.group}
                      </span>
                    </td>
                    <td className="py-2.5 px-3 font-bold text-[#1E3A30]">
                      {biomarkerResult.features[row.feature]}
                    </td>
                    <td className="py-2.5 px-3">
                      {row.mean} ± {row.std}
                    </td>
                    <td className="py-2.5 px-3">{row.median}</td>
                    <td className="py-2.5 px-3">
                      [{row.min} – {row.max}]
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </div>
  );
}
