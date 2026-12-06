import React from 'react';
import { Atom, BrainCircuit, ShieldAlert, CheckCircle2, Sparkles, BarChart3 } from 'lucide-react';

export default function ResultsDashboard({
  predictionResult,
  metricsReport,
  onRunCombinedPrediction,
  onQuickDemo,
  loading,
  modalityStatus,
}) {
  const isPD = predictionResult?.prediction === "Parkinson's Disease";
  const ranking = metricsReport?.benchmarks?.ranking || [];
  const plots = metricsReport?.plots || {};
  const quantumMeta = metricsReport?.quantum || {};

  return (
    <div className="space-y-6">
      {/* Control Banner */}
      <div className="rounded-2xl bg-[#FFFCF5] border border-[#E6DEC8] p-5 flex flex-col md:flex-row md:items-center md:justify-between gap-4">
        <div>
          <h2 className="text-2xl font-bold text-[#315C4C] flex items-center gap-2">
            <BrainCircuit className="w-6 h-6" /> Multimodal Quantum-Classical Results &amp; XAI Dashboard
          </h2>
          <p className="text-xs text-[#1E3A30]/80 mt-1">
            Staged Modalities:{' '}
            <span className="font-semibold">
              Speech ({modalityStatus.speech ? 'Ready' : 'Baseline'}) • Handwriting (
              {modalityStatus.handwriting ? 'Ready' : 'Baseline'}) • Biomarkers (
              {modalityStatus.biomarkers ? 'Ready' : 'Baseline'})
            </span>
          </p>
        </div>
        <div className="flex flex-wrap gap-2">
          <button
            onClick={onRunCombinedPrediction}
            disabled={loading}
            className="px-4 py-2.5 rounded-xl bg-[#315C4C] hover:bg-[#224236] text-[#FFF7E8] text-xs font-semibold transition"
          >
            {loading ? 'Computing...' : 'Predict from Staged Modalities'}
          </button>
          <button
            onClick={() => onQuickDemo('parkinson')}
            disabled={loading}
            className="px-4 py-2.5 rounded-xl bg-[#F2A7B5] hover:bg-[#e592a2] text-[#1E3A30] text-xs font-semibold transition"
          >
            Demo: PD Patient
          </button>
          <button
            onClick={() => onQuickDemo('healthy')}
            disabled={loading}
            className="px-4 py-2.5 rounded-xl bg-[#FFF7E8] border border-[#315C4C] text-[#315C4C] text-xs font-semibold transition"
          >
            Demo: Healthy
          </button>
        </div>
      </div>

      {/* Patient Prediction Summary */}
      {predictionResult ? (
        <div className="grid grid-cols-1 lg:grid-cols-3 gap-5">
          <div
            className={`rounded-2xl p-6 border-2 shadow-sm ${
              isPD ? 'bg-[#F2A7B5]/20 border-[#F2A7B5]' : 'bg-[#315C4C]/10 border-[#315C4C]'
            }`}
          >
            <div className="flex items-center justify-between">
              <span className="text-xs font-bold uppercase tracking-wider text-[#315C4C]">
                Diagnostic Classification
              </span>
              {isPD ? (
                <ShieldAlert className="w-6 h-6 text-[#D97B8E]" />
              ) : (
                <CheckCircle2 className="w-6 h-6 text-[#315C4C]" />
              )}
            </div>
            <div className="text-2xl font-extrabold text-[#1E3A30] mt-2">{predictionResult.prediction}</div>
            <p className="text-xs text-[#1E3A30]/80 mt-1">Model: {predictionResult.model_used}</p>

            <div className="mt-5 grid grid-cols-2 gap-3">
              <div className="rounded-xl bg-[#FFF7E8] border border-[#E6DEC8] p-3">
                <div className="text-[11px] font-semibold text-[#315C4C]">Confidence Score</div>
                <div className="text-xl font-bold text-[#1E3A30]">{predictionResult.confidence_score}%</div>
              </div>
              <div className="rounded-xl bg-[#FFF7E8] border border-[#E6DEC8] p-3">
                <div className="text-[11px] font-semibold text-[#315C4C]">Risk Percentage</div>
                <div className="text-xl font-bold text-[#1E3A30]">{predictionResult.risk_percentage}%</div>
                <div className="text-[10px] font-bold text-[#315C4C]">{predictionResult.risk_level}</div>
              </div>
            </div>
          </div>

          {/* Modality Contribution & Narrative */}
          <div className="lg:col-span-2 rounded-2xl bg-[#FFFCF5] border border-[#E6DEC8] p-6 space-y-4">
            <div className="flex items-center justify-between">
              <h3 className="font-bold text-lg text-[#315C4C] flex items-center gap-2">
                <Sparkles className="w-5 h-5" /> SHAP Explainability &amp; Modality Contributions
              </h3>
              <span className="text-xs font-bold px-3 py-1 rounded-full bg-[#315C4C] text-[#FFF7E8]">
                Top Modality: {predictionResult.explainability.dominant_modality}
              </span>
            </div>
            <p className="text-sm text-[#1E3A30] bg-[#FFF7E8] border border-[#E6DEC8] rounded-xl p-3.5 leading-relaxed">
              {predictionResult.explainability.narrative}
            </p>

            <div className="space-y-2.5">
              {Object.entries(predictionResult.explainability.modality_contributions).map(([mod, pct]) => (
                <div key={mod}>
                  <div className="flex justify-between text-xs font-semibold mb-1">
                    <span>{mod}</span>
                    <span>{pct}%</span>
                  </div>
                  <div className="w-full h-3 rounded-full bg-[#FFF7E8] border border-[#E6DEC8] overflow-hidden">
                    <div
                      style={{ width: `${Math.min(100, pct)}%` }}
                      className={`h-full rounded-full ${
                        mod === predictionResult.explainability.dominant_modality
                          ? 'bg-[#F2A7B5]'
                          : 'bg-[#315C4C]'
                      }`}
                    />
                  </div>
                </div>
              ))}
            </div>
          </div>
        </div>
      ) : (
        <div className="rounded-2xl bg-[#FFFCF5] border border-[#E6DEC8] p-8 text-center text-sm text-[#1E3A30]/80">
          Upload samples in the modality tabs or click <strong>Demo: PD Patient</strong> above to view a patient prediction and local SHAP explanation.
        </div>
      )}

      {/* Local SHAP & Feature Contributions */}
      {predictionResult && (
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
          <div className="rounded-2xl bg-[#FFFCF5] border border-[#E6DEC8] p-5">
            <h3 className="font-bold text-[#315C4C] mb-3">Local Patient SHAP Waterfall Plot</h3>
            {predictionResult.explainability.local_shap_plot && (
              <img
                src={predictionResult.explainability.local_shap_plot}
                alt="Local SHAP Explanation"
                className="w-full rounded-xl border border-[#E6DEC8]"
              />
            )}
          </div>
          <div className="rounded-2xl bg-[#FFFCF5] border border-[#E6DEC8] p-5 overflow-auto max-h-[430px]">
            <h3 className="font-bold text-[#315C4C] mb-3">Top Feature-Level SHAP Contributions</h3>
            <table className="w-full text-xs text-left">
              <thead>
                <tr className="border-b border-[#315C4C] text-[#315C4C]">
                  <th className="py-2">Feature</th>
                  <th className="py-2">Modality</th>
                  <th className="py-2">SHAP Value</th>
                  <th className="py-2">Effect</th>
                </tr>
              </thead>
              <tbody>
                {predictionResult.explainability.local_contributions.map((c) => (
                  <tr key={c.feature} className="border-b border-[#E6DEC8]">
                    <td className="py-2 font-mono font-semibold">{c.feature}</td>
                    <td className="py-2">{c.modality}</td>
                    <td className="py-2 font-bold">{c.shap_value > 0 ? `+${c.shap_value}` : c.shap_value}</td>
                    <td className="py-2">
                      <span
                        className={`px-2 py-0.5 rounded-full text-[11px] font-semibold ${
                          c.shap_value >= 0 ? 'bg-[#F2A7B5]/40 text-[#1E3A30]' : 'bg-[#315C4C]/15 text-[#315C4C]'
                        }`}
                      >
                        {c.direction}
                      </span>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}

      {/* Classifier Benchmark Comparison Table */}
      {ranking.length > 0 && (
        <div className="rounded-2xl bg-[#FFFCF5] border border-[#E6DEC8] p-6 overflow-x-auto">
          <div className="flex items-center justify-between mb-4">
            <h3 className="font-bold text-lg text-[#315C4C] flex items-center gap-2">
              <BarChart3 className="w-5 h-5" /> Classical vs Quantum-Hybrid Classifier Benchmark
            </h3>
            <span className="text-xs font-bold px-3 py-1 rounded-full bg-[#F2A7B5]/35 text-[#1E3A30]">
              Best Selected: {metricsReport.benchmarks.best_model_name}
            </span>
          </div>
          <table className="w-full text-xs text-left">
            <thead>
              <tr className="border-b-2 border-[#315C4C] text-[#315C4C]">
                <th className="py-2.5 px-3">Classifier</th>
                <th className="py-2.5 px-3">Accuracy</th>
                <th className="py-2.5 px-3">Precision</th>
                <th className="py-2.5 px-3">Recall</th>
                <th className="py-2.5 px-3">F1-Score</th>
                <th className="py-2.5 px-3">ROC-AUC</th>
              </tr>
            </thead>
            <tbody>
              {ranking.map((m) => (
                <tr key={m.model} className="border-b border-[#E6DEC8] hover:bg-[#FFF7E8]">
                  <td className="py-2.5 px-3 font-semibold text-[#315C4C]">{m.model}</td>
                  <td className="py-2.5 px-3">{(m.accuracy * 100).toFixed(2)}%</td>
                  <td className="py-2.5 px-3">{(m.precision * 100).toFixed(2)}%</td>
                  <td className="py-2.5 px-3">{(m.recall * 100).toFixed(2)}%</td>
                  <td className="py-2.5 px-3">{(m.f1_score * 100).toFixed(2)}%</td>
                  <td className="py-2.5 px-3 font-bold">{(m.roc_auc * 100).toFixed(2)}%</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}

      {/* Quantum Circuit + Visual Evaluation Gallery */}
      {quantumMeta.feature_map && (
        <div className="rounded-2xl bg-[#FFFCF5] border border-[#E6DEC8] p-6 space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <h3 className="font-bold text-lg text-[#315C4C] flex items-center gap-2">
              <Atom className="w-5 h-5" /> Qiskit Quantum Kernel Architecture
            </h3>
            <span className="text-xs font-mono px-3 py-1 rounded-full bg-[#315C4C] text-[#FFF7E8]">
              {quantumMeta.backend_mode} • {quantumMeta.n_qubits} Qubits • {quantumMeta.hilbert_space_dim}-D Hilbert Space
            </span>
          </div>
          <pre className="text-[11px] bg-[#FFF7E8] border border-[#E6DEC8] rounded-xl p-4 overflow-x-auto text-[#1E3A30] font-mono">
            {quantumMeta.circuit_diagram}
          </pre>
        </div>
      )}

      {/* Evaluation & Global SHAP Plots (#315C4C, #F2A7B5, #FFF7E8) */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
        {[
          { key: 'shap_summary', title: 'Global SHAP Summary Plot' },
          { key: 'shap_feature_importance', title: 'Global SHAP Feature Importance' },
          { key: 'model_comparison', title: 'Classifier Performance Comparison' },
          { key: 'roc_curves', title: 'ROC-AUC Curves' },
          { key: 'confusion_matrix', title: 'Best Model Confusion Matrix' },
          { key: 'quantum_similarity_matrix', title: 'Qiskit Fidelity Quantum Similarity Matrix' },
        ].map(
          (item) =>
            plots[item.key] && (
              <div key={item.key} className="rounded-2xl bg-[#FFFCF5] border border-[#E6DEC8] p-5">
                <h4 className="font-bold text-sm text-[#315C4C] mb-3">{item.title}</h4>
                <img src={plots[item.key]} alt={item.title} className="w-full rounded-xl border border-[#E6DEC8]" />
              </div>
            )
        )}
      </div>
    </div>
  );
}
