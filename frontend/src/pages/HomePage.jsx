import React from 'react';
import {
  Activity,
  Mic,
  PenTool,
  Dna,
  Atom,
  Sparkles,
  ExternalLink,
  ArrowRight,
  Database,
  ShieldCheck,
} from 'lucide-react';

export default function HomePage({ onNavigate, datasets, onQuickDemo, loading }) {
  const modalities = [
    {
      id: 'speech',
      title: 'Module 1: Speech Analysis',
      desc: 'Denoises .wav recordings via Butterworth bandpass + spectral gating, extracting MFCCs, Jitter, Shimmer, F0, and HNR.',
      icon: Mic,
      action: 'Upload Voice (.wav)',
    },
    {
      id: 'handwriting',
      title: 'Module 2: Handwriting Analysis',
      desc: 'Applies resizing, grayscale conversion, Otsu segmentation, and distance transforms to extract stroke width, pressure, texture & shape.',
      icon: PenTool,
      action: 'Upload Spiral / Wave',
    },
    {
      id: 'biomarkers',
      title: 'Module 3: Molecular Biomarkers',
      desc: 'Cleans & imputes Alpha-Synuclein, Dopamine markers, SNCA/LRRK2/PARK7/PINK1 genes, and inflammatory blood panels.',
      icon: Dna,
      action: 'Upload Biomarker CSV',
    },
  ];

  const pipelinePillars = [
    {
      icon: Atom,
      title: 'Qiskit Quantum Kernel (ZZFeatureMap)',
      text: 'Maps fused multimodal biomarkers into 2^n Hilbert space using ZZFeatureMap and FidelityQuantumKernel similarity.',
    },
    {
      icon: Activity,
      title: 'Classical vs Hybrid Arena',
      text: 'Benchmarks SVM, Random Forest, XGBoost, Logistic Regression, Q-SVM, and NeuroQ-Hybrid, selecting the top ROC-AUC winner.',
    },
    {
      icon: Sparkles,
      title: 'SHAP Clinical Explainability',
      text: 'Quantifies local & global feature impacts and reports which modality drove each Parkinson’s vs Healthy prediction.',
    },
  ];

  return (
    <div className="space-y-8">
      {/* Hero Section */}
      <section className="rounded-2xl bg-[#315C4C] text-[#FFF7E8] p-8 shadow-lg border border-[#224236]">
        <div className="flex flex-col lg:flex-row lg:items-center lg:justify-between gap-6">
          <div className="max-w-3xl space-y-3">
            <div className="inline-flex items-center gap-2 px-3 py-1 rounded-full bg-[#F2A7B5]/20 border border-[#F2A7B5]/40 text-[#F2A7B5] text-xs font-semibold tracking-wide uppercase">
              <ShieldCheck className="w-4 h-4" />
              Explainable Hybrid Quantum-Classical Clinical AI
            </div>
            <h1 className="text-3xl sm:text-4xl font-bold tracking-tight">
              NeuroQ-XAI Multimodal Parkinson&apos;s Detection
            </h1>
            <p className="text-[#FFF7E8]/85 text-sm sm:text-base leading-relaxed">
              Integrating acoustic voice biomarkers, Archimedes spiral motor kinematics, and molecular blood/gene signatures
              through Early Multimodal Fusion, Qiskit <code className="text-[#F2A7B5] font-mono">ZZFeatureMap</code>{' '}
              Quantum Kernels, and SHAP explainability.
            </p>
          </div>

          <div className="flex flex-col sm:flex-row lg:flex-col gap-3 shrink-0">
            <button
              onClick={() => onQuickDemo('parkinson')}
              disabled={loading}
              className="px-5 py-3 rounded-xl bg-[#F2A7B5] hover:bg-[#e893a3] text-[#1E3A30] font-semibold text-sm transition flex items-center justify-center gap-2 shadow"
            >
              <Sparkles className="w-4 h-4" />
              {loading ? 'Running Pipeline...' : 'Run Demo: Parkinson’s Profile'}
            </button>
            <button
              onClick={() => onQuickDemo('healthy')}
              disabled={loading}
              className="px-5 py-3 rounded-xl bg-[#FFF7E8] hover:bg-[#f5ebd6] text-[#315C4C] font-semibold text-sm transition flex items-center justify-center gap-2"
            >
              <Activity className="w-4 h-4" />
              Run Demo: Healthy Control
            </button>
          </div>
        </div>
      </section>

      {/* Modality Upload Options */}
      <section>
        <div className="flex items-center justify-between mb-4">
          <h2 className="text-xl font-bold text-[#315C4C]">Multimodal Input Pipelines</h2>
          <span className="text-xs font-medium px-3 py-1 rounded-full bg-[#F2A7B5]/25 text-[#315C4C] border border-[#F2A7B5]">
            3 Synchronized Modalities
          </span>
        </div>
        <div className="grid grid-cols-1 md:grid-cols-3 gap-5">
          {modalities.map((m) => {
            const Icon = m.icon;
            return (
              <div
                key={m.id}
                className="rounded-2xl bg-[#FFFCF5] border border-[#E6DEC8] p-6 shadow-sm hover:border-[#315C4C] transition flex flex-col justify-between"
              >
                <div>
                  <div className="w-11 h-11 rounded-xl bg-[#315C4C] text-[#FFF7E8] flex items-center justify-center mb-4">
                    <Icon className="w-5 h-5" />
                  </div>
                  <h3 className="font-bold text-lg text-[#315C4C] mb-2">{m.title}</h3>
                  <p className="text-sm text-[#1E3A30]/80 leading-relaxed">{m.desc}</p>
                </div>
                <button
                  onClick={() => onNavigate(m.id)}
                  className="mt-5 w-full py-2.5 px-4 rounded-xl bg-[#315C4C] hover:bg-[#224236] text-[#FFF7E8] text-sm font-semibold flex items-center justify-center gap-2 transition"
                >
                  {m.action}
                  <ArrowRight className="w-4 h-4" />
                </button>
              </div>
            );
          })}
        </div>
      </section>

      {/* Hybrid QML & XAI Architecture Highlights */}
      <section className="grid grid-cols-1 md:grid-cols-3 gap-5">
        {pipelinePillars.map((p) => {
          const Icon = p.icon;
          return (
            <div
              key={p.title}
              className="rounded-2xl bg-[#FFF7E8] border-2 border-[#F2A7B5]/70 p-5 flex items-start gap-4"
            >
              <div className="p-2.5 rounded-xl bg-[#F2A7B5]/30 text-[#315C4C] shrink-0">
                <Icon className="w-5 h-5" />
              </div>
              <div>
                <h3 className="font-bold text-[#315C4C] text-sm">{p.title}</h3>
                <p className="text-xs text-[#1E3A30]/80 mt-1 leading-relaxed">{p.text}</p>
              </div>
            </div>
          );
        })}
      </section>

      {/* Public Dataset Sources */}
      <section className="rounded-2xl bg-[#FFFCF5] border border-[#E6DEC8] p-6 shadow-sm">
        <div className="flex items-center gap-2 mb-4">
          <Database className="w-5 h-5 text-[#315C4C]" />
          <h2 className="text-xl font-bold text-[#315C4C]">Public Reference Dataset Sources</h2>
        </div>
        <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
          {datasets.map((ds) => (
            <div key={ds.id} className="rounded-xl bg-[#FFF7E8] border border-[#E6DEC8] p-4 flex flex-col justify-between">
              <div>
                <span className="inline-block text-[11px] font-bold uppercase tracking-wider px-2.5 py-0.5 rounded-full bg-[#315C4C] text-[#FFF7E8] mb-2">
                  {ds.modality}
                </span>
                <h3 className="font-bold text-sm text-[#315C4C]">{ds.name}</h3>
                <p className="text-xs text-[#1E3A30]/80 mt-1.5 leading-relaxed">{ds.description}</p>
                <p className="text-[11px] text-[#315C4C] font-medium mt-2">Cohort: {ds.samples}</p>
              </div>
              <a
                href={ds.url}
                target="_blank"
                rel="noreferrer"
                className="mt-3 inline-flex items-center gap-1.5 text-xs font-semibold text-[#315C4C] hover:text-[#D97B8E] underline"
              >
                Open Dataset Repository
                <ExternalLink className="w-3.5 h-3.5" />
              </a>
            </div>
          ))}
        </div>
      </section>
    </div>
  );
}
