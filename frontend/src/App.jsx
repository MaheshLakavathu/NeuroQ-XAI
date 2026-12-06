import React, { useEffect, useState } from 'react';
import { Atom, Home, Mic, PenTool, Dna, LayoutDashboard } from 'lucide-react';
import { api } from './api';
import HomePage from './pages/HomePage';
import SpeechPage from './pages/SpeechPage';
import HandwritingPage from './pages/HandwritingPage';
import BiomarkerPage from './pages/BiomarkerPage';
import ResultsDashboard from './pages/ResultsDashboard';

export default function App() {
  const [activeTab, setActiveTab] = useState('home');
  const [datasets, setDatasets] = useState([]);
  const [metricsReport, setMetricsReport] = useState(null);
  const [speechResult, setSpeechResult] = useState(null);
  const [handwritingResult, setHandwritingResult] = useState(null);
  const [biomarkerResult, setBiomarkerResult] = useState(null);
  const [predictionResult, setPredictionResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [backendStatus, setBackendStatus] = useState('connecting');

  useEffect(() => {
    Promise.all([api.getHealth(), api.getDatasets(), api.getMetrics()])
      .then(([health, ds, metrics]) => {
        setBackendStatus(health.status === 'healthy' ? 'connected' : 'offline');
        setDatasets(ds.datasets || []);
        setMetricsReport(metrics);
      })
      .catch(() => setBackendStatus('offline'));
  }, []);

  const handleQuickDemo = async (profile) => {
    setLoading(true);
    try {
      const [sp, hw, bio, pred] = await Promise.all([
        api.analyzeSpeech(null, profile),
        api.analyzeHandwriting(null, profile),
        api.analyzeBiomarkers(null, true, profile === 'parkinson' ? 0 : 1),
        api.predictMultimodal({ demo_profile: profile }),
      ]);
      setSpeechResult(sp);
      setHandwritingResult(hw);
      setBiomarkerResult(bio);
      setPredictionResult(pred);
      setActiveTab('results');
    } catch (err) {
      alert(`Backend API error: ${err.message}`);
    } finally {
      setLoading(false);
    }
  };

  const handlePredictFromStaged = async () => {
    setLoading(true);
    try {
      const payload = {
        speech_features: speechResult?.features || null,
        handwriting_features: handwritingResult?.features || null,
        biomarker_features: biomarkerResult?.features || null,
      };
      if (!payload.speech_features && !payload.handwriting_features && !payload.biomarker_features) {
        payload.demo_profile = 'parkinson';
      }
      const pred = await api.predictMultimodal(payload);
      setPredictionResult(pred);
      setActiveTab('results');
    } catch (err) {
      alert(`Prediction failed: ${err.message}`);
    } finally {
      setLoading(false);
    }
  };

  const navItems = [
    { id: 'home', label: 'Home', icon: Home },
    { id: 'speech', label: 'Speech Analysis', icon: Mic },
    { id: 'handwriting', label: 'Handwriting', icon: PenTool },
    { id: 'biomarkers', label: 'Biomarkers', icon: Dna },
    { id: 'results', label: 'Results & XAI', icon: LayoutDashboard },
  ];

  return (
    <div className="min-h-screen bg-[#FFF7E8] text-[#1E3A30] flex flex-col">
      {/* Top Navbar */}
      <header className="sticky top-0 z-30 bg-[#315C4C] text-[#FFF7E8] border-b border-[#224236] shadow-sm">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 py-3 flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-2.5 cursor-pointer" onClick={() => setActiveTab('home')}>
            <div className="w-9 h-9 rounded-xl bg-[#F2A7B5] text-[#1E3A30] flex items-center justify-center font-bold">
              <Atom className="w-5 h-5" />
            </div>
            <div>
              <div className="font-bold text-base leading-tight">NeuroQ-XAI</div>
              <div className="text-[11px] text-[#FFF7E8]/75">Hybrid Quantum-Classical Healthcare AI</div>
            </div>
          </div>

          <nav className="flex flex-wrap items-center gap-1.5">
            {navItems.map((item) => {
              const Icon = item.icon;
              const active = activeTab === item.id;
              return (
                <button
                  key={item.id}
                  onClick={() => setActiveTab(item.id)}
                  className={`px-3.5 py-2 rounded-xl text-xs font-semibold flex items-center gap-1.5 transition ${
                    active
                      ? 'bg-[#F2A7B5] text-[#1E3A30] shadow-sm'
                      : 'text-[#FFF7E8]/90 hover:bg-[#224236]'
                  }`}
                >
                  <Icon className="w-4 h-4" />
                  {item.label}
                </button>
              );
            })}
          </nav>

          <span
            className={`text-[11px] font-semibold px-2.5 py-1 rounded-full border ${
              backendStatus === 'connected'
                ? 'bg-[#FFF7E8]/10 border-[#F2A7B5] text-[#F2A7B5]'
                : 'bg-red-900/40 border-red-300 text-red-100'
            }`}
          >
            API: {backendStatus}
          </span>
        </div>
      </header>

      {/* Main Content */}
      <main className="flex-1 max-w-7xl w-full mx-auto px-4 sm:px-6 py-8">
        {activeTab === 'home' && (
          <HomePage
            onNavigate={setActiveTab}
            datasets={datasets}
            onQuickDemo={handleQuickDemo}
            loading={loading}
          />
        )}
        {activeTab === 'speech' && (
          <SpeechPage speechResult={speechResult} setSpeechResult={setSpeechResult} />
        )}
        {activeTab === 'handwriting' && (
          <HandwritingPage
            handwritingResult={handwritingResult}
            setHandwritingResult={setHandwritingResult}
          />
        )}
        {activeTab === 'biomarkers' && (
          <BiomarkerPage
            biomarkerResult={biomarkerResult}
            setBiomarkerResult={setBiomarkerResult}
          />
        )}
        {activeTab === 'results' && (
          <ResultsDashboard
            predictionResult={predictionResult}
            metricsReport={metricsReport}
            onRunCombinedPrediction={handlePredictFromStaged}
            onQuickDemo={handleQuickDemo}
            loading={loading}
            modalityStatus={{
              speech: Boolean(speechResult),
              handwriting: Boolean(handwritingResult),
              biomarkers: Boolean(biomarkerResult),
            }}
          />
        )}
      </main>

      <footer className="border-t border-[#E6DEC8] bg-[#FFFCF5] py-4 text-center text-xs text-[#315C4C]">
        NeuroQ-XAI • Explainable Hybrid Quantum-Classical Multimodal Parkinson&apos;s Detection Framework
      </footer>
    </div>
  );
}
