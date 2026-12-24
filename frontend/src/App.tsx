import { Route, Routes } from "react-router-dom";
import { Layout } from "./components/Layout";
import { WakeProvider } from "./context/WakeContext";
import { AcousticPage } from "./pages/AcousticPage";
import { AdaptationPage } from "./pages/AdaptationPage";
import { AdaptionPage } from "./pages/AdaptionPage";
import { CameraPage } from "./pages/CameraPage";
import { DiscoveryPage } from "./pages/DiscoveryPage";
import { EcologyPage } from "./pages/EcologyPage";
import { GhostAuditPage } from "./pages/ghost/GhostAuditPage";
import { GhostOverviewPage } from "./pages/ghost/GhostOverviewPage";
import { GhostPlanPage } from "./pages/ghost/GhostPlanPage";
import { GhostSitesPage } from "./pages/ghost/GhostSitesPage";
import { GhostTrendsPage } from "./pages/ghost/GhostTrendsPage";
import { GhostValidationPage } from "./pages/ghost/GhostValidationPage";
import { OverviewPage } from "./pages/OverviewPage";
import { QueuePage } from "./pages/QueuePage";
import { RecognitionPage } from "./pages/RecognitionPage";
import { RegistryPage } from "./pages/RegistryPage";
import { ReportPage } from "./pages/ReportPage";
import { ReviewQueuePage } from "./pages/ReviewQueuePage";
import { WildlifePage } from "./pages/WildlifePage";

export default function App() {
  return (
    <WakeProvider>
      <Routes>
        <Route element={<Layout />}>
          <Route path="/" element={<OverviewPage />} />
          <Route path="/recognition" element={<RecognitionPage />} />
          <Route path="/acoustic" element={<AcousticPage />} />
          <Route path="/cameras" element={<CameraPage />} />
          <Route path="/discovery" element={<DiscoveryPage />} />
          <Route path="/registry" element={<RegistryPage />} />
          <Route path="/adaptation" element={<AdaptationPage />} />
          <Route path="/wildlife" element={<WildlifePage />} />
          <Route path="/ecology" element={<EcologyPage />} />
          <Route path="/queue" element={<QueuePage />} />
          <Route path="/reviews" element={<ReviewQueuePage />} />
          <Route path="/report" element={<ReportPage />} />
          <Route path="/adaption" element={<AdaptionPage />} />
          <Route path="/ghost" element={<GhostOverviewPage />} />
          <Route path="/ghost/audit" element={<GhostAuditPage />} />
          <Route path="/ghost/validation" element={<GhostValidationPage />} />
          <Route path="/ghost/trends" element={<GhostTrendsPage />} />
          <Route path="/ghost/sites" element={<GhostSitesPage />} />
          <Route path="/ghost/plan" element={<GhostPlanPage />} />
        </Route>
      </Routes>
    </WakeProvider>
  );
}
