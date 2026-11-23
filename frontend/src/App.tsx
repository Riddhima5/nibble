import { Link, Route, Routes } from "react-router-dom";
import { Layout } from "./components/Layout";
import { AnalyzePage } from "./pages/AnalyzePage";

function NotFound() {
  return (
    <div className="card mx-auto max-w-md text-center">
      <p aria-hidden="true" className="text-5xl">
        🍪
      </p>
      <h1 className="mt-2 text-2xl font-bold">Someone ate this page</h1>
      <p className="muted mt-2">The page you're looking for doesn't exist.</p>
      <Link to="/" className="btn-primary mt-6">
        Back to Analyze
      </Link>
    </div>
  );
}

export default function App() {
  return (
    <Routes>
      <Route element={<Layout />}>
        <Route index element={<AnalyzePage />} />
        <Route path="*" element={<NotFound />} />
      </Route>
    </Routes>
  );
}
