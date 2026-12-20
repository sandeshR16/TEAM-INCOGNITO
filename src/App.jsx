/**
 * Root component of the Virtual Organ-on-Chip React app.
 *
 * The full simulation UI lives in Virtual Organ-on-Chip.html (self-contained,
 * open it directly in a browser).  This React app is the starting point for a
 * component-based rewrite that uses the FastAPI backend.  It currently renders
 * a landing page that links to the standalone HTML demo and the API docs.
 */

export default function App() {
  return (
    <main style={{ maxWidth: 820, margin: '0 auto', padding: '48px 24px' }}>
      <h1 style={{ fontFamily: "'Space Grotesk', system-ui, sans-serif", fontSize: 28, marginBottom: 8 }}>
        Virtual Organ-on-Chip
      </h1>
      <p style={{ color: '#53686f', marginTop: 0 }}>
        Microfluidic simulation with machine-learning monitoring.
      </p>

      <section style={{ marginTop: 32 }}>
        <h2 style={{ fontSize: 18 }}>Quick start</h2>
        <ul style={{ lineHeight: 2 }}>
          <li>
            <strong>Standalone demo:</strong>{' '}
            open <code>Virtual Organ-on-Chip.html</code> directly in a browser.
            No install needed.
          </li>
          <li>
            <strong>Backend API:</strong>{' '}
            run <code>uvicorn main:app --reload</code> inside the{' '}
            <code>backend/</code> folder, then visit{' '}
            <a href="http://localhost:8000/docs">http://localhost:8000/docs</a>.
          </li>
          <li>
            <strong>This React app:</strong>{' '}
            run <code>npm install &amp;&amp; npm run dev</code> in the project
            root, then open{' '}
            <a href="http://localhost:5173">http://localhost:5173</a>.
          </li>
        </ul>
      </section>

      <section style={{ marginTop: 32 }}>
        <h2 style={{ fontSize: 18 }}>Project structure</h2>
        <pre
          style={{
            background: '#f0f4f5',
            border: '1px solid #cddadd',
            borderRadius: 8,
            padding: '14px 16px',
            fontSize: 13,
            lineHeight: 1.7,
            overflowX: 'auto',
          }}
        >
{`TEAM-INCOGNITO/
├── Virtual Organ-on-Chip.html   standalone simulation (open in browser)
├── index.html                   React app entry point
├── src/
│   ├── main.jsx                 React entry
│   ├── App.jsx                  root component (this file)
│   └── index.css
├── backend/
│   ├── main.py                  FastAPI application
│   ├── simulation.py            headless physics model
│   ├── ai_model.py              Isolation Forest + Random Forest
│   ├── database.py              SQLAlchemy session factory
│   ├── models.py                ORM table definitions
│   └── requirements.txt
└── package.json`}
        </pre>
      </section>
    </main>
  )
}
