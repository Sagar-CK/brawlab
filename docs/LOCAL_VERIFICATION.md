# Local website verification

October 23, 2026.

- Personal website build passes (`tsc -b && vite build`).
- Brawl Lab note build passes (`npm run build`); Mermaid's dynamically loaded dependency emits a bundle-size advisory.
- Both note-storage tests pass: disk persistence, external-edit conflict rejection, concurrent-save serialization, and path validation.
- T3 built-in browser: edited the alignment research question, clicked Save, confirmed the Markdown file changed, reloaded, and confirmed the revised question persisted.
- The page renders one Mermaid SVG. The local video reports 120.08 seconds and its range request returns HTTP 206.
- The personal-site proxy route and direct note server both respond. Cross-origin writes are rejected with HTTP 403.
- Desktop layout inspected; no horizontal page overflow measured at 1280 pixels. T3 accepted mobile viewport settings but continued reporting a 1280-pixel viewport, so an actual mobile-viewport check is not claimed.
- Built-in preview snapshots intermittently timed out; built-in click, type, evaluate and navigation completed the persistence check. A separate browser used during initial troubleshooting was closed; final checks used only T3's browser as requested.
- Data integrity audit passes for 547 raw files / 538 unique replays, with four corruption cases rejected by the local replay decoder.

Servers left running at `127.0.0.1:5173` (personal website) and `127.0.0.1:5174` (Brawl Lab note), as requested. Startup and shutdown commands are in the repository README.
