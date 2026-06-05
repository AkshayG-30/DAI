# DecipherAI — Frontend Deployment Report

**Date:** 2026-06-05
**Target Platform:** Vercel (frontend) → Hugging Face Spaces (backend)
**Backend URL:** `https://akshay30-decipherai-api.hf.space`

---

## Files Modified

| File | Action | Description |
|------|--------|-------------|
| `src/App.js` | Modified | Replaced inline `API_URL` constant with import from `src/config.js` |
| `src/config.js` | **Created** | Centralized `API_BASE_URL` constant; single source of truth |
| `.env.production` | **Created** | Sets `REACT_APP_API_URL` to Hugging Face backend for production builds |
| `.env.example` | Updated | Added production URL documentation |
| `public/script.js` | **Deleted** | Dead code — not referenced by `index.html` or any React component |

## API Endpoints Found

| # | Endpoint | File | Line | Method | Purpose |
|---|----------|------|------|--------|---------|
| 1 | `${API_URL}/analyze` | `src/App.js` | 436 | POST | Image upload + OCR + translation pipeline |
| 2 | `${API_URL}/chat` | `src/App.js` | 480 | POST | Scholar chatbot assistant |

## API Endpoints Updated

Both endpoints already used the `API_URL` variable (set up in the previous deployment session). The change made here was to **centralize** the constant into `src/config.js` so any future files can import from one place.

| Endpoint | Status |
|----------|--------|
| `/analyze` | ✅ Uses centralized `API_BASE_URL` via `config.js` |
| `/chat` | ✅ Uses centralized `API_BASE_URL` via `config.js` |

## Dead Code Removed

| File | Reason |
|------|--------|
| `public/script.js` | Standalone vanilla JS with its own hardcoded `localhost:5000` fallback. Not imported by `index.html`, not used by any React component. Legacy artifact from pre-React version. |

## Build Status

```
✅ npm run build — PASSED

File sizes after gzip:
  70.44 kB  build/static/js/main.5b647b47.js
  12.31 kB  build/static/css/main.ae5fe21c.css
```

- No errors
- No warnings (only an informational deprecation notice about `fs.F_OK` and a browserslist data age notice — neither affects deployment)

## Environment Variable Behavior

| Environment | Source | `REACT_APP_API_URL` value |
|-------------|--------|---------------------------|
| `npm start` (local dev) | `.env.local` | `http://localhost:5000` |
| `npm run build` (local) | `.env.local` overrides `.env.production` | `http://localhost:5000` |
| Vercel build | `.env.production` (or Vercel dashboard env var) | `https://akshay30-decipherai-api.hf.space` |

> **Note:** CRA loads `.env.local` in all environments except `test`. On Vercel, `.env.local` does not exist, so `.env.production` is used. Alternatively, set `REACT_APP_API_URL` directly in Vercel's Environment Variables dashboard for the most explicit control.

## Deployment Checklist for Vercel

- [x] All API calls use `${API_URL}/endpoint` (no hardcoded localhost)
- [x] Centralized config layer (`src/config.js`)
- [x] `.env.production` created with HF Spaces URL
- [x] Dead code removed (`public/script.js`)
- [x] Production build compiles successfully
- [x] Local development workflow preserved (`.env.local` still points to localhost:5000)
- [x] No backend files modified
- [x] No UI behavior changes

## Remaining Deployment Blockers

| # | Blocker | Severity | Resolution |
|---|---------|----------|------------|
| 1 | **Vercel env var** | Low | Set `REACT_APP_API_URL=https://akshay30-decipherai-api.hf.space` in Vercel dashboard for explicit control (optional — `.env.production` already handles this) |
| 2 | **CORS on HF backend** | Medium | Ensure the HF Spaces backend allows `https://<your-vercel-domain>` in its CORS `Access-Control-Allow-Origin` header |
| 3 | **Browserslist data** | Info | Run `npx update-browserslist-db@latest` to silence the informational warning (non-blocking) |

**No blocking issues for deployment.** The frontend is ready to deploy to Vercel.
