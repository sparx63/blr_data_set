# Beyond the Canopy dashboard

A light, plain-language dashboard for the Beyond the Canopy API.

## Run locally

```bash
cd frontend
cp .env.example .env   # optional
npm install
npm run gen:api        # regenerate TypeScript types from openapi.json
npm run dev
```

Open http://127.0.0.1:5173

The default API is `https://beyond-the-canopy.onrender.com`. Set `VITE_API_BASE` or `VITE_API_BASE_URL` to point at a local server (`http://127.0.0.1:7860` or `http://127.0.0.1:8000`).

The free API host may sleep. The app shows **Starting the server** and retries for 60 seconds.
