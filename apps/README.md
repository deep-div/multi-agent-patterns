# Running the Application

This directory contains the FastAPI backend in `api/` and the React/Vite frontend in `frontend/`.

## Prerequisites

- Python 3.13+
- Node.js 18+
- npm
- A configured `.env` file in the repository root (`E:\Products\multi-agent-patterns\.env`)

The backend requires model, embedding, search, and weather settings. See the root [README](../README.md#configuration) for the complete environment-variable list.

## Start the Backend

Open PowerShell in the repository root:

```powershell
cd E:\Products\multi-agent-patterns

python -m venv .venv
.\.venv\Scripts\Activate.ps1

pip install -r requirements.txt
python -m apps.api.main
```

The API starts at:

- API: `http://localhost:8000`
- Swagger UI: `http://localhost:8000/docs`
- Health check: `http://localhost:8000/health`

Keep this terminal running.

If the virtual environment already exists, activate it and run only:

```powershell
cd E:\Products\multi-agent-patterns
.\.venv\Scripts\Activate.ps1
python -m apps.api.main
```

## Start the Frontend

Open a second PowerShell terminal:

```powershell
cd E:\Products\multi-agent-patterns\apps\frontend
npm install
npm run dev
```

Open the Vite URL shown in the terminal, normally `http://localhost:5173`.

The frontend API URL is configured in `apps/frontend/.env`:

```env
VITE_API_URL=http://localhost:8000
```

The backend must be running before sending chat messages from the frontend.
