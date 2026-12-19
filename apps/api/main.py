from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
import uvicorn

from apps.api.v1.endpoints.health import router as health_router
from apps.api.v1.router import router as chat_router
from apps.api.v1.endpoints.test import router as test_router

app = FastAPI(title="APIs")
app.add_middleware(
    CORSMiddleware,
    # Vite picks the next free port when 5173 is taken, so match any localhost port in dev.
    allow_origin_regex=r"http://(localhost|127\.0\.0\.1):\d+",
    allow_methods=["*"],
    allow_headers=["*"],
)
app.include_router(health_router)
app.include_router(chat_router)
app.include_router(test_router)



if __name__ == "__main__":
    uvicorn.run("apps.api.main:app", host="0.0.0.0", port=8000, reload=False)


# python -m apps.api.main  
