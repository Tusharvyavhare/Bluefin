from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse

from backend.app.auth import router as auth_router
from backend.app.dashboard import router as dashboard_router

app = FastAPI(
    title="Bluefin API",
    description="Bluefin Fish Mapping and Prediction Platform",
    version="1.0.0"
)


# ==========================================
# REGISTER AUTHENTICATION ROUTES
# ==========================================

app.include_router(auth_router)
app.include_router(dashboard_router)

# ==========================================
# PROJECT PATHS
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Frontend pages
LOGIN_PAGE = PROJECT_ROOT / "frontend" / "login.html"
SIGNUP_PAGE = PROJECT_ROOT / "frontend" / "signup.html"
DASHBOARD_PAGE = PROJECT_ROOT / "frontend" / "dashboard.html"

# Existing map files
DATA_DIR = PROJECT_ROOT / "ml-pipeline" / "data"

GLOBAL_MAP = DATA_DIR / "bluefin_global_map.html"
SPECIES_MAP = DATA_DIR / "species_distribution_map.html"

@app.get("/")
def home():
    return FileResponse(LOGIN_PAGE)


@app.get("/signup")
def signup():
    return FileResponse(SIGNUP_PAGE)


@app.get("/dashboard")
def dashboard():
    return FileResponse(DASHBOARD_PAGE)

@app.get("/global-map")
def global_map():
    if not GLOBAL_MAP.exists():
        return {"error": "Global fish map not found"}

    return FileResponse(GLOBAL_MAP, media_type="text/html")


@app.get("/species-map")
def species_map():
    if not SPECIES_MAP.exists():
        return {"error": "Species distribution map not found"}

    return FileResponse(SPECIES_MAP, media_type="text/html")

@app.get("/health")
def health():
    return {"status": "Bluefin API is running"}