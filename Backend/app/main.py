from fastapi import FastAPI
from app.db.connection import init_db
from app.routes import auth, verification

app = FastAPI(title="Verificación de Firmas")

# Routers
app.include_router(auth.router)
app.include_router(verification.router)

@app.on_event("startup")
async def start_db():
    await init_db()
