from fastapi import APIRouter, UploadFile, File, Depends, HTTPException
from app.core.dependencies import get_current_user
from app.models.user import User
from app.services.reference_service import get_reference_scores
from app.services.verification_service import DEFAULT_THRESHOLD, verify_signatures
import traceback

router = APIRouter(prefix="/verification", tags=["verification"])

@router.post("/")
async def verify(
    file1: UploadFile = File(...),
    file2: UploadFile = File(...),
    threshold: float = DEFAULT_THRESHOLD,
    current_user: User = Depends(get_current_user)
):
    try:
        # 1. Leemos los bytes aquí de forma asíncrona
        bytes1 = await file1.read()
        bytes2 = await file2.read()
        
        # 2. Llamamos al servicio SIN "await", pasándole solo los bytes
        result = verify_signatures(bytes1, bytes2, threshold)
        
        return {
            "usuario": current_user.email,
            **result
        }
    except Exception as e:
        print("ERROR EN VERIFICACION:")
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/reference-scores")
async def reference_scores(current_user: User = Depends(get_current_user)):
    """Similitudes out-of-fold del Exp 9a (genuinas vs falsificaciones hábiles)."""
    try:
        return get_reference_scores()
    except (FileNotFoundError, ValueError) as e:
        raise HTTPException(status_code=503, detail=f"Referencia no disponible: {e}")
