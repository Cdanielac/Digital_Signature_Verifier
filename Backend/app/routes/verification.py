from fastapi import APIRouter, UploadFile, File, Depends, HTTPException
from app.core.dependencies import get_current_user
from app.models.user import User
from app.services.verification_service import verify_signatures
import traceback

router = APIRouter(prefix="/verification", tags=["verification"])

@router.post("/")
async def verify(
    file1: UploadFile = File(...),
    file2: UploadFile = File(...),
    threshold: float = 0.8,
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
        print("❌ ERROR EN VERIFICACIÓN:")
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))