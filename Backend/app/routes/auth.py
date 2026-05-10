from fastapi import APIRouter, HTTPException, status
from app.schemas.user_schema import UserCreate, UserResponse
from app.schemas.auth_schema import LoginRequest, TokenResponse
from app.services.auth_service import create_user, login_user

router = APIRouter(prefix="/auth", tags=["auth"])


@router.post("/register", response_model=UserResponse)
async def register(user: UserCreate):
    new_user = await create_user(user)
    return UserResponse(id=str(new_user.id), email=new_user.email, role=new_user.role)


@router.post("/login", response_model=TokenResponse)
async def login(request: LoginRequest):
    token = await login_user(request.email, request.password)
    if not token:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Credenciales inválidas")
    return TokenResponse(access_token=token)
