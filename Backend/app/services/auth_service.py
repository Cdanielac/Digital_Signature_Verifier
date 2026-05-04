from passlib.hash import bcrypt
from app.models.user import User
from app.schemas.user_schema import UserCreate
from app.core.security import hash_password, verify_password, create_access_token

async def create_user(user_data: UserCreate) -> User:
    hashed_pw = hash_password(user_data.password)
    user = User(email=user_data.email, hashed_password=hashed_pw)
    await user.insert()
    return user

async def authenticate_user(email: str, password: str):
    user = await User.find_one(User.email == email)
    if not user:
        return None
    if not verify_password(password, user.hashed_password):
        return None
    return user

async def login_user(email: str, password: str) -> str:
    user = await authenticate_user(email, password)
    if not user:
        return None
    token = create_access_token({"sub": str(user.id), "email": user.email, "role": user.role})
    return token
