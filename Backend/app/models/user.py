from beanie import Document
from pydantic import EmailStr

class User(Document):
    email: EmailStr
    hashed_password: str
    role: str = "user"

    class Settings:
        name = "user"  # colección en MongoDB
