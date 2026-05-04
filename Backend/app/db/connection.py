import motor.motor_asyncio
from beanie import init_beanie
from app.config.config import settings
from app.models.user import User

async def init_db():
    client = motor.motor_asyncio.AsyncIOMotorClient(settings.MONGO_URL)
    db = client[settings.DB_NAME]
    await init_beanie(database=db, document_models=[User])
