from fastapi import FastAPI
from app.views import router

app = FastAPI(title="Dynamic Image Classification API")
app.include_router(router)
