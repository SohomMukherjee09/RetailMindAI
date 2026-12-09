from fastapi import FastAPI
from api.routes.test_routes import router as test_router
from api.routes.knowledge import router as knowledge_router
from api.routes.users import router as users_router
from api.routes.persistent_query import router as persistent_query_router
app = FastAPI(title="Northstar KnowledgeHub API")
app.include_router(test_router)
app.include_router(knowledge_router)
app.include_router(users_router)
app.include_router(persistent_query_router)


@app.get("/health")
def health():
    return {"status": "ok"}
