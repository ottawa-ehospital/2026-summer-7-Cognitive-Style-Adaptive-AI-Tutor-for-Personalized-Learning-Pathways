import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

# Import your agent from your original script
from physioAgent import agent

app = FastAPI()

# Allow frontend to cross-communicate safely
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class ChatRequest(BaseModel):
    message: str

@app.post("/api/chat")
def handle_chat_query(payload: ChatRequest):  # 💡 REMOVED 'async' here so FastAPI delegates it to an external worker thread
    try:
        # Run your Pydantic AI agent synchronously
        result = agent.run_sync(payload.message)
        
        # Verify that the agent returned valid data
        if not result or not hasattr(result, 'output') or not result.output:
            raise HTTPException(status_code=500, detail="Agent failed to produce a valid structured output structure.")

        return {
            "explanation": result.output.explanation,
            "options": [opt.model_dump() for opt in result.output.options]
        }
    except Exception as e:
        # This will catch the exact error and print it directly into your Uvicorn console logs
        print(f"\n[CRITICAL BACKEND ERROR]: {str(e)}\n")
        raise HTTPException(status_code=500, detail=f"Internal Agent Error: {str(e)}")

if __name__ == "__main__":
    uvicorn.run("server:app", host="127.0.0.1", port=8000, reload=True)