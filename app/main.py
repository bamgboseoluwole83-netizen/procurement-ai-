import os
import logging
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from dotenv import load_dotenv

from semantic_kernel import Kernel
from semantic_kernel.connectors.ai.open_ai import OpenAIChatCompletion, AzureChatCompletion
from semantic_kernel.connectors.ai.open_ai.prompt_execution_settings.open_ai_prompt_execution_settings import (
    OpenAIChatPromptExecutionSettings,
)
from semantic_kernel.connectors.ai.function_choice_behavior import FunctionChoiceBehavior
from semantic_kernel.functions import KernelArguments

from app.plugins.inventory_plugin import InventoryPlugin
from app.plugins.vendor_plugin import VendorPlugin

# Load environment variables
load_dotenv()

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Global Kernel instance
kernel: Kernel = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    global kernel
    logger.info("Initializing Semantic Kernel...")
    
    kernel = Kernel()

    service_id = "default"
    
    # Configure AI Service based on env
    # Note: Ensure you have set the environment variables in .env
    if os.getenv("GLOBAL_LLM_SERVICE") == "AzureOpenAI":
        logger.info("Using Azure OpenAI Service")
        kernel.add_service(
            AzureChatCompletion(
                service_id=service_id,
                deployment_name=os.getenv("AZURE_OPENAI_DEPLOYMENT_NAME"),
                endpoint=os.getenv("AZURE_OPENAI_ENDPOINT"),
                api_key=os.getenv("AZURE_OPENAI_API_KEY"),
                api_version=os.getenv("AZURE_OPENAI_API_VERSION"),
            )
        )
    else:
        logger.info("Using OpenAI Service")
        kernel.add_service(
            OpenAIChatCompletion(
                service_id=service_id,
                ai_model_id=os.getenv("OPENAI_CHAT_MODEL_ID", "gpt-4o"),
                api_key=os.getenv("OPENAI_API_KEY"),
                org_id=os.getenv("OPENAI_ORG_ID"),
            )
        )

    # Register Plugins
    kernel.add_plugin(InventoryPlugin(), plugin_name="Inventory")
    kernel.add_plugin(VendorPlugin(), plugin_name="Vendor")

    logger.info("Semantic Kernel initialized successfully.")
    yield
    # Cleanup if needed

app = FastAPI(lifespan=lifespan, title="ProcureSmart AI")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class ProcureRequest(BaseModel):
    item_name: str
    quantity: int

class ProcureResponse(BaseModel):
    recommendation: str

@app.post("/procure_suggest", response_model=ProcureResponse)
async def procure_suggest(request: ProcureRequest):
    if not kernel:
        raise HTTPException(status_code=500, detail="Kernel not initialized")

    try:
        # Create execution settings to enable auto function calling
        # This replaces the need for Planners in simple agentic scenarios
        settings = OpenAIChatPromptExecutionSettings(
            service_id="default",
            function_choice_behavior=FunctionChoiceBehavior.Auto()
        )

        prompt = f"""
        User needs to procure items.
        Item: {request.item_name}
        Quantity: {request.quantity}

        Steps:
        1. Check the local inventory for stock levels of the requested item.
        2. If stock is insufficient for the requested quantity, get quotes from vendors.
        3. If stock is sufficient, recommend using internal stock.
        4. Provide a final summary recommendation including costs if applicable.
        """

        # Invoke the kernel with the prompt and settings
        result = await kernel.invoke_prompt(
            prompt=prompt,
            arguments=KernelArguments(settings=settings)
        )

        return ProcureResponse(recommendation=str(result))

    except Exception as e:
        logger.error(f"Error processing request: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/")
async def root():
    return {"message": "Welcome to ProcureSmart AI API"}
