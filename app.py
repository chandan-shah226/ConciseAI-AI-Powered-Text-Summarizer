from fastapi import FastAPI, Request, HTTPException
from pydantic import BaseModel
from transformers import T5ForConditionalGeneration, T5Tokenizer
import torch
import re 
from fastapi.templating import Jinja2Templates
from fastapi.responses import HTMLResponse
import os
import logging
from contextlib import asynccontextmanager

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger("text-summarizer")

# Global variables for model, tokenizer, and device
model = None
tokenizer = None
device = None
model_loaded = False
model_error = ""

@asynccontextmanager
async def lifespan(app: FastAPI):
    global model, tokenizer, device, model_loaded, model_error
    logger.info("Initializing application startup...")
    
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    MODEL_DIR = os.path.join(BASE_DIR, "saved_summary_model")
    
    # 1. Determine torch execution device
    if torch.backends.mps.is_available():
        device = torch.device("mps")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")
    logger.info(f"Selected computation device: {device}")
    
    # 2. Check if model folder exists
    if not os.path.exists(MODEL_DIR):
        model_error = f"Model folder '{MODEL_DIR}' does not exist."
        logger.error(model_error)
        yield
        return
        
    try:
        logger.info(f"Loading tokenizer from: {MODEL_DIR}")
        tokenizer = T5Tokenizer.from_pretrained(MODEL_DIR)
        
        logger.info(f"Loading model from: {MODEL_DIR}")
        model = T5ForConditionalGeneration.from_pretrained(MODEL_DIR)
        
        # Move model to target device once
        model.to(device)
        model_loaded = True
        logger.info("Model and tokenizer loaded successfully.")
    except Exception as e:
        model_error = str(e)
        logger.error(f"Failed to load model during startup: {e}", exc_info=True)
        
    yield
    logger.info("Application shutdown completed.")

app = FastAPI(
    title="Text Summarizer App", 
    description="Production-ready Text Summarization using T5", 
    version="1.0",
    lifespan=lifespan
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
templates = Jinja2Templates(directory=os.path.join(BASE_DIR, "templates"))

class DialogueInput(BaseModel):
    dialogue: str

def clean_data(text):
    if not text:
        return ""
    # Remove HTML tags (e.g., <p>, <h1>, etc.)
    text = re.sub(r"<.*?>", " ", text)
    
    # Normalize multiple punctuation (e.g., ...., !!!!, ????) while keeping their types
    text = re.sub(r"\.{4,}", "...", text)
    text = re.sub(r"!{2,}", "!", text)
    text = re.sub(r"\?{2,}", "?", text)
    
    # Normalize lines: replace carriage returns with standard newline
    text = re.sub(r"\r\n|\r", "\n", text)
    
    # Normalize spaces: replace tabs and consecutive spaces with a single space (but preserve newlines)
    text = re.sub(r"[ \t]+", " ", text)
    
    # Strip spaces around each line but keep the line structure
    lines = [line.strip() for line in text.split("\n")]
    # Join non-empty lines with a newline
    text = "\n".join(line for line in lines if line)
    
    return text.strip()

def post_process_summary(text):
    text = text.strip()
    if not text:
        return ""
    
    # Helper to capitalize sentences
    def capitalize_match(match):
        return match.group(1) + match.group(2).upper()
    
    # Capitalize the first letter of the text
    text = text[0].upper() + text[1:]
    
    # Capitalize the first letter of each sentence after sentence-ending punctuation (., !, ?) and whitespace
    text = re.sub(r"([.!?]\s+)([a-z])", capitalize_match, text)
    
    # Capitalize standalone "i" to "I"
    text = re.sub(r"\bi\b", "I", text)
    
    return text

def summarize_dialogue(dialogue: str) -> str:
    cleaned_dialogue = clean_data(dialogue)
    if not cleaned_dialogue:
        return ""

    # Prepend T5 task prefix if not already present
    if not cleaned_dialogue.lower().startswith("summarize:"):
        input_text = "summarize: " + cleaned_dialogue
    else:
        input_text = cleaned_dialogue

    # Tokenize input text
    inputs = tokenizer(
        input_text,
        padding="max_length",
        max_length=512,
        truncation=True,
        return_tensors="pt"
    ).to(device)

    # Generate summary tokens using no_grad context for performance
    with torch.no_grad():
        targets = model.generate(
            input_ids=inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
            max_length=150,
            min_length=15,
            num_beams=5,
            length_penalty=1.0,
            repetition_penalty=2.0,
            no_repeat_ngram_size=3,
            early_stopping=True
        )
    
    # Decode and format summary
    summary = tokenizer.decode(targets[0], skip_special_tokens=True)
    summary = post_process_summary(summary)
    return summary

# API endpoints
@app.post("/summarize/")
async def summarize(dialogue_input: DialogueInput):
    # 1. Error check: Model loading state
    if not model_loaded:
        logger.error("Summarization failed: model is not loaded.")
        raise HTTPException(
            status_code=503,
            detail=f"Model loading failed or is missing on the server. Details: {model_error}"
        )

    # 2. Error check: Empty input
    dialogue = dialogue_input.dialogue.strip() if dialogue_input.dialogue else ""
    if not dialogue:
        logger.warning("Summarization failed: input content is empty.")
        raise HTTPException(
            status_code=400,
            detail="Input content cannot be empty."
        )

    try:
        logger.info(f"Summarizing text input of length {len(dialogue)} characters.")
        summary = summarize_dialogue(dialogue)
        logger.info(f"Successfully generated summary of length {len(summary)} characters.")
        return {"summary": summary}
    except Exception as e:
        logger.error(f"Internal exception during summarization: {e}", exc_info=True)
        raise HTTPException(
            status_code=500,
            detail="An internal error occurred during text generation. Please try again."
        )

@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    return templates.TemplateResponse(request, "index.html")
