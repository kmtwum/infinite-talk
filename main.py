"""
FastAPI Inference Server for InfiniteTalk
Audio-driven talking video generation API
"""
import os
import io
import sys
import json
import uuid
import logging
import tempfile
import warnings
from datetime import datetime
from typing import Optional
from contextlib import asynccontextmanager

warnings.filterwarnings('ignore')

import torch
import httpx
import librosa
import numpy as np
import pyloudnorm as pyln
import soundfile as sf
from PIL import Image
from einops import rearrange
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

import wan
from wan.configs import SIZE_CONFIGS, WAN_CONFIGS
from wan.utils.multitalk_utils import save_video_ffmpeg
from transformers import Wav2Vec2FeatureExtractor
from src.audio_analysis.wav2vec2 import Wav2Vec2Model

# ============================================================================
# Configuration
# ============================================================================

# Model paths (adjust as needed for your setup)
CKPT_DIR = os.getenv("CKPT_DIR", "weights/Wan2.1-I2V-14B-480P")
WAV2VEC_DIR = os.getenv("WAV2VEC_DIR", "weights/chinese-wav2vec2-base")
INFINITETALK_DIR = os.getenv("INFINITETALK_DIR", "weights/InfiniteTalk/single/infinitetalk.safetensors")

# Predefined image path (placeholder for now)
DEFAULT_IMAGE_PATH = os.getenv("DEFAULT_IMAGE_PATH", "examples/single/ref_image.png")

# TTS Server configuration
TTS_SERVER_URL = os.getenv("TTS_SERVER_URL", "http://tts:8000/generate")

# Output directory
OUTPUT_DIR = os.getenv("OUTPUT_DIR", "/tmp/infinitetalk_outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Logging setup
logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)s: %(message)s",
    handlers=[logging.StreamHandler(stream=sys.stdout)]
)
logger = logging.getLogger(__name__)

# ============================================================================
# Global Model State
# ============================================================================

class ModelState:
    """Container for loaded models"""
    pipeline: Optional[wan.InfiniteTalkPipeline] = None
    wav2vec_feature_extractor = None
    audio_encoder = None
    device: torch.device = None

models = ModelState()

# ============================================================================
# Request/Response Models
# ============================================================================

class GenerateRequest(BaseModel):
    """Request model for video generation"""
    text: str = Field(..., description="Text to be spoken (sent to TTS server)")
    prompt: str = Field(
        default="A person speaking naturally with clear lip movements and natural expressions.",
        description="Visual prompt describing the scene"
    )
    source_aud: Optional[str] = Field(None, description="Source audio URL for TTS voice cloning")
    size: str = Field(default="infinitetalk-480", description="Output resolution: 'infinitetalk-480' or 'infinitetalk-720'")
    sample_steps: int = Field(default=40, ge=1, le=100, description="Number of sampling steps")
    text_guide_scale: float = Field(default=5.0, ge=0.0, le=20.0, description="Text guidance scale")
    audio_guide_scale: float = Field(default=4.0, ge=0.0, le=20.0, description="Audio guidance scale")
    max_frame_num: int = Field(default=1000, ge=81, le=2500, description="Maximum frames (~25 fps)")
    motion_frame: int = Field(default=9, ge=1, le=25, description="Motion frame count")
    seed: int = Field(default=-1, description="Random seed (-1 for random)")
    tts_speed: int = Field(default=1, ge=1, le=3, description="TTS speech speed")

class GenerateResponse(BaseModel):
    """Response model for video generation"""
    video_path: str
    message: str
    duration_seconds: float

class HealthResponse(BaseModel):
    """Health check response"""
    status: str
    gpu_available: bool
    gpu_name: Optional[str] = None
    gpu_memory_gb: Optional[float] = None
    models_loaded: bool

# ============================================================================
# Audio Processing Utilities
# ============================================================================

def loudness_norm(audio_array: np.ndarray, sr: int = 16000, lufs: float = -23) -> np.ndarray:
    """Normalize audio loudness to target LUFS"""
    meter = pyln.Meter(sr)
    loudness = meter.integrated_loudness(audio_array)
    if abs(loudness) > 100:
        return audio_array
    normalized_audio = pyln.normalize.loudness(audio_array, loudness, lufs)
    return normalized_audio

def get_audio_embedding(
    speech_array: np.ndarray,
    wav2vec_feature_extractor,
    audio_encoder,
    sr: int = 16000,
    device: torch.device = torch.device('cuda')
) -> torch.Tensor:
    """Extract audio embedding using wav2vec2"""
    audio_duration = len(speech_array) / sr
    video_length = audio_duration * 25  # 25 fps

    # Feature extraction
    audio_feature = np.squeeze(
        wav2vec_feature_extractor(speech_array, sampling_rate=sr).input_values
    )
    audio_feature = torch.from_numpy(audio_feature).float().to(device=device)
    audio_feature = audio_feature.unsqueeze(0)

    # Audio encoder forward pass
    with torch.no_grad():
        embeddings = audio_encoder(audio_feature, seq_len=int(video_length), output_hidden_states=True)

    if len(embeddings) == 0:
        raise ValueError("Failed to extract audio embedding")

    audio_emb = torch.stack(embeddings.hidden_states[1:], dim=1).squeeze(0)
    audio_emb = rearrange(audio_emb, "b s d -> s b d")
    
    return audio_emb.cpu().detach()

async def fetch_tts_audio(
    text: str,
    source_aud: Optional[str] = None,
    speed: int = 1
) -> np.ndarray:
    """Fetch synthesized audio from TTS server"""
    payload = {
        "text": text,
        "source_aud": source_aud or "",
        "split_sentences": True,
        "streaming": False,
        "speed": speed
    }
    
    async with httpx.AsyncClient(timeout=120.0) as client:
        response = await client.post(TTS_SERVER_URL, json=payload)
        response.raise_for_status()
        
        # Parse audio from response
        audio_bytes = response.content
        
        # Load audio from bytes
        with io.BytesIO(audio_bytes) as audio_buffer:
            audio_array, sr = sf.read(audio_buffer)
            
        # Resample to 16kHz if necessary
        if sr != 16000:
            audio_array = librosa.resample(audio_array, orig_sr=sr, target_sr=16000)
            
        # Normalize loudness
        audio_array = loudness_norm(audio_array, sr=16000)
        
        return audio_array

# ============================================================================
# Model Loading
# ============================================================================

def load_models():
    """Load all models to GPU"""
    logger.info("Loading models to GPU...")
    
    device = torch.device("cuda:0")
    models.device = device
    
    # Load InfiniteTalk pipeline
    cfg = WAN_CONFIGS["infinitetalk-14B"]
    logger.info(f"Creating InfiniteTalkPipeline from {CKPT_DIR}")
    
    models.pipeline = wan.InfiniteTalkPipeline(
        config=cfg,
        checkpoint_dir=CKPT_DIR,
        device_id=0,
        rank=0,
        t5_fsdp=False,
        dit_fsdp=False,
        use_usp=False,
        t5_cpu=False,
        infinitetalk_dir=INFINITETALK_DIR
    )
    
    # Enable VRAM management for 40GB GPU
    models.pipeline.vram_management = True
    models.pipeline.enable_vram_management(num_persistent_param_in_dit=0)
    
    # Load wav2vec audio encoder on GPU
    logger.info(f"Loading Wav2Vec2 from {WAV2VEC_DIR}")
    models.audio_encoder = Wav2Vec2Model.from_pretrained(
        WAV2VEC_DIR, local_files_only=True
    ).to(device)
    models.audio_encoder.feature_extractor._freeze_parameters()
    models.audio_encoder.eval()
    
    models.wav2vec_feature_extractor = Wav2Vec2FeatureExtractor.from_pretrained(
        WAV2VEC_DIR, local_files_only=True
    )
    
    logger.info("All models loaded successfully!")

def cleanup_models():
    """Cleanup models from GPU"""
    logger.info("Cleaning up models...")
    if models.pipeline is not None:
        del models.pipeline
    if models.audio_encoder is not None:
        del models.audio_encoder
    models.pipeline = None
    models.audio_encoder = None
    torch.cuda.empty_cache()

# ============================================================================
# FastAPI App
# ============================================================================

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Lifespan context manager for model loading/cleanup"""
    load_models()
    yield
    cleanup_models()

app = FastAPI(
    title="InfiniteTalk API",
    description="Audio-driven talking video generation API",
    version="1.0.0",
    lifespan=lifespan
)

@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint"""
    gpu_available = torch.cuda.is_available()
    gpu_name = None
    gpu_memory_gb = None
    
    if gpu_available:
        gpu_name = torch.cuda.get_device_name(0)
        gpu_memory_gb = round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2)
    
    return HealthResponse(
        status="healthy",
        gpu_available=gpu_available,
        gpu_name=gpu_name,
        gpu_memory_gb=gpu_memory_gb,
        models_loaded=models.pipeline is not None
    )

@app.post("/generate", response_model=GenerateResponse)
async def generate_video(request: GenerateRequest):
    """Generate talking video from text input"""
    
    if models.pipeline is None:
        raise HTTPException(status_code=503, detail="Models not loaded")
    
    start_time = datetime.now()
    generation_id = str(uuid.uuid4())[:8]
    
    try:
        # 1. Fetch audio from TTS server
        logger.info(f"[{generation_id}] Fetching TTS audio for text: {request.text[:50]}...")
        audio_array = await fetch_tts_audio(
            text=request.text,
            source_aud=request.source_aud,
            speed=request.tts_speed
        )
        
        # 2. Save audio temporarily
        temp_dir = tempfile.mkdtemp(prefix=f"infinitetalk_{generation_id}_")
        audio_path = os.path.join(temp_dir, "tts_audio.wav")
        sf.write(audio_path, audio_array, 16000)
        logger.info(f"[{generation_id}] Audio saved: {len(audio_array)/16000:.2f}s")
        
        # 3. Extract audio embedding
        logger.info(f"[{generation_id}] Extracting audio embedding...")
        audio_embedding = get_audio_embedding(
            audio_array,
            models.wav2vec_feature_extractor,
            models.audio_encoder,
            sr=16000,
            device=models.device
        )
        
        # Save embedding
        emb_path = os.path.join(temp_dir, "audio_emb.pt")
        torch.save(audio_embedding, emb_path)
        
        # 4. Prepare input for generation
        input_clip = {
            "prompt": request.prompt,
            "cond_video": DEFAULT_IMAGE_PATH,
            "cond_audio": {"person1": emb_path},
            "video_audio": audio_path
        }
        
        # 5. Determine sample shift based on resolution
        if request.size == 'infinitetalk-480':
            sample_shift = 7
        elif request.size == 'infinitetalk-720':
            sample_shift = 11
        else:
            sample_shift = 7
        
        # 6. Set seed
        seed = request.seed if request.seed >= 0 else torch.randint(0, 99999999, (1,)).item()
        
        # 7. Generate video
        logger.info(f"[{generation_id}] Starting video generation...")
        video = models.pipeline.generate_infinitetalk(
            input_clip,
            size_buckget=request.size,
            motion_frame=request.motion_frame,
            frame_num=81,
            shift=sample_shift,
            sampling_steps=request.sample_steps,
            text_guide_scale=request.text_guide_scale,
            audio_guide_scale=request.audio_guide_scale,
            seed=seed,
            offload_model=True,
            max_frames_num=request.max_frame_num,
            color_correction_strength=1.0,
        )
        
        # 8. Save output video
        output_filename = f"infinitetalk_{generation_id}"
        output_path = os.path.join(OUTPUT_DIR, output_filename)
        save_video_ffmpeg(video, output_path, [audio_path], high_quality_save=False)
        
        final_path = f"{output_path}.mp4"
        
        duration = (datetime.now() - start_time).total_seconds()
        logger.info(f"[{generation_id}] Generation complete in {duration:.2f}s: {final_path}")
        
        return GenerateResponse(
            video_path=final_path,
            message=f"Video generated successfully in {duration:.2f}s",
            duration_seconds=duration
        )
        
    except httpx.HTTPError as e:
        logger.error(f"[{generation_id}] TTS server error: {e}")
        raise HTTPException(status_code=502, detail=f"TTS server error: {str(e)}")
    except Exception as e:
        logger.error(f"[{generation_id}] Generation failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/video/{filename}")
async def get_video(filename: str):
    """Retrieve generated video file"""
    filepath = os.path.join(OUTPUT_DIR, filename)
    if not os.path.exists(filepath):
        raise HTTPException(status_code=404, detail="Video not found")
    return FileResponse(filepath, media_type="video/mp4")

# ============================================================================
# Main Entry Point
# ============================================================================

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8000,
        reload=False,
        workers=1  # Single worker for GPU model
    )
