import os
import re
import sys
import time
import uuid
import json
import shutil
import zipfile
import tempfile
import traceback
import subprocess
from pathlib import Path
from typing import Optional, List, Dict, Any

import numpy as np
import soundfile as sf
from PIL import Image
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from openai import OpenAI

# Ensure LAM root is in sys.path and CWD
LAM_ROOT = os.environ.get("LAM_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "../LAM")))
WEBAPP_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(WEBAPP_DIR, "data")
BLENDER_PATH = os.environ.get("BLENDER_PATH", "blender")
SENSEVOICE_DIR = os.environ.get("SENSEVOICE_DIR", os.path.abspath(os.path.join(os.path.dirname(__file__), "../models/SenseVoiceSmall")))
F5_CKPT = os.environ.get("F5_CKPT", os.path.abspath(os.path.join(os.path.dirname(__file__), "../models/F5-TTS/F5TTS_v1_Base/model_1250000.safetensors")))
F5_VOCAB = os.environ.get("F5_VOCAB", os.path.abspath(os.path.join(os.path.dirname(__file__), "../models/F5-TTS/F5TTS_v1_Base/vocab.txt")))

os.makedirs(DATA_DIR, exist_ok=True)
os.chdir(LAM_ROOT)
if LAM_ROOT not in sys.path:
    sys.path.insert(0, LAM_ROOT)

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("NUMBA_THREADING_LAYER", "omp")

DEEPSEEK_API_KEY = os.environ.get("DEEPSEEK_API_KEY", "")
llm_client = OpenAI(api_key=DEEPSEEK_API_KEY, base_url="https://api.deepseek.com")

app = FastAPI(title="3D Avatar Companion Demo")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)
app.mount("/data", StaticFiles(directory=DATA_DIR), name="data")

# Global state
STATE: Dict[str, Any] = {
    "lam_ready": False,
    "asr_ready": False,
    "tts_ready": False,
    "lam_error": None,
    "asr_error": None,
    "tts_error": None,
    "lam_model": None,
    "flametracking": None,
    "lam_cfg": None,
    "asr_model": None,
    "f5_model": None,
    "ref_audio_path": None,
    "ref_text": None,
    "current_avatar_zip": None,
    "history": [],
}


def load_lam():
    try:
        import torch
        from omegaconf import OmegaConf
        from safetensors.torch import load_file
        from lam.models import ModelLAM
        from tools.flame_tracking_single_image import FlameTrackingSingleImage

        cfg_path = os.path.join(LAM_ROOT, "configs/inference/lam-20k-8gpu.yaml")
        model_dir = os.path.join(LAM_ROOT, "model_zoo/lam_models/releases/lam/lam-20k/step_045500")
        cfg = OmegaConf.load(cfg_path)
        cfg.model_name = model_dir
        cfg.blender_path = BLENDER_PATH
        if "source_size" not in cfg:
            cfg.source_size = 518
        if "render_size" not in cfg:
            cfg.render_size = 518

        model = ModelLAM(**cfg.model)
        resume = os.path.join(model_dir, "model.safetensors")
        print(f"[LAM] Loading weights from {resume}...")
        ckpt = load_file(resume, device="cpu")
        sd = model.state_dict()
        for k, v in ckpt.items():
            if k in sd and sd[k].shape == v.shape:
                sd[k].copy_(v)
        model.to("cuda:0").eval()

        flametracking = FlameTrackingSingleImage(
            output_dir=os.path.join(LAM_ROOT, "output/tracking"),
            alignment_model_path=os.path.join(LAM_ROOT, "model_zoo/flame_tracking_models/68_keypoints_model.pkl"),
            vgghead_model_path=os.path.join(LAM_ROOT, "model_zoo/flame_tracking_models/vgghead/vgg_heads_l.trcd"),
            human_matting_path=os.path.join(LAM_ROOT, "model_zoo/flame_tracking_models/matting/stylematte_synth.pt"),
            facebox_model_path=os.path.join(LAM_ROOT, "model_zoo/flame_tracking_models/FaceBoxesV2.pth"),
            detect_iris_landmarks=False,
        )
        STATE["lam_model"] = model
        STATE["flametracking"] = flametracking
        STATE["lam_cfg"] = cfg
        STATE["lam_ready"] = True
        print("[LAM] Ready on cuda:0!")
    except Exception as e:
        STATE["lam_error"] = str(e)
        traceback.print_exc()


def load_asr():
    try:
        from funasr import AutoModel
        device = "cuda:1" if _gpu_count() > 1 else "cuda:0"
        print(f"[ASR] Loading SenseVoiceSmall on {device}...")
        asr = AutoModel(
            model=SENSEVOICE_DIR,
            trust_remote_code=False,
            device=device,
            disable_update=True,
        )
        STATE["asr_model"] = asr
        STATE["asr_ready"] = True
        print(f"[ASR] Ready on {device}!")
    except Exception as e:
        STATE["asr_error"] = str(e)
        traceback.print_exc()


def load_tts():
    try:
        from f5_tts.api import F5TTS
        device = "cuda:1" if _gpu_count() > 1 else "cuda:0"
        print(f"[TTS] Loading F5-TTS on {device}...")
        f5 = F5TTS(
            model="F5TTS_v1_Base",
            ckpt_file=F5_CKPT,
            vocab_file=F5_VOCAB,
            device=device,
        )
        STATE["f5_model"] = f5
        STATE["tts_ready"] = True
        print(f"[TTS] Ready on {device}!")
    except Exception as e:
        STATE["tts_error"] = str(e)
        traceback.print_exc()


def _gpu_count() -> int:
    try:
        import torch
        return torch.cuda.device_count()
    except Exception:
        return 0


@app.on_event("startup")
def startup_event():
    # Restore latest saved avatar & voice if present
    zips = sorted(Path(DATA_DIR).glob("avatar_*.zip"), key=lambda p: p.stat().st_mtime, reverse=True)
    if zips:
        STATE["current_avatar_zip"] = f"/data/{zips[0].name}"
    ref_wav = os.path.join(DATA_DIR, "ref_voice.wav")
    ref_txt = os.path.join(DATA_DIR, "ref_text.txt")
    if os.path.exists(ref_wav):
        STATE["ref_audio_path"] = ref_wav
    if os.path.exists(ref_txt):
        with open(ref_txt, "r", encoding="utf-8") as f:
            STATE["ref_text"] = f.read().strip()
    load_lam()
    load_asr()
    load_tts()
    if STATE["ref_audio_path"] and not STATE["ref_text"] and STATE["asr_ready"]:
        try:
            STATE["ref_text"] = transcribe_audio(STATE["ref_audio_path"])
            with open(ref_txt, "w", encoding="utf-8") as f:
                f.write(STATE["ref_text"])
            print(f"[Voice] Auto-restored ref_text: {STATE['ref_text']}")
        except Exception as e:
            print(f"[Voice] Auto-transcribe ref_voice failed: {e}")


def convert_to_wav(in_path: str, out_path: str, sr: int = 24000):
    cmd = [
        "ffmpeg", "-y", "-i", in_path,
        "-ac", "1", "-ar", str(sr), "-f", "wav", out_path
    ]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg failed: {proc.stderr.decode('utf-8', errors='ignore')[-300:]}")


def transcribe_audio(wav_path: str) -> str:
    if not STATE["asr_ready"]:
        raise RuntimeError(f"ASR not ready: {STATE['asr_error']}")
    res = STATE["asr_model"].generate(
        input=wav_path,
        cache={},
        language="auto",
        use_itn=True,
    )
    if not res:
        return ""
    raw = res[0].get("text", "")
    # Strip SenseVoice tags like <|zh|><|NEUTRAL|><|Speech|><|woitn|>
    cleaned = re.sub(r"<\|[^|]+\|>", "", raw).strip()
    return cleaned


def audio_to_arkit_frames(wav_path: str, fps: int = 30) -> List[Dict[str, float]]:
    """
    Generate smooth, audio-synchronized 52-blendshape ARKit expression frames
    from the synthesized speech waveform (low-latency, zero extra GPU overhead).
    """
    data, sr = sf.read(wav_path, dtype="float32")
    if data.ndim > 1:
        data = data.mean(axis=1)
    total_dur = len(data) / float(sr)
    num_frames = max(1, int(np.ceil(total_dur * fps)))
    hop = max(1, int(sr / fps))

    # Compute per-frame RMS energy and spectral centroid-like ratios
    rms_list = []
    low_list = []
    high_list = []
    for i in range(num_frames):
        start = i * hop
        end = min(len(data), start + hop * 2)
        seg = data[start:end]
        if len(seg) < 16:
            rms_list.append(0.0)
            low_list.append(0.0)
            high_list.append(0.0)
            continue
        rms = float(np.sqrt(np.mean(seg * seg)))
        spec = np.abs(np.fft.rfft(seg * np.hanning(len(seg))))
        freqs = np.fft.rfftfreq(len(seg), d=1.0 / sr)
        total_spec = float(np.sum(spec) + 1e-6)
        low_e = float(np.sum(spec[(freqs >= 150) & (freqs < 900)])) / total_spec
        high_e = float(np.sum(spec[(freqs >= 1500) & (freqs < 5000)])) / total_spec
        rms_list.append(rms)
        low_list.append(low_e)
        high_list.append(high_e)

    rms_arr = np.array(rms_list, dtype=np.float32)
    p95 = float(np.percentile(rms_arr, 95)) if len(rms_arr) > 0 else 0.1
    scale = max(p95, 0.03)
    norm_rms = np.clip(rms_arr / scale, 0.0, 1.0)

    # Smooth with a 3-tap filter
    kernel = np.array([0.25, 0.5, 0.25], dtype=np.float32)
    smooth_rms = np.convolve(norm_rms, kernel, mode="same")

    frames = []
    for i in range(num_frames):
        t = i / float(fps)
        e = float(smooth_rms[i])
        low_e = float(low_list[i])
        high_e = float(high_list[i])

        # Natural blink every ~3.4 seconds
        blink_cycle = t % 3.4
        blink = 0.0
        if 3.18 <= blink_cycle <= 3.36:
            blink = float(np.sin((blink_cycle - 3.18) / 0.18 * np.pi))

        jaw = float(np.clip(e * 0.68, 0.0, 0.75))
        funnel = float(np.clip(e * low_e * 0.65, 0.0, 0.45))
        pucker = float(np.clip(e * max(0.0, low_e - 0.35) * 0.6, 0.0, 0.35))
        stretch = float(np.clip(e * high_e * 0.5, 0.0, 0.35))
        smile = float(np.clip(0.14 + 0.12 * e, 0.0, 0.35))
        brow_up = float(np.clip(0.06 + 0.18 * e * np.sin(t * 2.1) ** 2, 0.0, 0.28))

        frames.append({
            "jawOpen": round(jaw, 4),
            "mouthFunnel": round(funnel, 4),
            "mouthPucker": round(pucker, 4),
            "mouthStretchLeft": round(stretch, 4),
            "mouthStretchRight": round(stretch, 4),
            "mouthSmileLeft": round(smile, 4),
            "mouthSmileRight": round(smile, 4),
            "mouthClose": round(max(0.0, 0.12 - e * 0.2), 4),
            "mouthUpperUpLeft": round(jaw * 0.25, 4),
            "mouthUpperUpRight": round(jaw * 0.25, 4),
            "mouthLowerDownLeft": round(jaw * 0.3, 4),
            "mouthLowerDownRight": round(jaw * 0.3, 4),
            "eyeBlinkLeft": round(blink, 4),
            "eyeBlinkRight": round(blink, 4),
            "browInnerUp": round(brow_up, 4),
            "cheekSquintLeft": round(smile * 0.35, 4),
            "cheekSquintRight": round(smile * 0.35, 4),
        })
    return frames


@app.get("/", response_class=HTMLResponse)
def index():
    html_path = os.path.join(WEBAPP_DIR, "index.html")
    with open(html_path, "r", encoding="utf-8") as f:
        return f.read()


@app.get("/api/status")
def get_status():
    return {
        "lam_ready": STATE["lam_ready"],
        "asr_ready": STATE["asr_ready"],
        "tts_ready": STATE["tts_ready"],
        "lam_error": STATE["lam_error"],
        "asr_error": STATE["asr_error"],
        "tts_error": STATE["tts_error"],
        "voice_enrolled": STATE["ref_audio_path"] is not None,
        "ref_text": STATE["ref_text"],
        "current_avatar_zip": STATE["current_avatar_zip"],
    }


@app.post("/api/generate_avatar")
async def generate_avatar(photo: UploadFile = File(...)):
    if not STATE["lam_ready"]:
        raise HTTPException(status_code=503, detail=f"LAM model not ready: {STATE['lam_error']}")

    t0 = time.time()
    avatar_id = uuid.uuid4().hex[:8]
    work_dir = tempfile.mkdtemp(prefix=f"lam_{avatar_id}_")
    try:
        import torch
        from lam.runners.infer.head_utils import prepare_motion_seqs, preprocess_image
        from tools.generateARKITGLBWithBlender import generate_glb

        raw_path = os.path.join(work_dir, "raw.png")
        content = await photo.read()
        tmp_in = os.path.join(work_dir, "upload_raw")
        with open(tmp_in, "wb") as f:
            f.write(content)
        with Image.open(tmp_in).convert("RGB") as img:
            # Cap extreme resolutions for faster tracking
            max_side = 1024
            if max(img.size) > max_side:
                img.thumbnail((max_side, max_side), Image.LANCZOS)
            img.save(raw_path)

        flametracking = STATE["flametracking"]
        lam = STATE["lam_model"]
        cfg = STATE["lam_cfg"]

        rc = flametracking.preprocess(raw_path)
        if rc != 0:
            raise RuntimeError("人脸检测/抠图失败，请上传清晰、正面、无严重遮挡的人脸照片。")
        rc = flametracking.optimize()
        if rc != 0:
            raise RuntimeError("人脸 3D 关键点拟合失败，请换一张正面照片重试。")
        rc, output_dir = flametracking.export()
        if rc != 0:
            raise RuntimeError("FLAME 参数导出失败。")

        image_path = os.path.join(output_dir, "images/00000_00.png")
        mask_path = os.path.join(output_dir, "fg_masks/00000_00.png")

        image, _, _, shape_param = preprocess_image(
            image_path,
            mask_path=mask_path,
            intr=None,
            pad_ratio=0,
            bg_color=1.0,
            max_tgt_size=None,
            aspect_standard=1.0,
            enlarge_ratio=[1.0, 1.0],
            render_tgt_size=cfg.source_size,
            multiply=14,
            need_mask=True,
            get_shape_param=True,
        )

        # Save preview portrait
        preview_filename = f"avatar_{avatar_id}_preview.png"
        preview_path = os.path.join(DATA_DIR, preview_filename)
        vis_ref = (image[0].permute(1, 2, 0).cpu().detach().numpy() * 255).astype(np.uint8)
        Image.fromarray(vis_ref).save(preview_path)

        # Pick any sample motion dir and slice to just 1 frame so inference is blazingly fast
        sample_motion_root = os.path.join(LAM_ROOT, "assets/sample_motion/export")
        motion_dirs = [
            d for d in sorted(os.listdir(sample_motion_root))
            if os.path.isdir(os.path.join(sample_motion_root, d)) and not d.startswith(".")
        ]
        motion_seqs_dir = os.path.join(sample_motion_root, motion_dirs[0], "flame_param")

        motion_seq = prepare_motion_seqs(
            motion_seqs_dir,
            None,
            save_root=work_dir,
            fps=30,
            bg_color=1.0,
            aspect_standard=1.0,
            enlarge_ratio=[1.0, 1.0],
            render_image_res=cfg.render_size,
            multiply=16,
            need_mask=False,
            vis_motion=False,
            shape_param=shape_param,
            test_sample=False,
            cross_id=False,
            src_driven=[avatar_id, motion_dirs[0]],
        )

        # Slice to 1 frame only to obtain canonical 3DGS in ~1 second
        c2ws = motion_seq["render_c2ws"][:, :1].to("cuda:0")
        intrs = motion_seq["render_intrs"][:, :1].to("cuda:0")
        bg_colors = motion_seq["render_bg_colors"][:, :1].to("cuda:0")
        flame_params = {}
        for k, v in motion_seq["flame_params"].items():
            if torch.is_tensor(v) and v.ndim >= 2 and v.shape[1] > 1 and k != "betas":
                flame_params[k] = v[:, :1].to("cuda:0")
            elif torch.is_tensor(v):
                flame_params[k] = v.to("cuda:0")
            else:
                flame_params[k] = v
        flame_params["betas"] = shape_param.unsqueeze(0).to("cuda:0")

        with torch.no_grad():
            res = lam.infer_single_view(
                image.unsqueeze(0).to("cuda:0", torch.float32),
                None,
                None,
                render_c2ws=c2ws,
                render_intrs=intrs,
                render_bg_colors=bg_colors,
                flame_params=flame_params,
            )

        # Export OpenAvatarChat / LAM_WebRender compatible zip
        oac_dir = os.path.join(work_dir, f"avatar_{avatar_id}")
        os.makedirs(oac_dir, exist_ok=True)
        saved_head_path = lam.renderer.flame_model.save_shaped_mesh(
            shape_param.unsqueeze(0).to("cuda:0"), fd=oac_dir
        )
        res["cano_gs_lst"][0].save_ply(
            os.path.join(oac_dir, "offset.ply"), rgb2sh=False, offset2xyz=True
        )
        generate_glb(
            input_mesh=Path(saved_head_path),
            template_fbx=Path(os.path.join(LAM_ROOT, "assets/sample_oac/template_file.fbx")),
            output_glb=Path(os.path.join(oac_dir, "skin.glb")),
            blender_exec=Path(BLENDER_PATH),
        )
        shutil.copy(
            src=os.path.join(LAM_ROOT, "assets/sample_oac/animation.glb"),
            dst=os.path.join(oac_dir, "animation.glb"),
        )
        if os.path.exists(saved_head_path):
            os.remove(saved_head_path)

        zip_filename = f"avatar_{avatar_id}.zip"
        zip_path = os.path.join(DATA_DIR, zip_filename)
        with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_STORED) as zf:
            # Explicit directory entry required by gaussian-splat-renderer-for-lam (JSZip file.dir check)
            zf.writestr(f"avatar_{avatar_id}/", "")
            for fname in os.listdir(oac_dir):
                fpath = os.path.join(oac_dir, fname)
                if os.path.isfile(fpath):
                    zf.write(fpath, arcname=os.path.join(f"avatar_{avatar_id}", fname))

        STATE["current_avatar_zip"] = f"/data/{zip_filename}"
        elapsed = round(time.time() - t0, 2)
        return {
            "ok": True,
            "avatar_id": avatar_id,
            "zip_url": f"/data/{zip_filename}",
            "preview_url": f"/data/{preview_filename}",
            "elapsed_sec": elapsed,
        }
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)


@app.post("/api/set_voice")
async def set_voice(
    audio: UploadFile = File(...),
    ref_text: Optional[str] = Form(default=None),
):
    work_dir = tempfile.mkdtemp(prefix="voice_enroll_")
    try:
        raw_in = os.path.join(work_dir, "raw_voice.webm")
        with open(raw_in, "wb") as f:
            f.write(await audio.read())

        ref_wav = os.path.join(DATA_DIR, "ref_voice.wav")
        convert_to_wav(raw_in, ref_wav, sr=24000)

        info = sf.info(ref_wav)
        if info.duration < 1.0:
            raise HTTPException(status_code=400, detail="录音时间太短，请至少说 3~10 秒。")

        transcript = (ref_text or "").strip()
        if not transcript:
            wav_16k = os.path.join(work_dir, "ref_16k.wav")
            convert_to_wav(ref_wav, wav_16k, sr=16000)
            transcript = transcribe_audio(wav_16k)

        STATE["ref_audio_path"] = ref_wav
        STATE["ref_text"] = transcript
        with open(os.path.join(DATA_DIR, "ref_text.txt"), "w", encoding="utf-8") as f:
            f.write(transcript)
        return {
            "ok": True,
            "ref_text": transcript,
            "duration_sec": round(info.duration, 2),
            "audio_url": f"/data/ref_voice.wav?t={int(time.time())}",
        }
    except HTTPException:
        raise
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)


@app.post("/api/reset_chat")
def reset_chat():
    STATE["history"] = []
    return {"ok": True}


@app.post("/api/chat")
async def chat(
    audio: Optional[UploadFile] = File(default=None),
    text: Optional[str] = Form(default=None),
    persona: str = Form(
        default="你是用户的亲人兼温暖陪伴者。请用亲切、自然、口语化的中文聊天，每次回复控制在1到3句话以内，不要使用表情符号或Markdown格式。"
    ),
):
    t_start = time.time()
    work_dir = tempfile.mkdtemp(prefix="chat_")
    try:
        user_text = (text or "").strip()
        t_asr = 0.0
        if audio is not None:
            t0 = time.time()
            raw_in = os.path.join(work_dir, "user_input.webm")
            with open(raw_in, "wb") as f:
                f.write(await audio.read())
            wav_16k = os.path.join(work_dir, "user_16k.wav")
            convert_to_wav(raw_in, wav_16k, sr=16000)
            user_text = transcribe_audio(wav_16k)
            t_asr = round(time.time() - t0, 2)

        if not user_text:
            raise HTTPException(status_code=400, detail="没有识别到语音内容，请再说一次。")

        # Call DeepSeek LLM
        t0 = time.time()
        messages = [{"role": "system", "content": persona}]
        messages.extend(STATE["history"][-10:])
        messages.append({"role": "user", "content": user_text})

        resp = llm_client.chat.completions.create(
            model="deepseek-chat",
            messages=messages,
            max_tokens=160,
            temperature=0.75,
        )
        reply_text = resp.choices[0].message.content.strip()
        # Strip markdown artifacts for cleaner TTS
        reply_clean = re.sub(r"[*#`_~]", "", reply_text).strip()
        STATE["history"].append({"role": "user", "content": user_text})
        STATE["history"].append({"role": "assistant", "content": reply_clean})
        t_llm = round(time.time() - t0, 2)

        # Voice cloning synthesis via F5-TTS
        t0 = time.time()
        reply_id = uuid.uuid4().hex[:8]
        reply_wav_name = f"reply_{reply_id}.wav"
        reply_wav_path = os.path.join(DATA_DIR, reply_wav_name)

        if not STATE["tts_ready"]:
            raise RuntimeError(f"TTS not ready: {STATE['tts_error']}")
        if not STATE["ref_audio_path"] or not os.path.exists(STATE["ref_audio_path"]):
            raise HTTPException(
                status_code=400,
                detail="请先在左侧“第二步”录一段 3~10 秒的声音样本，才能用你的声音回复哦！",
            )

        # Ensure ref_text is always non-empty so F5-TTS never tries to download Whisper
        if not STATE["ref_text"]:
            STATE["ref_text"] = transcribe_audio(STATE["ref_audio_path"]) or "你好，很高兴见到你。"

        STATE["f5_model"].infer(
            ref_file=STATE["ref_audio_path"],
            ref_text=STATE["ref_text"],
            gen_text=reply_clean,
            file_wave=reply_wav_path,
            nfe_step=24,
            speed=1.0,
        )
        t_tts = round(time.time() - t0, 2)

        # Generate 30 FPS ARKit blendshapes synced to audio
        fps = 30
        frames = audio_to_arkit_frames(reply_wav_path, fps=fps)

        return {
            "ok": True,
            "user_text": user_text,
            "reply_text": reply_clean,
            "audio_url": f"/data/{reply_wav_name}",
            "fps": fps,
            "frames": frames,
            "timings": {
                "asr": t_asr,
                "llm": t_llm,
                "tts": t_tts,
                "total": round(time.time() - t_start, 2),
            },
        }
    except HTTPException:
        raise
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
