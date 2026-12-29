#!/usr/bin/env python3
"""
process_images.py — 批量生成风光照片文件名 & 中文描述
=================================================

升级亮点（v3.7 | 2025-08-06）
--------------------
1. **批量处理优化**：新增 `GeminiBatchProcessor` 类，处理 >10 张图片时启动一次交互式 CLI 会话，避免每张图片都重新登录验证。
2. **Gemini CLI 登录修复**：调用 Gemini CLI 时暂时屏蔽 `GOOGLE_APPLICATION_CREDENTIALS` 环境变量，避免反复弹出浏览器登录窗口（修复 upstream bug）。
3. **Gemini CLI 优化**：使用非交互模式 `gemini -p` 替代 `--attach`，在提示中直接引用 `@/path/to/file.jpg`，与官方 CLI 最佳实践一致。
4. **错误收敛**：区分 Vision API 无结果 vs. 网络/权限/配额错误；遇到 4xx/5xx 直接标记失败，不再调用 Gemini，避免浪费额度。
5. **指数退避重试**：Vision 与 Gemini 调用各自最多重试 3 次（基于 *tenacity*）。
6. **日志统一**：用 `logging` 替换裸 `print`，可定向到文件；Gemini CLI 的 `stderr` 完整记录。
7. **进度条**：加入 `tqdm.asyncio`，千张批处理也有实时 ETA。
8. **并发 & 限速**：默认并发 = `min(12, rpm)`；文档中明确「并发受 rpm 全局限流」。
9. **失败可读性**：Excel caption 增加 `[Vision]` / `[Gemini]` 前缀与错误详情。
10. **自定义预览**：`--preview-lines N` 控 dry‑run 输出行数（默认 3）。

目录与参数
----------
- **输入**：脚本同级 `Pics ready/`，可用位置参数 *dir* 覆盖。
- **输出图片**：`Processed/`；`--copy-to DIR` 或 `--inplace` 覆盖（两者互斥）。
- **文档/Excel**：`Docs/`；`--docs DIR` 覆盖。
- 速率限制：`--rpm` (req/min) + `--max-concurrent` (并发)；并发过高会排队，而不会突破 `rpm` 限流。

依赖安装
--------
    pip install google-cloud-vision pandas openpyxl aiolimiter tenacity tqdm python-dotenv

环境 & 认证
-----------
- 设环境变量 `GOOGLE_APPLICATION_CREDENTIALS` 指向 Vision 服务账号 JSON。
- 终端执行一次 `gemini login` 完成授权。

示例
----
Dry‑run：
    python process_images.py --dry-run --preview-lines 5
正式：
    python process_images.py "./input" --labels-on-miss --rpm 40 --copy-to "./output"
"""
from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import re
import shutil
import sys
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import pandas as pd
from aiolimiter import AsyncLimiter
from dotenv import load_dotenv
from google.api_core.exceptions import GoogleAPIError
from google.cloud import vision
from tenacity import retry, stop_after_attempt, wait_exponential
from tqdm.asyncio import tqdm_asyncio

# ---------- 日志 ----------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("process_images")

# ---------- 全局配置 ----------
IMG_EXTS = (".jpg", ".jpeg", ".png", ".webp")
SAFE_TITLE_RE = re.compile(r"[^\w-]", re.UNICODE)

SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_INPUT = SCRIPT_DIR / "Pics ready"
DEFAULT_OUTPUT = SCRIPT_DIR / "Processed"
DEFAULT_DOCS = SCRIPT_DIR / "Docs"

load_dotenv()

# ---------- 数据结构 ----------
@dataclass
class VisionResult:
    landmark: Optional[str]
    lm_conf: float
    labels: List[str]
    error_code: Optional[int] = None  # 非 None 时表示 API 失败

# ---------- 工具函数 ----------

def safe_title(raw: str, fallback_prefix: str = "unknown") -> str:
    raw = raw.strip()
    raw = SAFE_TITLE_RE.sub("", raw)[:50]
    return raw or f"{fallback_prefix}_{uuid.uuid4().hex[:8]}"


def unique_path(dir_: Path, title: str, suffix: str) -> Path:
    candidate = dir_ / f"{title}{suffix}"
    idx = 1
    while candidate.exists():
        candidate = dir_ / f"{title}_{idx}{suffix}"
        idx += 1
    return candidate

# ---------- Vision ----------
_client: Optional[vision.ImageAnnotatorClient] = None

def get_vision_client() -> vision.ImageAnnotatorClient:
    global _client
    if _client is None:
        _client = vision.ImageAnnotatorClient()
    return _client

@retry(wait=wait_exponential(multiplier=1, min=2, max=10), stop=stop_after_attempt(3), reraise=True)
def _vision_call(image: vision.Image, feature: str):
    client = get_vision_client()
    if feature == "landmark":
        return client.landmark_detection(image=image)
    if feature == "label":
        return client.label_detection(image=image)
    raise ValueError("unsupported feature")

def vision_analyze_sync(img_path: Path, conf_threshold: float, labels_on_miss: bool) -> VisionResult:
    try:
        with img_path.open("rb") as f:
            content = f.read()
        image = vision.Image(content=content)

        # Landmark
        lm_resp = _vision_call(image, "landmark")
        lm_anns = lm_resp.landmark_annotations or []
        landmark = lm_anns[0].description if lm_anns else None
        lm_conf = float(lm_anns[0].score) if lm_anns else 0.0
        if lm_conf < conf_threshold:
            landmark = None

        # Labels
        labels: List[str] = []
        if (landmark is None) and labels_on_miss:
            lb_resp = _vision_call(image, "label")
            labels = [a.description for a in lb_resp.label_annotations[:3]]

        return VisionResult(landmark=landmark, lm_conf=lm_conf, labels=labels)

    except GoogleAPIError as e:
        log.error("Vision API error %s on %s", e.code or e.status_code, img_path.name)
        return VisionResult(landmark=None, lm_conf=0.0, labels=[], error_code=int(getattr(e, "code", 500)))

# ---------- Gemini CLI Batch Processor ----------
class GeminiBatchProcessor:
    def __init__(self, cmd: str, img_dir: Path):
        self.cmd = cmd
        self.img_dir = img_dir
        self.proc = None
        
    async def __aenter__(self):
        # 创建不包含 GOOGLE_APPLICATION_CREDENTIALS 的环境变量
        env = os.environ.copy()
        env.pop("GOOGLE_APPLICATION_CREDENTIALS", None)
        
        # 启动一次交互式 CLI 会话，保持 stdin/stdout 连接
        self.proc = await asyncio.create_subprocess_exec(
            self.cmd, "-i",
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            env=env,
            cwd=self.img_dir
        )
        return self
    
    async def __aexit__(self, exc_type, exc_val, exc_tb):
        if self.proc and self.proc.returncode is None:
            self.proc.stdin.close()
            await self.proc.wait()
    
    async def process_image(self, img_path: Path, context: str) -> Tuple[str, str]:
        if not self.proc or self.proc.returncode is not None:
            raise RuntimeError("Gemini CLI process not available")
        
        # 构建提示，使用相对路径（在 CLI 工作目录下）
        rel_path = img_path.relative_to(self.img_dir)
        prompt = (
            f'{context}\n@"{rel_path}"\n'
            "请严格只输出一个 JSON 对象，不要任何额外文字或 Markdown。\n"
            "字段：title（英文/拼音文件名，无空格后缀，仅英数_和-），caption（≥50字中文）。"
        )
        
        # 发送提示到 CLI
        self.proc.stdin.write(prompt.encode('utf-8') + b'\n')
        await self.proc.stdin.drain()
        
        # 读取响应
        stdout_line = await self.proc.stdout.readline()
        if not stdout_line:
            # 检查错误
            stderr_line = await self.proc.stderr.readline()
            err_msg = stderr_line.decode(errors="ignore").strip() if stderr_line else "No response"
            log.error("Gemini CLI failed (%s): %s", img_path.name, err_msg)
            raise RuntimeError(err_msg)
        
        text = stdout_line.decode("utf-8", errors="ignore").strip()
        try:
            payload = json.loads(text)
        except Exception:
            m = re.search(r"\{[\s\S]*?\}", text)
            payload = json.loads(m.group(0)) if m else {}
        
        title = safe_title(str(payload.get("title", "")))
        caption = str(payload.get("caption", "")).strip()
        if not caption:
            raise ValueError("caption 为空")
        return title, caption

@retry(wait=wait_exponential(multiplier=1, min=2, max=10), stop=stop_after_attempt(3), reraise=True)
async def run_gemini_cli(img_path: Path, context: str, limiter: AsyncLimiter, cmd: str = "gemini") -> Tuple[str, str]:
    # 回退到原来的单次调用模式
    abs_path = img_path.resolve()
    prompt = (
        f'{context}\n@"{abs_path}"\n'
        "请严格只输出一个 JSON 对象，不要任何额外文字或 Markdown。\n"
        "字段：title（英文/拼音文件名，无空格后缀，仅英数_和-），caption（≥50字中文）。"
    )
    async with limiter:
        env = os.environ.copy()
        env.pop("GOOGLE_APPLICATION_CREDENTIALS", None)
        
        proc = await asyncio.create_subprocess_exec(
            cmd, "-p", prompt,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            env=env,
            cwd=img_path.parent
        )
        stdout, stderr = await proc.communicate()
    if proc.returncode != 0:
        err_msg = stderr.decode(errors="ignore").strip()
        log.error("Gemini CLI failed (%s): %s", img_path.name, err_msg)
        raise RuntimeError(err_msg)

    text = stdout.decode("utf-8", errors="ignore").strip()
    try:
        payload = json.loads(text)
    except Exception:
        m = re.search(r"\{[\s\S]*?\}", text)
        payload = json.loads(m.group(0)) if m else {}
    title = safe_title(str(payload.get("title", "")))
    caption = str(payload.get("caption", "")).strip()
    if not caption:
        raise ValueError("caption 为空")
    return title, caption

# ---------- 单张处理 ----------
async def process_one(path: Path, limiter: AsyncLimiter, cfg, batch_processor=None):
    orig_name = path.name
    suffix = path.suffix.lower()

    vr = await asyncio.to_thread(vision_analyze_sync, path, cfg.conf_threshold, cfg.labels_on_miss)
    if vr.error_code is not None:
        return {"name": orig_name, "title": "—", "caption": f"[Vision] error {vr.error_code}"}

    context = f"照片地点：{vr.landmark}" if vr.landmark else ("照片内容：" + "、".join(vr.labels) if vr.labels else "照片内容：未知场景")
    try:
        if batch_processor:
            title, caption = await batch_processor.process_image(path, context)
        else:
            title, caption = await run_gemini_cli(path, context, limiter, cmd=cfg.gemini_cmd)
    except Exception as e:
        return {"name": orig_name, "title": "—", "caption": f"[Gemini] {e}"}

    # 写文件 / 改名
    if cfg.dry_run:
        final_title = title
    else:
        if cfg.copy_to:
            cfg.copy_to.mkdir(parents=True, exist_ok=True)
            dst = unique_path(cfg.copy_to, title, suffix)
            shutil.copy2(path, dst)
        else:
            dst = unique_path(path.parent, title, suffix)
            path.rename(dst)
        final_title = dst.stem

    return {"name": orig_name, "title": final_title, "caption": caption}

# ---------- 主流程 ----------
async def main_async(args):
    img_dir = args.dir.expanduser().resolve()
    if not img_dir.is_dir():
        raise SystemExit("指定路径不是目录")

    imgs = sorted([p for p in img_dir.iterdir() if p.is_file() and p.suffix.lower() in IMG_EXTS])
    if not imgs:
        log.warning("未找到支持格式的图片")
        return

    # 限速 & 并发
    limiter = AsyncLimiter(args.rpm, 60)
    args.max_concurrent = min(args.max_concurrent, args.rpm)
    sem = asyncio.Semaphore(args.max_concurrent)

    records: List[dict] = []
    batch_processor = None

    # 批量模式：当图片数量 > 10 时使用批量处理器
    use_batch = len(imgs) > 10 and not args.dry_run

    if use_batch:
        log.info("使用批量处理模式，启动 Gemini CLI 交互会话")
        batch_processor = GeminiBatchProcessor(args.gemini_cmd, img_dir)

    async def worker(p: Path):
        async with sem:
            rec = await process_one(p, limiter, args, batch_processor)
            records.append(rec)

    mode = "dry‑run" if args.dry_run else "正式"
    batch_mode = "批量" if use_batch else "单次"
    log.info("开始处理 %s 张图片（%s，%s模式）：并发=%s，限速=%s/min", len(imgs), mode, batch_mode, args.max_concurrent, args.rpm)

    if use_batch:
        async with batch_processor:
            await tqdm_asyncio.gather(*(worker(p) for p in imgs), total=len(imgs))
    else:
        await tqdm_asyncio.gather(*(worker(p) for p in imgs), total=len(imgs))

    records.sort(key=lambda x: x["name"])
    df = pd.DataFrame(records, columns=["name", "title", "caption"])

    if args.dry_run:
        log.info("Dry‑run 预览前 %s 条：\n%s", args.preview_lines, df.head(args.preview_lines).to_string(index=False))
    else:
        args.docs.mkdir(parents=True, exist_ok=True)
        out_xlsx = args.docs / "output.xlsx"
        df.to_excel(out_xlsx, index=False)
        log.info("完成！清单保存至 %s", out_xlsx)

# ---------- 参数解析 ----------

def parse_args(argv: List[str]):
    ap = argparse.ArgumentParser(description="自动为风光照片生成文件名与中文描述 (Vision + Gemini)")
    ap.add_argument("dir", nargs="?", type=Path, default=DEFAULT_INPUT, help=f"图片目录 (默认 {DEFAULT_INPUT})")
    ap.add_argument("--dry-run", action="store_true", help="仅预览：不写盘，但仍会调用 Vision 和 Gemini")
    ap.add_argument("--copy-to", type=Path, default=None, help="输出图片目录，与 --inplace 互斥")
    ap.add_argument("--inplace", action="store_true", help="在原目录直接重命名，忽略 --copy-to")
    ap.add_argument("--docs", type=Path, default=DEFAULT_DOCS, help="Excel 输出目录 (默认 Docs)")
    ap.add_argument("--max-concurrent", type=int, default=int(os.getenv("MAX_CONCURRENT", "12")), help="最大并发任务数 (受 rpm 限制)")
    ap.add_argument("--rpm", type=int, default=int(os.getenv("GEMINI_RPM", "55")), help="Gemini CLI 限速 req/min (建议 ≤60)")
    ap.add_argument("--conf-threshold", type=float, default=float(os.getenv("CONF_THRESHOLD", "0.5")), help="Landmark 置信度阈值")
    ap.add_argument("--labels-on-miss", action="store_true", help="Landmark 失败时调用 Label（默认关闭，可省费）")
    ap.add_argument("--gemini-cmd", default=os.getenv("GEMINI_CMD", "gemini"), help="Gemini CLI 可执行名")
    ap.add_argument("--preview-lines", type=int, default=3, help="dry‑run 预览行数")

    args = ap.parse_args(argv)

    # copy_to / inplace 互斥
    if args.inplace:
        args.copy_to = None
    elif args.copy_to is None:
        args.copy_to = DEFAULT_OUTPUT

    return args

# ---------- 程序入口 ----------

def main():
    try:
        asyncio.run(main_async(parse_args(sys.argv[1:])))
    except KeyboardInterrupt:
        log.warning("用户中断，已退出。")

if __name__ == "__main__":
    main()
