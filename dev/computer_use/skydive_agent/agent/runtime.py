"""7x24 always-on streaming runtime with:
a) No-CoT fast streaming model -> actions execute IMMEDIATELY line-by-line while tokens are still streaming.
b) Post-action low-thinking model -> strict JSON deciding `task_completed`, `should_continue`, and `next_action_plan`.
c) Shared 32K KV-cache memory (immutable system prompt + append-only timestamped screenshots/actions)
   + persistent `history.txt` & `frames/` archive.
"""
from __future__ import annotations

import asyncio
import inspect
import io
import math
import re
import time
from typing import Any, Awaitable, Callable

from PIL import Image, ImageDraw

from ..actions.bash_tool import parse_bash_directive, run_safe_bash
from ..actions.executor import (
    ActionExecutor,
    DryRunExecutor,
    MacOSExecutor,
    _catmull_rom_smooth,
    capture_macos_screen,
    capture_platform_screen,
    check_macos_permissions,
    check_platform_permissions,
    make_platform_executor,
    normalize_device_target,
)
from ..actions.parser import LineActionParser, match_instant_clear, match_instant_partial_prep, parse_action_line
from ..audio.asr import FastASR, make_asr
from ..audio.vad import StreamingVAD, make_vad
from ..config import AppConfig
from ..context.history_store import HistoryStore, parse_recall_directive
from ..context.memory import SharedKVCacheMemory32K
from ..llm.client import DualModeLLM, UnifiedDualModeLLM
from ..types import ActionCommand, ActionResult, EngineEvent, ReflectionDecision, ScreenFrame, format_ts
from .prompts import SHARED_SYSTEM_PROMPT
from .reflector import PostActionReflector

EventCallback = Callable[[EngineEvent], Awaitable[None] | None]
_OVERLAY_VERBS = frozenset({"pen", "marker", "label", "caption", "clear"})
# (No `say` while the user is still speaking: the answer then came twice, once on half the
# question and again on all of it.)
_EARLY_PARTIAL_SAFE_VERBS = _OVERLAY_VERBS | frozenset({
    "open_app", "open_url", "move", "click", "double_click", "scroll", "wait", "noop",
})
_FAST_OUTPUT = (
    "Emit the next GUI command (never one you already emitted without seeing its result), or stream the full sequence "
    "of screen overlay lines followed by done, or reply with `say \"...\"` + `done`. "
    "To click anything that shows text or has a name (a button, link, tab, sidebar or menu item, a field by its placeholder), "
    "use `click_text \"that text\"`: it lands exactly, where `click X Y` often misses; keep `click X Y` for bare icons and empty areas. "
    "For a command in the app's menu bar use `menu \"Menu\" \"Item\"` (in Finder a folder is `menu \"Go\" \"Downloads\"`). "
    "To write into a search box or a form field use `type_in N \"text\"` with the field's number from the State line, not a click and `type`; to search or submit at once write `type_in N \"text\" enter`. "
    "When this turn's action is all the request needs, end the same turn with "
    "`done \"what was done, in one short sentence\"`: the result is checked before the user is told, so do not wait a turn to say it. "
    "No thinking or prose."
)


class SkyDiveRuntime:
    # A screen capture this process can take by itself (seq -> ScreenFrame), set by the brain.
    # With it the screenshot after an action is taken when the screen has stopped changing,
    # not a fixed moment later: a page still loading made the model repeat its action.
    direct_frame: Callable[[int], ScreenFrame] | None = None
    # Whether a request is already satisfied on the screen, asked of the system (set by the brain).
    already_true: Callable[[str], bool] | None = None

    def __init__(
        self,
        cfg: AppConfig | None = None,
        *,
        llm: DualModeLLM | None = None,
        asr: FastASR | None = None,
        executor: ActionExecutor | None = None,
        history: HistoryStore | None = None,
        frame_provider: Callable[[int], ScreenFrame] | None = None,
        fresh_frame_provider: Callable[[int], ScreenFrame | Awaitable[ScreenFrame] | None] | None = None,
    ):
        self.cfg = cfg or AppConfig()
        if history is not None:
            self.history: HistoryStore = history
        elif self.cfg.context.persistent_desktop_memory:
            self.history = HistoryStore(
                self.cfg.context.runs_dir,
                session_id=self.cfg.context.desktop_memory_id,
                include_legacy_sessions=True,
            )
        else:
            self.history = HistoryStore(self.cfg.context.runs_dir)
        self._owns_llm = llm is None
        self._owns_asr = asr is None
        self.llm: DualModeLLM = llm or UnifiedDualModeLLM(self.cfg.llm, session_id=self.history.session_id)
        self.asr: FastASR = asr or make_asr(self.cfg.asr)
        self._custom_executor = executor is not None
        self.executor: ActionExecutor = executor or self._build_default_executor()
        self.vad: StreamingVAD = make_vad(self.cfg.vad)
        self.memory = SharedKVCacheMemory32K(SHARED_SYSTEM_PROMPT, self.cfg.context)
        self.reflector = PostActionReflector(self.llm)
        self._frame_provider = frame_provider
        self._fresh_frame_provider = fresh_frame_provider

        from ..audio.calibration import VoiceCalibration
        from pathlib import Path as _Path
        self.voice = VoiceCalibration(_Path(self.cfg.context.runs_dir) / "voice.json")
        self._latest_frame: ScreenFrame | None = None
        self._seen_frame: ScreenFrame | None = None  # the newest screenshot in the model's history
        self._priming: bool = False
        self._spec: dict[str, Any] | None = None       # a first step worked out ahead of the request
        self._spec_key: str = ""
        self._spec_task: asyncio.Task[None] | None = None
        self.last_task_acted: bool = False  # the last request did or said something
        self._initial_frame_recorded: bool = False
        self._frame_seq: int = getattr(self.history, "last_frame_seq", 0)
        if self.cfg.context.restore_recent_memory and hasattr(self.history, "build_startup_digest"):
            digest = self.history.build_startup_digest()
            if digest:
                self.memory.append_user(digest, frame=None, tag="prior_memory_digest")
                self.memory.append_assistant(
                    "Understood — prior persistent computer memory loaded.",
                    tag="prior_memory_ack",
                )
        self._subscribers: set[asyncio.Queue[EngineEvent]] = set()
        self._callbacks: list[EventCallback] = []

        self._active_task: asyncio.Task[dict[str, Any]] | None = None
        self._prefill_task: asyncio.Task[None] | None = None
        self._server_len_checked: bool = False
        self._current_goal: str | None = None
        self._state: str = "idle"
        self._cancel_event = asyncio.Event()
        self._resume_event = asyncio.Event()
        self._resume_event.set()  # set = running; cleared = soft-paused while user is speaking
        self._last_reflection: ReflectionDecision | None = None
        self._started_at = time.time()
        self._tasks_processed = 0
        self.last_action_finished_at: float = 0.0
        self._pending_partial_text: str | None = None
        self._early_instant_history: set[str] = set()
        self._in_flight = None
        self.user_speaking = False  # set by the session from the voice detector
        self.user_spoke_at = 0.0
        self._step_actions: list = []
        self._carried: list = []
        self._task_actions: list = []
        self._carried_goal = ""
        self._last_visual_seq_seen: int = -1
        self._live_stream_notes: list[str] = []
        self._live_stream_frames: list[ScreenFrame] = []
        self._live_stream_event = asyncio.Event()
        self._live_speech_event = asyncio.Event()

    @property
    def session_id(self) -> str:
        return self.history.session_id

    @property
    def is_idle(self) -> bool:
        return self._state == "idle" and (self._active_task is None or self._active_task.done())

    @staticmethod
    def _annotate_pointer_marker(
        frame: ScreenFrame | None,
        step_results: list[ActionResult],
        *,
        coord_space: str = "pixel",
    ) -> tuple[ScreenFrame | None, tuple[int, int] | None]:
        """Draw a crisp red crosshair at the last pointer target and mirror desktop overlay ink strokes
        so closed-loop verification sees `OverlayPanel` drawings excluded from ScreenCaptureKit."""
        if frame is None:
            return None, None
        pt: tuple[int, int] | None = None
        for r in reversed(step_results):
            v = r.command.verb.lower()
            a = r.command.args
            if v in ("click", "double_click", "right_click", "move", "scroll") and "x" in a and "y" in a:
                pt = (int(a["x"]), int(a["y"]))
                break
            if v == "drag" and "x2" in a and "y2" in a:
                pt = (int(a["x2"]), int(a["y2"]))
                break
        ink_cmds = [r.command for r in step_results if r.ok and r.command.verb.lower() in ("circle", "ellipse", "stroke")]
        if pt is None and not ink_cmds:
            return frame, None
        try:
            with Image.open(io.BytesIO(frame.jpeg_bytes)) as raw_im:
                im = raw_im.convert("RGB")
                w, h = im.size
                draw = ImageDraw.Draw(im)

                def _map_xy(x: float, y: float) -> tuple[float, float]:
                    if coord_space == "pixel":
                        return (max(0.0, min(float(w - 1), float(x))), max(0.0, min(float(h - 1), float(y))))
                    return (
                        max(0.0, min(1000.0, float(x))) / 1000.0 * max(1, w - 1),
                        max(0.0, min(1000.0, float(y))) / 1000.0 * max(1, h - 1),
                    )

                for cmd in ink_cmds:
                    cv = cmd.verb.lower()
                    ca = cmd.args
                    if cv == "circle":
                        cx_f, cy_f = _map_xy(float(ca["cx"]), float(ca["cy"]))
                        rx_f, _ = _map_xy(float(ca["cx"]) + float(ca["r"]), float(ca["cy"]))
                        rad_f = max(2.0, abs(rx_f - cx_f))
                        segs = max(16, min(72, int(ca.get("segments", 36))))
                        pts = [(cx_f + rad_f * math.cos(2.0 * math.pi * i / segs), cy_f + rad_f * math.sin(2.0 * math.pi * i / segs)) for i in range(segs + 1)]
                        draw.line(pts, fill=(252, 199, 46), width=5)
                    elif cv == "ellipse":
                        cx_f, cy_f = _map_xy(float(ca["cx"]), float(ca["cy"]))
                        rx_f, _ = _map_xy(float(ca["cx"]) + float(ca["rx"]), float(ca["cy"]))
                        _, ry_f = _map_xy(float(ca["cx"]), float(ca["cy"]) + float(ca["ry"]))
                        rx_v, ry_v = max(2.0, abs(rx_f - cx_f)), max(2.0, abs(ry_f - cy_f))
                        ang = math.radians(float(ca.get("angle", 0.0)))
                        cs, sn = math.cos(ang), math.sin(ang)
                        segs = max(16, min(72, int(ca.get("segments", 36))))
                        pts = []
                        for i in range(segs + 1):
                            th = 2.0 * math.pi * i / segs
                            lx, ly = rx_v * math.cos(th), ry_v * math.sin(th)
                            pts.append((cx_f + lx * cs - ly * sn, cy_f + lx * sn + ly * cs))
                        col = (46, 209, 122) if (cy_f > h * 0.56 and max(rx_v, ry_v) < min(w, h) * 0.11) else (245, 76, 138)
                        draw.line(pts, fill=col, width=5)
                    elif cv == "stroke":
                        raw_pts = [_map_xy(float(p[0]), float(p[1])) for p in (ca.get("points") or []) if len(p) >= 2]
                        smooth = _catmull_rom_smooth(raw_pts)
                        if len(smooth) >= 2:
                            dx = abs(raw_pts[-1][0] - raw_pts[0][0])
                            dy = raw_pts[-1][1] - raw_pts[0][1]
                            col = (46, 209, 122) if dy > max(40.0, dx * 1.1) else (56, 189, 248)
                            draw.line(smooth, fill=col, width=5)

                if pt is not None:
                    cx_i, cy_i = int(round(_map_xy(pt[0], pt[1])[0])), int(round(_map_xy(pt[0], pt[1])[1]))
                    rad = 14
                    draw.ellipse((cx_i - rad - 1, cy_i - rad - 1, cx_i + rad + 1, cy_i + rad + 1), outline=(255, 255, 255), width=2)
                    draw.ellipse((cx_i - rad, cy_i - rad, cx_i + rad, cy_i + rad), outline=(255, 32, 32), width=3)
                    draw.line((cx_i - rad - 7, cy_i, cx_i + rad + 7, cy_i), fill=(255, 32, 32), width=2)
                    draw.line((cx_i, cy_i - rad - 7, cx_i, cy_i + rad + 7), fill=(255, 32, 32), width=2)
                    draw.ellipse((cx_i - 3, cy_i - 3, cx_i + 3, cy_i + 3), fill=(255, 32, 32))
                buf = io.BytesIO()
                im.save(buf, format="JPEG", quality=65)
                return ScreenFrame(
                    jpeg_bytes=buf.getvalue(),
                    width=w,
                    height=h,
                    seq=frame.seq,
                    ts=frame.ts,
                    mime_type="image/jpeg",
                ), pt
        except Exception:
            return frame, pt

    @staticmethod
    def _downscale_frame(frame: ScreenFrame, max_edge: int, jpeg_quality: int = 65) -> ScreenFrame:
        if max_edge <= 0 or max(frame.width, frame.height) <= max_edge:
            return frame
        try:
            with Image.open(io.BytesIO(frame.jpeg_bytes)) as im:
                im = im.convert("RGB")
                w, h = im.size
                if max(w, h) <= max_edge:
                    return frame
                scale = max_edge / float(max(w, h))
                im = im.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.Resampling.LANCZOS)
                buf = io.BytesIO()
                im.save(buf, format="JPEG", quality=jpeg_quality)
                return ScreenFrame(
                    jpeg_bytes=buf.getvalue(),
                    width=im.width,
                    height=im.height,
                    seq=frame.seq,
                    ts=frame.ts,
                    mime_type="image/jpeg",
                )
        except Exception:
            return frame

    # ----------------------------------------------------------------- events
    def subscribe(self) -> asyncio.Queue[EngineEvent]:
        q: asyncio.Queue[EngineEvent] = asyncio.Queue(maxsize=256)
        self._subscribers.add(q)
        return q

    def unsubscribe(self, q: asyncio.Queue[EngineEvent]) -> None:
        self._subscribers.discard(q)

    def on_event(self, cb: EventCallback) -> None:
        self._callbacks.append(cb)

    async def _emit(self, kind: str, **data: Any) -> None:
        ev = EngineEvent(kind, data)  # type: ignore[arg-type]
        for q in list(self._subscribers):
            if q.full():
                try:
                    q.get_nowait()
                except asyncio.QueueEmpty:
                    pass
            q.put_nowait(ev)
        for cb in list(self._callbacks):
            r = cb(ev)
            if asyncio.iscoroutine(r):
                await r

    # ------------------------------------------------------------------ state
    def status(self) -> dict[str, Any]:
        return {
            "state": self._state,
            "uptime_s": round(time.time() - self._started_at, 1),
            "session_id": self.history.session_id,
            "history_file": str(self.history.history_path),
            "current_goal": self._current_goal,
            "tasks_processed": self._tasks_processed,
            "has_frame": self._latest_frame is not None,
            "frame_seq": self._frame_seq,
            "dialect": self.cfg.llm.dialect,
            "model": self.cfg.llm.model,
            "llm_base_url": self.cfg.llm.base_url,
            "vad_backend": self.vad.backend_name,
            "asr_mode": self.cfg.asr.mode,
            "asr_endpoint": self.cfg.asr.endpoint,
            "asr_model": self.cfg.asr.model,
            "dry_run": self.cfg.agent.dry_run,
            "auto_capture_screen": self.cfg.agent.auto_capture_screen,
            "device_target": normalize_device_target(self.cfg.agent.device_target),
            "executor": type(self.executor).__name__,
            "permissions": self._check_permissions(),
            "context": self.memory.stats(),
            "last_reflection": self._last_reflection.model_dump() if self._last_reflection else None,
        }

    def _resolved_target(self) -> str:
        return normalize_device_target(self.cfg.agent.device_target)

    def _build_default_executor(self) -> ActionExecutor:
        if self.cfg.agent.dry_run:
            return DryRunExecutor()
        target = self._resolved_target()
        if target == "macos":
            return MacOSExecutor(coord_space=self.cfg.agent.coord_space)
        return make_platform_executor(
            target=target,
            dry_run=False,
            coord_space=self.cfg.agent.coord_space,
            adb_serial=self.cfg.agent.adb_serial,
            adb_path=self.cfg.agent.adb_path,
        )

    def _check_permissions(self) -> dict[str, Any]:
        target = self._resolved_target()
        if target == "macos":
            return check_macos_permissions()
        return check_platform_permissions(
            target=target,
            adb_serial=self.cfg.agent.adb_serial,
            adb_path=self.cfg.agent.adb_path,
        )

    def _capture_native_screen(self, *, max_edge: int, jpeg_quality: int, seq: int) -> ScreenFrame:
        target = self._resolved_target()
        if target == "macos":
            return capture_macos_screen(max_edge=max_edge, jpeg_quality=jpeg_quality, seq=seq)
        return capture_platform_screen(
            target=target,
            max_edge=max_edge,
            jpeg_quality=jpeg_quality,
            seq=seq,
            adb_serial=self.cfg.agent.adb_serial,
            adb_path=self.cfg.agent.adb_path,
        )

    @property
    def latest_frame(self) -> ScreenFrame | None:
        return self._latest_frame

    def set_mode(self, *, dry_run: bool | None = None, auto_capture_screen: bool | None = None) -> dict[str, Any]:
        if dry_run is not None:
            self.cfg.agent.dry_run = bool(dry_run)
            if not self._custom_executor:
                self.executor = self._build_default_executor()
        if auto_capture_screen is not None:
            self.cfg.agent.auto_capture_screen = bool(auto_capture_screen)
        return {
            "dry_run": self.cfg.agent.dry_run,
            "auto_capture_screen": self.cfg.agent.auto_capture_screen,
            "executor": type(self.executor).__name__,
        }

    def capture_now(self, label: str = "manual_capture") -> ScreenFrame:
        if self._frame_provider is not None:
            self._frame_seq += 1
            f = self._frame_provider(self._frame_seq)
        else:
            self._frame_seq += 1
            f = self._capture_native_screen(
                max_edge=self.cfg.agent.watch_max_edge,
                jpeg_quality=self.cfg.agent.jpeg_quality,
                seq=self._frame_seq,
            )
        saved = self.history.save_frame(f, label=label)
        self._latest_frame = saved
        self._notify_frame_sync(saved, label)
        return saved

    def _notify_frame_sync(self, frame: ScreenFrame, label: str) -> None:
        try:
            loop = asyncio.get_running_loop()
            loop.create_task(
                self._emit(
                    "frame.captured",
                    seq=frame.seq,
                    width=frame.width,
                    height=frame.height,
                    label=label,
                    saved_path=frame.saved_path,
                )
            )
        except RuntimeError:
            pass

    def update_frame(
        self,
        jpeg_bytes: bytes,
        width: int,
        height: int,
        *,
        mime_type: str = "image/jpeg",
        label: str = "screen",
    ) -> ScreenFrame:
        self._frame_seq += 1
        raw_frame = ScreenFrame(
            jpeg_bytes=jpeg_bytes,
            width=width,
            height=height,
            seq=self._frame_seq,
            mime_type=mime_type,
        )
        saved = self.history.save_frame(raw_frame, label=label)
        self._latest_frame = saved
        self._notify_frame_sync(saved, label)
        return saved

    def _capture_if_enabled(self, label: str) -> ScreenFrame | None:
        if SkyDiveRuntime.direct_frame is not None and label == "initial":
            # The request's screenshot by the same capture as every other the model is shown
            # (same size, and with what the user has drawn on the screen in it).
            try:
                return self._store_captured_frame(SkyDiveRuntime.direct_frame(self._frame_seq + 1), label)
            except Exception:
                pass
        if self._frame_provider is not None:
            self._frame_seq += 1
            f = self._frame_provider(self._frame_seq)
            saved = self.history.save_frame(f, label=label)
            self._latest_frame = saved
            self._notify_frame_sync(saved, label)
            return saved
        if self.cfg.agent.auto_capture_screen:
            try:
                self._frame_seq += 1
                f = self._capture_native_screen(
                    max_edge=self.cfg.agent.watch_max_edge,
                    jpeg_quality=self.cfg.agent.jpeg_quality,
                    seq=self._frame_seq,
                )
                saved = self.history.save_frame(f, label=label)
                self._latest_frame = saved
                self._notify_frame_sync(saved, label)
                return saved
            except Exception:
                return self._latest_frame
        return self._latest_frame

    def _store_captured_frame(self, frame: ScreenFrame, label: str) -> ScreenFrame:
        """Sequence, archive, and publish a frame obtained from a pull/fresh capture source."""
        self._frame_seq += 1
        sequenced = ScreenFrame(
            jpeg_bytes=frame.jpeg_bytes,
            width=frame.width,
            height=frame.height,
            seq=self._frame_seq,
            ts=frame.ts,
            mime_type=frame.mime_type,
        )
        saved = self.history.save_frame(sequenced, label=label)
        self._latest_frame = saved
        self._notify_frame_sync(saved, label)
        return saved

    async def _capture_post_action_frame(
        self,
        label: str,
        *,
        fresh_after: float,
    ) -> tuple[ScreenFrame | None, bool]:
        """Obtain a post-action confirmation frame that is guaranteed to postdate `fresh_after`.

        The streaming ScreenCaptureKit path can lag behind an action by up to ~2s (emission throttle,
        change-gated emit, heartbeat), and cached "latest frame" providers keep returning pre-action
        bytes/seq. Pulling a fresh frame (on-demand app capture, or waiting for a frame with a newer
        timestamp) prevents the model from verifying a toggle action against an old screenshot.
        Returns `(frame, is_fresh)` where `is_fresh=False` marks a timeout fallback.
        """
        if SkyDiveRuntime.direct_frame is not None:
            try:
                grab = SkyDiveRuntime.direct_frame
                deadline = time.monotonic() + 1.6  # (a page that never comes to rest is not waited on longer)
                prev: ScreenFrame | None = None
                still_since: float | None = None
                while True:
                    began = time.monotonic()
                    cand = await asyncio.to_thread(grab, self._frame_seq + 1)
                    now = time.monotonic()
                    if now - began > 1.5:
                        # Another capturer has the screen (two at once time out, 5 s each):
                        # go back to the frames the app sends.
                        SkyDiveRuntime.direct_frame = None
                        print(f"[SCREEN] Direct capture took {now - began:.1f}s: using the app's frames", flush=True)
                        prev = cand
                        break
                    if prev is not None:
                        moved = await asyncio.to_thread(self._visual_diff_ratio, prev.jpeg_bytes, cand.jpeg_bytes)
                        if moved < 0.003:
                            still_since = still_since or now
                            if now - still_since >= 0.12:
                                prev = cand
                                break
                        else:
                            still_since = None
                    prev = cand
                    if now >= deadline or self._cancel_event.is_set():
                        break
                    await asyncio.sleep(0.03)
                if prev is not None:
                    return self._store_captured_frame(prev, label), True
            except Exception as exc:
                print(f"[SCREEN] Settled capture failed ({label}): {exc}", flush=True)

        if self._fresh_frame_provider is not None:
            try:
                cand = self._fresh_frame_provider(self._frame_seq + 1)
                if inspect.isawaitable(cand):
                    cand = await cand
                if cand is not None and cand.ts > fresh_after:
                    return self._store_captured_frame(cand, label), True
            except Exception as exc:
                print(f"[SCREEN] Fresh post-action capture failed ({label}): {exc}", flush=True)

        if self._frame_provider is not None:
            timeout_s = max(0.0, self.cfg.agent.post_action_fresh_timeout_ms / 1000.0)
            deadline = time.monotonic() + timeout_s
            last: ScreenFrame | None = None
            while True:
                try:
                    cand = await asyncio.to_thread(self._frame_provider, self._frame_seq + 1)
                except Exception:
                    cand = None
                if cand is not None:
                    last = cand
                    if cand.ts > fresh_after:
                        return self._store_captured_frame(cand, label), True
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                await asyncio.sleep(min(0.04, remaining))
            if last is not None:
                return self._store_captured_frame(last, label), False

        if self.cfg.agent.auto_capture_screen:
            try:
                self._frame_seq += 1
                f = await asyncio.to_thread(
                    self._capture_native_screen,
                    max_edge=self.cfg.agent.watch_max_edge,
                    jpeg_quality=self.cfg.agent.jpeg_quality,
                    seq=self._frame_seq,
                )
                saved = self.history.save_frame(f, label=label)
                self._latest_frame = saved
                self._notify_frame_sync(saved, label)
                return saved, True
            except Exception:
                return self._latest_frame, False
        return self._latest_frame, True

    # ----------------------------------------------------------------- intake
    async def feed_audio_pcm(self, pcm16: bytes, sample_rate: int | None = None) -> list[dict[str, Any]]:
        rate = sample_rate or self.cfg.vad.sample_rate
        triggered: list[dict[str, Any]] = []
        for ev in self.vad.feed(pcm16):
            if ev.kind == "speech_start":
                await self._emit("vad.speech_start", duration_ms=round(ev.duration_ms, 1), prob=ev.speech_prob)
            elif ev.kind == "speech_end":
                await self._emit("vad.speech_end", duration_ms=round(ev.duration_ms, 1))
                try:
                    asr_ev = await self.asr.transcribe(ev.pcm, rate)
                except Exception as exc:
                    await self._emit("error", stage="asr", message=f"ASR failed ({self.cfg.asr.endpoint}): {exc}")
                    continue
                await self._emit("asr.final", text=asr_ev.text, elapsed_ms=round(asr_ev.elapsed_ms, 1))
                if asr_ev.text.strip():
                    info = await self.submit_text(asr_ev.text, source="voice", wait=False)
                    triggered.append({"text": asr_ev.text, **info})
        return triggered

    async def flush_audio(self, sample_rate: int | None = None) -> list[dict[str, Any]]:
        rate = sample_rate or self.cfg.vad.sample_rate
        triggered: list[dict[str, Any]] = []
        for ev in self.vad.flush():
            if ev.kind == "speech_end":
                await self._emit("vad.speech_end", duration_ms=round(ev.duration_ms, 1))
                try:
                    asr_ev = await self.asr.transcribe(ev.pcm, rate)
                except Exception as exc:
                    await self._emit("error", stage="asr", message=f"ASR failed ({self.cfg.asr.endpoint}): {exc}")
                    continue
                await self._emit("asr.final", text=asr_ev.text, elapsed_ms=round(asr_ev.elapsed_ms, 1))
                if asr_ev.text.strip():
                    info = await self.submit_text(asr_ev.text, source="voice", wait=False)
                    triggered.append({"text": asr_ev.text, **info})
        return triggered

    def _request_turn(self, goal: str, source: str, seen_seq: int | None, attach: ScreenFrame | None) -> str:
        seen_note = (
            f"The screen has not changed: the latest screenshot above (seq={seen_seq}) is the current screen.\n"
            if seen_seq is not None else ""
        )
        if attach is None:
            res_note = ""
        elif self.cfg.agent.coord_space == "pixel":
            res_note = f"Screenshot resolution: {attach.width}x{attach.height} pixels (X in 0..{attach.width}, Y in 0..{attach.height}).\n"
        else:
            res_note = "Coordinates: normalized 0..1000.\n"
        return (
            f"[MODE: FAST_ACTION]\n"
            f"Timestamp: {format_ts()}\n"
            f"New user request ({source}): {goal}\n"
            f"{seen_note}"
            f"{res_note}"
            f"Step: 1/{self.cfg.agent.max_steps_per_task}\n"
            + _FAST_OUTPUT
        )

    @staticmethod
    def _plain(goal: str) -> str:
        """A spoken request without its fillers and false starts ("OK，呃，打开，打开我的浏览器" is
        "打开我的浏览器": its commas are not joints, and it is one thing)."""
        import re as _re
        text = _re.sub(r"(?:^|(?<=[，,。\s]))(?:ok(?:ay)?|呃+|嗯+|啊+|哦+|那个|就是|well|um+|uh+)[，,。\s]*", "", goal.strip(), flags=_re.IGNORECASE)
        text = _re.sub(r"([\u4e00-\u9fff]{1,4})[，,]\s*\1", r"\1", text)  # "打开，打开…"
        return text.strip(" ，,")

    @staticmethod
    def _one_thing(goal: str) -> bool:
        """A request for one thing: short, with no "and", "then" or comma joining a second."""
        import re as _re
        goal = SkyDiveRuntime._plain(goal)
        text = goal.strip().rstrip("。.!！?？ ")
        if len(text) > 60 or len(text.split()) > 10:
            return False
        return not _re.search(r"[,，;；、]|\b(and|then|after|also|plus)\b|然后|并且|并|再|接着|之后|同时|还有|顺便", text, _re.IGNORECASE)

    @staticmethod
    def _this_one(goal: str) -> bool:
        """The request names the thing in front ("this page", "当前标签页"), not another one."""
        import re as _re
        return bool(_re.search(r"\b(this|current)\b|这个|这一|这页|当前|此", goal, _re.IGNORECASE)) and not _re.search(
            r"previous|last|other|上一|前一|另|其他|别的|所有|all\b", goal, _re.IGNORECASE)

    @staticmethod
    def _parts(goal: str) -> int:
        """How many things a request asks for, by its commas and joining words."""
        import re as _re
        goal = SkyDiveRuntime._plain(goal)
        text = goal.strip().rstrip("。.!！?？ ")
        # ("在这里，新开一个标签页": a place or an address to the assistant before the first
        # comma is not a part of its own)
        text = _re.sub(r"^\s*(在这里|在这儿|这里|这儿|现在|请|麻烦你?|帮我|(?:再|请|帮我)?(?:算|看|查|搜)一下|here|in here|now|please|ok|okay)\s*[,，、]\s*", "", text, flags=_re.IGNORECASE)
        text = _re.sub(r"^\s*再", "", text)  # ("再算一下…": again, not "and then")
        # (a joining word right after a comma or a full stop is the same joint, not another:
        # "搜索上海。 然后往下滚动" is two parts there, not three)
        joint = r"(?:[,，;；、]|。|\b(?:and|then|after that|also)\b|然后|并且|接着|之后|同时|还有|顺便|再)"
        return 1 + len(_re.findall(rf"{joint}(?:\s*{joint})*", text, _re.IGNORECASE))

    @staticmethod
    def _several(goal: str) -> bool:
        """The request is about more than one thing ("all the tabs", "both", "这几个")."""
        import re as _re
        return bool(_re.search(r"\b(all|both|every|each|these|those|tabs|pages|two|three)\b|所有|全部|都|两个|三个|几个|这些|那些|每个", goal, _re.IGNORECASE))

    @staticmethod
    def _numbered(goal: str, note: str) -> bool:
        """The request names a tab by its number ("第二个标签页", "tab 2", "the second tab")
        and the note ("...: the tab 'X' is closed [tab 2]") is about that one."""
        import re as _re
        m = _re.search(r"\[tab (\d+)\]$", note)
        if not m:
            return False
        n = int(m.group(1))
        words = {1: "一|first", 2: "二|两|second", 3: "三|third", 4: "四|fourth", 5: "五|fifth",
                 6: "六|sixth", 7: "七|seventh", 8: "八|eighth", 9: "九|ninth"}.get(n, "")
        pattern = rf"第\s*{n}\s*个|tab\s*{n}\b|\b{n}(st|nd|rd|th)\b"
        if words:
            cn, en = words.rsplit("|", 1)
            pattern += rf"|第\s*({cn})\s*个|\b{en}\b"
        return bool(_re.search(pattern, goal, _re.IGNORECASE))

    def _room_file(self):
        from pathlib import Path
        return Path(str(getattr(self.cfg.context, "runs_dir", "") or ".")) / "room.json"

    def _room_times(self) -> list[float]:
        """When, by the clock, words were last heard that were not for the assistant. Kept on
        disk: a restart in the middle of a conversation otherwise forgot there was one, and the
        first remarks after it were answered."""
        import json
        if not hasattr(self, "_room_talk"):
            try:
                self._room_talk = [float(t) for t in json.loads(self._room_file().read_text())]
            except Exception:
                self._room_talk = []
        now = time.time()
        self._room_talk = [t for t in self._room_talk if now - t < 300.0]
        return self._room_talk

    def note_room_talk(self) -> None:
        """Words just heard were not for the assistant."""
        import json
        times = self._room_times()
        times.append(time.time())
        del times[:-6]
        try:
            self._room_file().write_text(json.dumps(times))
        except Exception:
            pass

    def room_busy(self) -> bool:
        """People are talking to each other in the room: three or more remarks in the last
        five minutes were not for the assistant (a conversation has its lulls). In such a
        room only plain words of command are taken up. ("放一个。猫猫会喜欢看的，猫和老鼠。",
        said in the middle of a conversation about a cat, opened YouTube and clicked on a
        video; "你玩吗？" was answered "我随时都在…".)"""
        return len(self._room_times()) >= 3

    @staticmethod
    def _names(goal: str, verb: str, target: str) -> bool:
        """Does the request name what was opened? An app by its name or one of its aliases, a
        site by the word in its address or its usual Chinese name. ("我们去维基百科" was once
        answered by opening Safari, confirmed by the system as "Safari is in front", and
        reported done.)"""
        import re as _re
        from ..actions.executor import APP_ALIASES
        said = goal.lower()
        target = target.strip().strip("\"'")
        if verb == "open_app":
            names = {target.lower()} | {k.lower() for k, v in APP_ALIASES.items() if v.lower() == target.lower()}
            names |= {w for w in target.lower().split() if len(w) > 3}
            if target.lower() in ("microsoft edge", "safari", "google chrome", "browser"):
                names |= {"浏览器", "browser", "edge", "safari", "chrome"} if target.lower() == "browser" else {"浏览器", "browser"}
            return any(n and n in said for n in names)
        host = _re.sub(r"^[a-z]+://", "", target.lower()).split("/")[0].removeprefix("www.")
        words = {w for w in host.split(".") if len(w) > 2 and w not in ("com", "org", "net", "www", "zh", "en")}
        chinese = {"google": "谷歌", "wikipedia": "维基", "amazon": "亚马逊", "baidu": "百度", "zhihu": "知乎",
                   "youtube": "油管", "bilibili": "哔哩|b站", "twitter": "推特", "facebook": "脸书", "bing": "必应",
                   "taobao": "淘宝", "jd": "京东", "github": "github", "weibo": "微博", "douban": "豆瓣", "x": "推特"}
        for word in words:
            if word in said or any(alias and _re.search(alias, said) for alias in chinese.get(word, "").split("|") if alias):
                return True
        return False

    @staticmethod
    def _question_to_me(goal: str) -> bool:
        """One short question, on its own: the kind put to an assistant ("现在几点了？", "这个页面
        讲的是什么？"). A question inside a run of talk ("…多少钱？五十万。我没问…") is part of
        the talk."""
        import re as _re
        text = goal.strip()
        sentences = [s for s in _re.split(r"[。.!！?？]+", text) if s.strip()]
        if len(text) > 36 or len(sentences) > 2:
            return False
        # (a question mark, or words only a question has: "几个" and "什么" also stand in plain
        # statements, "后面几个老哥就是。")
        return bool(_re.search(r"[?？]\s*$|[吗呢]\s*[。.!！]?\s*$|多少|几点|告诉我|"
                               r"\b(how much|how many|what time|tell me)\b", text, _re.IGNORECASE))

    @staticmethod
    def _commands(goal: str) -> bool:
        """Plain words of command to the assistant: a verb of its trade where a command has it,
        at the start ("打开…", "帮我…", "把…关掉", "我们去…"), not somewhere in a sentence
        ("你们回到我爸打工，你知道吗？" was taken for one, for its "回到")."""
        import re as _re
        verbs = (r"打开|关掉|关闭|切换|切回|回到|搜索|搜一下|滚动|往下滑|往上滑|往下滚|往上滚|新建|新开|最小化|最大化|退出|"
                 r"点击|点一下|播放|暂停|静音|找一下|查一下|翻译|总结|解释|读一下|算一下|截图|复制|粘贴|保存|下载|发送|设置|调大|调小|后退|前进|返回|刷新|全屏")
        lead = r"(?:请你?|帮我|麻烦你?|你|我们|咱们|再|先|然后|现在|接着|继续)*"
        # (several sentences: any one of them may be the command, "OK，好的。 呃，打开Edge。")
        for part in _re.split(r"[。.!！?？]+", goal):
            text = _re.sub(r"^(?:ok(?:ay)?|well|so|um|uh|[\s，,呃嗯啊哦那好吧的对行])+", "", part.strip(), flags=_re.IGNORECASE)
            if _re.match(rf"{lead}\s*(?:去|(?:把|将|在).{{1,16}}?)?(?:{verbs})", text):
                return True
            if _re.match(rf"{lead}\s*(?:帮我|我们去|咱们去)", text):
                return True
            if _re.match(r"(?:please |can you |could you |help me |let'?s )*(?:open|close|switch to|search|scroll|go to|quit|click|"
                         r"minimi[sz]e|play|pause|mute|find|translate|summari[sz]e|explain|read|show me|tell me|take a|copy|paste|"
                         r"save|download|write|set|turn|help me)\b", text, _re.IGNORECASE):
                return True
        return False

    @staticmethod
    def _times(goal: str) -> int:
        """How many times the request asks for something to be done ("两次", "three times"): 1 to 5."""
        import re as _re
        m = _re.search(r"([两二三四五2345])\s*[次下遍]|\b(twice|two times|three times|four times|five times|[2-5] times)\b", goal, _re.IGNORECASE)
        if not m:
            return 1
        word = (m.group(1) or m.group(2)).lower()
        return {"两": 2, "二": 2, "三": 3, "四": 4, "五": 5, "twice": 2, "two times": 2, "three times": 3,
                "four times": 4, "five times": 5}.get(word) or int(_re.sub(r"\D", "", word) or 1)

    @staticmethod
    def _asks(goal: str) -> bool:
        """The request wants an answer, not only an action ("搜一下 X 多少钱", "what does it say")."""
        import re as _re
        return bool(_re.search(
            r"[?？]\s*$|多少|几个|几点|什么|哪个|哪些|哪里|是谁|怎么样|如何|告诉我|讲了|说了|"
            r"\b(how much|how many|what|which|who|when|where|tell me|price)\b", goal, _re.IGNORECASE))

    @staticmethod
    def _previous_one(goal: str) -> bool:
        """The request names the one in use before the current one."""
        import re as _re
        return bool(_re.search(r"\bprevious\b|\blast (tab|page|one)\b|上一个|上个|前一个|刚才那个|之前的?那个", goal, _re.IGNORECASE))

    @staticmethod
    def _spoken(text: str) -> str:
        """A transcript reduced to its words: what was heard at the pause and at the end of
        the sentence differ in punctuation at most."""
        import re as _re
        return _re.sub(r"[\W_]+", "", text or "").lower()

    async def speculate(self, text: str, *, source: str = "voice") -> bool:
        """Work out the reply to `text` before it is known to be the whole request (it was
        transcribed at a pause, while the hangover still waits for more speech). Nothing is
        done and nothing enters the history: if the request turns out to be these words, its
        first step is already written and runs at once; otherwise this is dropped. Needs the
        screen primed (`prime_frame`), so that the words are all the model has to read."""
        key = self._spoken(text)
        if not key or not self.is_idle:
            return False
        for _ in range(60):  # the screen is still going into the cache: a moment, then think
            if not self._priming:
                break
            await asyncio.sleep(0.025)
        if self._priming or not self.is_idle:
            return False
        if self._spec is not None and self._spec["key"] == key:
            return True
        if self._spec_task is not None and not self._spec_task.done():
            if self._spec_key == key:
                return True
            self._spec_task.cancel()
        if self._seen_frame is None or not self.memory.has_frame(self._seen_frame.seq):
            return False
        self._spec, self._spec_key = None, key
        turns = len(self.memory._turns)
        seq = self._seen_frame.seq
        turn_text = self.memory.decorate(self._request_turn(text.strip(), source, seq, None))
        messages = self.memory.messages() + [self.memory._format_message("user", turn_text, None)]

        async def _run() -> None:
            t0 = time.perf_counter()
            raw = ""
            try:
                async for delta in self.llm.stream_fast_action(messages):
                    raw += delta
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                print(f"[AHEAD] failed: {exc}", flush=True)
                return
            if self._spec_key == key and len(self.memory._turns) == turns:
                self._spec = {"key": key, "text": turn_text, "raw": raw, "turns": turns, "seq": seq}
                print(f"[AHEAD] {(time.perf_counter() - t0) * 1000:.0f} ms, ready before the sentence was over: {text.strip()!r} -> {raw.strip()[:80]!r}", flush=True)

        self._spec_task = asyncio.create_task(_run())
        return True

    async def addressed(self, text: str, doing: str) -> bool:
        """While a task runs: is this speech for the assistant (a new request, a correction,
        "stop"), or other talk that must not cancel the task? A video playing nearby cancelled
        every task in the user's session. When it cannot be judged, it is for the assistant."""
        import re as _re
        if _re.search(r"\b(stop|cancel|wait|no|undo)\b|停|别|不要|不对|不是|取消|等一下|算了|错了", text, _re.IGNORECASE):
            return True
        judge = getattr(self.llm, "judge", None)
        if judge is None:
            return True
        try:
            answer = await asyncio.wait_for(judge(
                "A voice assistant that controls the user's computer is in the middle of this task: "
                f"{doing!r}.\nIts microphone just heard: {text!r}\n"
                "Is that the user speaking TO the assistant (a new request, a correction, a question for it, "
                "an answer to it)? Or is it OTHER talk (people talking to each other, a video or a call, "
                "the user thinking aloud, a fragment that asks for nothing)?\nAnswer with one word: ASSISTANT or OTHER."
            ), timeout=2.5)
        except Exception:
            return True
        return "OTHER" not in answer.upper()

    async def prime_frame(self) -> bool:
        """The screen as it is now, put into the model's history and its KV cache while the
        user is still speaking: the request that follows then costs only its words (about
        0.2 s to the first token on the local model, against 0.7-1.1 s with a new image).
        Does nothing while a task runs, or when the model has already seen this screen."""
        if not self.is_idle or self._priming:
            return False
        grab = SkyDiveRuntime.direct_frame or self._frame_provider
        if grab is None:
            return False
        self._priming = True
        try:
            cand = await asyncio.to_thread(grab, self._frame_seq + 1)
            if cand is None or not self.is_idle:
                return False
            if (
                self._seen_frame is not None and self.memory.has_frame(self._seen_frame.seq)
                and await asyncio.to_thread(self._visual_diff_ratio, self._seen_frame.jpeg_bytes, cand.jpeg_bytes) < 0.012
            ):
                frame = self._seen_frame  # still current: only make sure it is cached
            else:
                frame = self._store_captured_frame(cand, "live")
                if not self.is_idle:
                    return False
                self.memory.append_user(
                    f"[LIVE SCREEN] Timestamp: {format_ts()}\nThe screen at this moment (seq={frame.seq}); the user is starting to speak.",
                    frame=frame,
                    tag="live_frame",
                )
                self.memory.append_assistant("noop", tag="live_frame_ack")
                self._seen_frame = frame
                self._last_visual_seq_seen = frame.seq
            if hasattr(self.llm, "prefill_cache"):
                t0 = time.perf_counter()
                await self.llm.prefill_cache(self.memory.messages())  # type: ignore[attr-defined]
                print(f"[PRIME] screen seq={frame.seq} in the model's cache ({(time.perf_counter() - t0) * 1000:.0f} ms)", flush=True)
            return True
        except Exception as exc:
            print(f"[PRIME] failed: {exc}", flush=True)
            return False
        finally:
            self._priming = False

    def set_soft_pause(self, paused: bool) -> None:
        """Pause/resume action dispatch immediately when user starts speaking (barge-in) without losing KV cache."""
        if paused:
            self._resume_event.clear()
        else:
            self._resume_event.set()

    async def _execute_tracked(self, cmd: ActionCommand, frame: Any) -> ActionResult:
        """An action, carried through even if the task is stopped while it runs, and
        remembered until its step is in the history. A request joined with the sentence
        before it restarts the task: `menu "File" "New Tab"`, under way at that moment, was
        carried out, lost with the cancelled step, and then done again by the restart
        (two new tabs)."""
        future = asyncio.ensure_future(self.executor.execute(cmd, frame))
        self._in_flight = future
        entry: list[Any] = [cmd, None]
        self._step_actions.append(entry)
        self._task_actions.append(entry)

        def finished(done: "asyncio.Future[ActionResult]") -> None:
            if not done.cancelled() and done.exception() is None:
                entry[1] = done.result()
        future.add_done_callback(finished)
        return await asyncio.shield(future)

    async def stop_current(self, reason: str = "user_stop") -> None:
        self._cancel_event.set()
        self._resume_event.set()  # unblock any paused worker so cancellation finishes immediately
        task = self._active_task
        if task is not None and not task.done():
            self._state = "stopping"
            flying = getattr(self, "_in_flight", None)
            if flying is not None and not flying.done():
                # (an action under way is let finish: half of a menu command is worse than all)
                await asyncio.wait({flying}, timeout=4.0)
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            if reason == "superseded_by_new_input":
                # what the stopped step had already done on the screen, for the task that
                # takes over (its step never reached the history)
                # (every action of the stopped task, not only its last step's: with the step
                # in the history the restart still opened Wikipedia a second time, since the
                # joined sentence begins "open Wikipedia")
                self._carried = list(getattr(self, "_carried_unused", []) or []) + [
                    f"{c.raw} -> OK" + (f" [{res.note}]" if res.note else "")
                    for c, res in getattr(self, "_task_actions", [])
                    if res is not None and res.ok and not res.simulated
                    and c.verb not in ("say", "done", "noop", "escalate", "wait")
                ]
                self._carried_goal = str(self._current_goal or "")
            self._step_actions = []
        self._active_task = None
        self._current_goal = None
        self._state = "idle"
        self._cancel_event.clear()
        self.last_action_finished_at = time.monotonic()
        if reason in ("user_esc", "user_stop") or reason.startswith("nack:"):
            self.memory.append_user(
                f"[USER STOPPED TASK ({reason})] The user explicitly cancelled the previous task. Do NOT resume, retry, or repeat it.",
                frame=None,
                tag="user_cancelled_notice",
            )
            self.memory.append_assistant("Understood — stopped and will not resume the cancelled task.", tag="user_cancelled_ack")
        await self._emit("task.stopped", reason=reason)

    async def submit_text(
        self,
        text: str,
        *,
        source: str = "text",
        wait: bool = True,
    ) -> dict[str, Any]:
        goal = text.strip()
        if not goal:
            raise ValueError("empty input text")

        if self._prefill_task is not None and not self._prefill_task.done():
            self._prefill_task.cancel()
            await asyncio.gather(self._prefill_task, return_exceptions=True)
            self._prefill_task = None
        if self._active_task is not None and not self._active_task.done():
            await self.stop_current(reason="superseded_by_new_input")

        self._cancel_event.clear()
        self._resume_event.set()
        self._pending_partial_text = None
        self._early_instant_history.clear()
        self._live_stream_notes.clear()
        self._live_stream_frames.clear()
        self._live_stream_event.clear()
        self._live_speech_event.clear()
        self._current_goal = goal
        self._state = "running"
        self.history.log_user_input(goal, source=source)
        await self._emit("input.accepted", source=source, text=goal)
        self._active_task = asyncio.create_task(self._run_goal(goal, source=source))
        if wait:
            return await self._active_task
        return {"status": "started", "goal": goal, "source": source}

    async def submit_partial_speech(
        self,
        partial_text: str,
        *,
        wait: bool = False,
        allow_instant_match: bool = True,
    ) -> dict[str, Any]:
        """Speculatively run 1 safe preparatory action while the user is still speaking.

        1) Zero-LLM instant fast-path for unambiguous overlay clears and app/site opens.
        2) Otherwise runs a fast LLM speculative step (reusing fresh cached frame to avoid re-upload).
        3) If an earlier LLM partial is still running, queues the newest partial instead of dropping it.
        """
        text = partial_text.strip()
        if not self.cfg.agent.early_action_on_partial or not text:
            return {"status": "skipped", "reason": "disabled_or_empty"}

        # 1. Immediate overlay clear or app/site open.
        instant_cmd = match_instant_partial_prep(text) if allow_instant_match else None
        if instant_cmd is not None:
            sig = instant_cmd.raw.lower()
            if sig in self._early_instant_history:
                reason = "already_cleared" if instant_cmd.verb == "clear" else "already_opened"
                return {"status": "early_noop", "partial": text, "reason": reason}
            self._early_instant_history.add(sig)
            self._pending_partial_text = None
            if self._active_task is not None and not self._active_task.done() and self._state == "early_acting":
                await self.stop_current(reason="superseded_by_instant_partial")
            self.history.log_user_input(text, source="voice_partial")
            await self._emit("action.emit", step=1, raw=instant_cmd.raw, verb=instant_cmd.verb, args=instant_cmd.args)
            res = await self.executor.execute(instant_cmd, self._latest_frame)
            await self._emit("action.result", step=1, **res.to_dict())
            self.history.log_actions(1, instant_cmd.raw, [res])
            evicted = self.memory.append_user(
                f"[MODE: FAST_ACTION]\nTrigger: partial_speech (instant action)\n"
                f"Partial user speech: {text}",
                frame=None,
                tag="fast_partial_instant",
            )
            if evicted:
                st = self.memory.stats()
                self.history.log_eviction(st["evicted_turns"], st["kept_turns"], st["estimated_tokens"])
            self.memory.append_assistant(instant_cmd.raw, tag="fast_partial_instant_reply")
            self.last_action_finished_at = time.monotonic()
            # (what the system confirmed of it is the request's proof when the request turns
            # out to be just this: "open Calculator" then needs no verifier)
            self._early_done = (time.monotonic(), instant_cmd.verb, res.note if res.ok else "")
            self._early_target = str(instant_cmd.args.get("text", ""))
            print(f"[EARLY INSTANT] {res.elapsed_ms:.1f}ms -> {instant_cmd.raw}", flush=True)
            return {"status": "early_acted", "partial": text, "instant": True, "actions": [res.to_dict()]}

        if self.cfg.agent.speculate_on_speech:
            started = await self.speculate(text)
            return {"status": "speculating" if started else "skipped", "partial": text}

        # 2. If an earlier LLM partial is still in-flight, queue the newest partial so it fires right after
        if self._state == "early_acting" and self._active_task is not None and not self._active_task.done():
            self._pending_partial_text = text
            return {"status": "queued", "partial": text}

        if self._prefill_task is not None and not self._prefill_task.done():
            self._prefill_task.cancel()
            await asyncio.gather(self._prefill_task, return_exceptions=True)
            self._prefill_task = None
        if self._active_task is not None and not self._active_task.done():
            await self.stop_current(reason="superseded_by_partial_speech")

        self._cancel_event.clear()
        self._resume_event.set()
        self._pending_partial_text = None
        self._current_goal = f"[partial] {text}"
        self._state = "early_acting"
        self.history.log_user_input(text, source="voice_partial")
        self._active_task = asyncio.create_task(
            self._run_goal(text, source="voice_partial", early_partial=True)
        )
        if wait:
            return await self._active_task
        return {"status": "early_started", "partial": text}

    def _ingest_live_frame(self, frame: ScreenFrame, *, label: str) -> ScreenFrame:
        """Downscale, deduplicate, sequence, and archive a live stream frame consistently."""
        compact = self._downscale_frame(frame, self.cfg.agent.watch_max_edge)
        if self._latest_frame is not None and compact.jpeg_bytes == self._latest_frame.jpeg_bytes:
            return self._latest_frame
        self._frame_seq += 1
        sequenced = ScreenFrame(
            jpeg_bytes=compact.jpeg_bytes,
            width=compact.width,
            height=compact.height,
            seq=self._frame_seq,
            ts=compact.ts,
            mime_type=compact.mime_type,
        )
        saved = self.history.save_frame(sequenced, label=label)
        self._latest_frame = saved
        return saved

    def _drain_live_frames(self, *, label: str, min_ts: float | None = None) -> list[ScreenFrame]:
        """Archive and return all distinct queued live frames in chronological order."""
        if not self._live_stream_frames:
            return []
        raw_list = list(self._live_stream_frames)
        self._live_stream_frames.clear()
        if min_ts is not None:
            raw_list = [raw for raw in raw_list if raw.ts >= min_ts]
        archived: list[ScreenFrame] = []
        for raw in raw_list:
            prev_seq = self._frame_seq
            saved = self._ingest_live_frame(raw, label=label)
            if saved.seq != prev_seq or not archived:
                if not archived or saved.seq != archived[-1].seq:
                    archived.append(saved)
        return archived

    @classmethod
    def _sample_motion_frames(
        cls,
        frames: list[ScreenFrame],
        max_frames: int = 5,
    ) -> tuple[ScreenFrame | None, list[ScreenFrame]]:
        """Select up to `max_frames` chronological frames (`primary`, `extras`) for temporal motion grounding.

        Intermediate trajectory frames are compacted to 768px max-edge to minimize token overhead while
        keeping the final live frame at full resolution for exact pixel coordinate grounding.
        """
        if not frames:
            return None, []
        if len(frames) == 1 or max_frames <= 1:
            return frames[-1], []
        if len(frames) <= max_frames:
            picked = list(frames)
        else:
            indices = [round(i * (len(frames) - 1) / (max_frames - 1)) for i in range(max_frames)]
            seen: set[int] = set()
            picked = []
            for idx in indices:
                if idx not in seen:
                    seen.add(idx)
                    picked.append(frames[idx])
        # Compact intermediate trajectory frames to 640px max-edge (~4x fewer tokens & bytes)
        # while keeping the final live frame at full resolution for exact pixel coordinate grounding.
        compacted: list[ScreenFrame] = []
        for fr in picked[:-1]:
            c = cls._downscale_frame(fr, 640, jpeg_quality=50)
            compacted.append(
                ScreenFrame(
                    jpeg_bytes=c.jpeg_bytes,
                    width=c.width,
                    height=c.height,
                    seq=fr.seq,
                    ts=fr.ts,
                    mime_type=c.mime_type,
                    saved_path=fr.saved_path,
                )
            )
        compacted.append(picked[-1])
        return compacted[0], compacted[1:]

    def push_live_stream_update(
        self,
        *,
        speech: str | None = None,
        frame: ScreenFrame | None = None,
        change_ratio: float = 0.0,
    ) -> None:
        """Feed live incremental speech or visual screen changes directly into an active inference loop."""
        updated = False
        if speech and speech.strip():
            self._live_stream_notes.append(f"Live partial speech: {speech.strip()}")
            self._live_speech_event.set()
            updated = True
        if frame is not None:
            if not self._live_stream_frames or frame.jpeg_bytes != self._live_stream_frames[-1].jpeg_bytes:
                self._live_stream_frames.append(frame)
                if len(self._live_stream_frames) > 24:
                    self._live_stream_frames = self._live_stream_frames[-24:]
            if change_ratio > 0:
                self._live_stream_notes.append(f"Live screen changed ({change_ratio * 100:.1f}%, seq={frame.seq})")
            updated = True
        if len(self._live_stream_notes) > 8:
            self._live_stream_notes = self._live_stream_notes[-8:]
        if updated:
            self._live_stream_event.set()

    async def submit_screen_watch(
        self,
        frame: ScreenFrame,
        *,
        change_ratio: float = 0.0,
        wait: bool = False,
    ) -> dict[str, Any]:
        """Proactively inspect a significant screen change ONLY when idle and user is silent."""
        if not self.is_idle or self.vad.in_speech:
            return {"status": "skipped", "reason": "busy_or_speaking"}

        if self._prefill_task is not None and not self._prefill_task.done():
            self._prefill_task.cancel()
            await asyncio.gather(self._prefill_task, return_exceptions=True)
            self._prefill_task = None

        self._cancel_event.clear()
        self._resume_event.set()
        self._current_goal = "[proactive screen watch]"
        self._state = "watching"
        self._active_task = asyncio.create_task(
            self._run_goal(
                "Observe screen change and assist proactively only if needed",
                source="screen_watch",
                proactive_watch=True,
                watch_frame=frame,
                change_ratio=change_ratio,
            )
        )
        if wait:
            return await self._active_task
        return {"status": "watching", "change_ratio": round(change_ratio, 4)}

    def _schedule_background_prefill(self) -> None:
        """After model output finishes & window rolled over, warm-prefill the new compacted prefix in background."""
        if not self.cfg.context.prefill_on_rollover or not self.memory.needs_prefill:
            return
        if not hasattr(self.llm, "prefill_cache"):
            return
        if self._prefill_task is not None and not self._prefill_task.done():
            return

        async def _run_prefill() -> None:
            try:
                msgs = self.memory.messages()
                elapsed_ms = await self.llm.prefill_cache(msgs)  # type: ignore[attr-defined]
                self.memory.mark_prefilled(elapsed_ms)
                st = self.memory.stats()
                print(
                    f"[PREFILL] Warmed rolled-over prefix ({st['estimated_tokens']} est tokens, "
                    f"epoch={st['prefix_epoch']}) in {elapsed_ms:.1f}ms",
                    flush=True,
                )
                await self._emit("context.prefilled", elapsed_ms=round(elapsed_ms, 1), **st)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                print(f"[PREFILL WARN] {exc}", flush=True)

        self._prefill_task = asyncio.create_task(_run_prefill())

    @staticmethod
    def _visual_diff_ratio(prev_jpg: bytes | None, curr_jpg: bytes) -> float:
        """True changed-tile fraction (0.0..1.0) masking macOS menu bar & bottom Floating Bar."""
        if prev_jpg is None:
            return 1.0
        if prev_jpg == curr_jpg:
            return 0.0
        try:
            import numpy as np
            with Image.open(io.BytesIO(prev_jpg)) as im_a, Image.open(io.BytesIO(curr_jpg)) as im_b:
                a = np.asarray(im_a.convert("L").resize((64, 36), Image.Resampling.BILINEAR), dtype=np.int16)
                b = np.asarray(im_b.convert("L").resize((64, 36), Image.Resampling.BILINEAR), dtype=np.int16)
            diff = np.abs(a - b)
            diff[0, :] = 0  # mask menu-bar clock / network meter
            diff[int(36 * 0.76):, int(64 * 0.22):int(64 * 0.78)] = 0  # mask floating bar
            return float(np.count_nonzero(diff >= 15)) / float(35 * 64)
        except Exception:
            return 1.0

    # ------------------------------------------------------------ core loop
    async def _run_goal(
        self,
        goal: str,
        *,
        source: str,
        proactive_watch: bool = False,
        watch_frame: ScreenFrame | None = None,
        change_ratio: float = 0.0,
        early_partial: bool = False,
    ) -> dict[str, Any]:
        # Short utterances often reach final ASR without an intermediate partial.
        # Use the same clear grammar without needing a frame or model request.
        instant_clear = None if proactive_watch or early_partial else match_instant_clear(goal)
        if not instant_clear and not self._server_len_checked:
            self._server_len_checked = True
            if hasattr(self.llm, "detect_max_model_len"):
                srv_len = await self.llm.detect_max_model_len()  # type: ignore[attr-defined]
                eff = self.memory.set_server_max_model_len(srv_len)
                if srv_len is not None:
                    print(
                        f"[CONTEXT] Configured={self.cfg.context.max_tokens}, "
                        f"server_max_model_len={srv_len} -> effective_window={eff}",
                        flush=True,
                    )

        if not proactive_watch and not early_partial:
            self._tasks_processed += 1
            await self._emit("task.started", goal=goal, source=source)

        # Capture/prepare initial screenshot for this turn
        if instant_clear:
            initial_frame = None
        elif proactive_watch and watch_frame is not None:
            compact = self._downscale_frame(watch_frame, self.cfg.agent.watch_max_edge)
            self._frame_seq += 1
            compact = ScreenFrame(
                jpeg_bytes=compact.jpeg_bytes,
                width=compact.width,
                height=compact.height,
                seq=self._frame_seq,
                ts=compact.ts,
                mime_type=compact.mime_type,
            )
            initial_frame = self.history.save_frame(compact, label="watch")
            self._latest_frame = initial_frame
        elif early_partial:
            # Reuse the fresh cached frame (< 3.0s old) for zero synchronous capture latency and 100% KV-cache hit!
            # Only refresh when no frame exists yet or the cached frame is stale.
            fresh_needed = (
                self._latest_frame is None
                or (time.time() - self._latest_frame.ts) >= 3.0
            )
            initial_frame = self._latest_frame if not fresh_needed else await asyncio.to_thread(self._capture_if_enabled, "initial")
        elif self._frame_provider is not None or self.cfg.agent.auto_capture_screen or self._latest_frame is None:
            # If the user just had a fresh frame recorded (< 2.0s ago, e.g. from partial speech or live stream)
            # and the screen has NOT visually changed, reuse it to hit 100% KV cache without re-uploading a 200KB JPEG.
            if (
                source == "voice"
                and self._latest_frame is not None
                and self._last_visual_seq_seen == self._latest_frame.seq
                and (time.time() - self._latest_frame.ts) < 2.0
                and self._frame_provider is not None
            ):
                cand = await asyncio.to_thread(self._frame_provider, self._frame_seq + 1)
                if cand is not None and self._visual_diff_ratio(self._latest_frame.jpeg_bytes, cand.jpeg_bytes) < 0.015:
                    initial_frame = self._latest_frame
                else:
                    initial_frame = await asyncio.to_thread(self._capture_if_enabled, "initial")
            else:
                initial_frame = await asyncio.to_thread(self._capture_if_enabled, "initial")
        else:
            initial_frame = self._latest_frame

        # The screen as the model last saw it (the live watch feeds it every change): when the
        # screen has not changed since, that screenshot is not sent again, and the first
        # action costs only the request's words (0.1-0.2 s to first token against 0.6-0.9 s).
        marks: list[tuple[str, float]] = [("frame", time.perf_counter())]  # where the first step's time goes
        for _ in range(40):  # a priming under way (at most ~1 s): its frame is this request's
            if not self._priming:
                break
            await asyncio.sleep(0.025)
        spec: dict[str, Any] | None = None
        if not proactive_watch and not early_partial and not instant_clear:
            key = self._spoken(goal)
            if self._spec_task is not None and not self._spec_task.done():
                if self._spec_key == key:  # being worked out right now: a moment more
                    try:
                        await asyncio.wait_for(asyncio.shield(self._spec_task), timeout=1.5)
                    except Exception:
                        pass
                else:
                    self._spec_task.cancel()
            if (
                self._spec is not None and self._spec["key"] == key
                and self._spec["turns"] == len(self.memory._turns)
                and self._seen_frame is not None and self._spec["seq"] == self._seen_frame.seq
            ):
                spec = self._spec
            elif self._spec is not None and self._spec["key"] == key:
                print(f"[SPEC] not usable: turns {self._spec['turns']} -> {len(self.memory._turns)}, "
                      f"seq {self._spec['seq']} -> {self._seen_frame.seq if self._seen_frame else None}", flush=True)
            elif self._spec is not None:
                print(f"[SPEC] for other words: {self._spec['key']!r} vs {key!r}", flush=True)
            self._spec, self._spec_key = None, ""
        frame_seen = False
        if (
            not instant_clear and not proactive_watch and not early_partial
            and self._frame_provider is not None
            and self._seen_frame is not None
            and self.memory.has_frame(self._seen_frame.seq)
        ):
            cand = initial_frame if (initial_frame is not None and initial_frame.seq != self._seen_frame.seq) else None
            if cand is None:
                frame_seen = True
            else:
                like = cand
                if (
                    SkyDiveRuntime.direct_frame is not None
                    and (cand.width, cand.height) != (self._seen_frame.width, self._seen_frame.height)
                ):
                    # The screen the model saw was captured here; the request's frame comes from
                    # the app, one pixel row different in size. Compared with each other, an
                    # unchanged screen "moved" 2.4% (every sharp edge, shifted), and the step
                    # worked out ahead was dropped: 1.2 s lost on about half the requests.
                    # Like is compared with like.
                    try:
                        like = await asyncio.to_thread(SkyDiveRuntime.direct_frame, cand.seq)
                    except Exception:
                        like = cand
                moved = await asyncio.to_thread(self._visual_diff_ratio, self._seen_frame.jpeg_bytes, like.jpeg_bytes)
                frame_seen = moved < 0.012
                if not frame_seen:
                    print(f"[SPEC] the screen moved {moved * 100:.1f}% since seq={self._seen_frame.seq}: "
                          f"{'the step worked out ahead is dropped' if spec is not None else 'a new screenshot is sent'}", flush=True)
            if frame_seen:
                initial_frame = self._seen_frame
                self._latest_frame = self._seen_frame
        if not frame_seen:
            spec = None  # the screen moved on: what was worked out was for another screen
        marks.append(("spec", time.perf_counter()))
        carried = list(getattr(self, "_carried", []) or [])
        self._carried = []
        self._task_actions = []
        before = self._spoken(getattr(self, "_carried_goal", "") or "")
        if carried and not (before and self._spoken(goal).startswith(before)):
            carried = []  # (another request altogether, not the same sentence going on)
        self._carried_unused = list(carried)  # (until this task's first turn has told the model)
        if carried:
            spec = None  # (worked out without knowing what had already been done)

        step = 0
        said_in_task = False
        pending_reply: str | None = None  # held until the verifier agrees the task is done
        step_has_gui = False
        task_gui_verbs: list[str] = []
        task_proof: list[str] = []  # what the system confirmed of the task's actions
        report_only = False  # verified complete: only the sentence for the user is still owed
        claim_retried = False  # a "done" with nothing done was sent back to the fast model once
        noop_retried = False  # ... and so was a `noop` to words of plain command
        reply_owed = False  # one confirmed action was the whole request: the next turn is the sentence alone
        claim_unchecked = False  # the fast model said "done" having done nothing: to be checked
        last_shortcut = ""  # the command-key shortcut pressed last in this task
        last_confirmed = ""  # the action just carried out, if the system confirmed it
        last_proven = False  # the task's latest action was confirmed by the system
        all_proven = True  # ... and so was every action before it

        async def _reply_now(text: str, at_step: int) -> None:
            cmd = ActionCommand(verb="say", args={"text": text}, raw=f'say "{text}"')
            await self._emit("action.emit", step=at_step, raw=cmd.raw, verb=cmd.verb, args=cmd.args)
            res = await self.executor.execute(cmd, self._latest_frame)
            await self._emit("action.result", step=at_step, **res.to_dict())
            await self._emit("assistant.reply", step=at_step, source="fast", text=text)
            self.history.log_actions(at_step, cmd.raw, [res])
        burst_steps = 0
        all_steps: list[dict[str, Any]] = []
        burst_action_results: list[ActionResult] = []
        any_gui_executed_in_task = False
        any_overlay_executed_in_task = False
        active_plan = ""
        recalled_history = ""
        pending_fast_frame: ScreenFrame | None = None
        pending_fast_summary = ""
        post_action_stale_note = ""
        recent_signatures: list[str] = []
        consecutive_waits = 0
        from_reflect = False
        post_think_frames: list[ScreenFrame] = []
        final_status = "max_steps"
        acted_any = (not proactive_watch) and (not early_partial)

        def _detect_cycle(sigs: list[str]) -> int:
            """Return cycle length (1, 2, or 3) if recent actions are repeating/oscillating, else 0."""
            for k in (1, 2, 3):
                if len(sigs) >= 2 * k and sigs[-k:] == sigs[-2 * k : -k]:
                    return k
            return 0

        try:
            while step < self.cfg.agent.max_steps_per_task:
                if self._cancel_event.is_set():
                    final_status = "stopped"
                    break
                step += 1
                burst_steps += 1

                # ============================================================
                # (a) FAST NO-COT ACTION PHASE (Closed Loop):
                #     Appends a user turn onto the shared append-only 128K memory
                #     -> 100% KV-cache prefix hit in the `chat` tree.
                #     Streams tokens & executes actions line-by-line immediately,
                #     then receives the updated screenshot directly until it
                #     stops outputting actions (`done`/`noop`/empty) or hits
                #     `fast_burst_max_steps`!
                # ============================================================
                attach_frame: ScreenFrame | None = None
                attach_extra_frames: list[ScreenFrame] = []
                had_live_motion = False
                pin_turn = False

                def _res_note(fr: ScreenFrame | None) -> str:
                    if fr is None:
                        return ""
                    if self.cfg.agent.coord_space == "pixel":
                        return f"Screenshot resolution: {fr.width}x{fr.height} pixels (X in 0..{fr.width}, Y in 0..{fr.height}).\n"
                    return "Coordinates: normalized 0..1000.\n"

                if step == 1 and instant_clear:
                    fast_user_text = f"[MODE: FAST_ACTION]\nUser request ({source}): {goal}"
                elif step == 1 and early_partial:
                    attach_frame = initial_frame
                    if (  # the primed screen is already in the history: not sent again
                        self._seen_frame is not None and initial_frame is not None
                        and initial_frame.seq == self._seen_frame.seq
                        and self.memory.has_frame(self._seen_frame.seq)
                    ):
                        attach_frame = None
                    pin_turn = False
                    fast_user_text = (
                        f"[MODE: FAST_ACTION]\n"
                        f"Timestamp: {format_ts()}\n"
                        f"Trigger: partial_speech (live streaming audio + screen — user is still speaking)\n"
                        f"Partial utterance so far: {goal}\n"
                        f"{_res_note(attach_frame)}"
                        "Evaluate the live partial speech together with the current screen and ongoing conversation. "
                        "If a preparation is clearly warranted right now, emit ONE reversible prep action "
                        "(`open_app`, `open_url`, `scroll`, `click`); never `say`: the reply waits for the whole sentence. "
                        "Emit `noop` if still incomplete, nothing needs action yet, or the intent is destructive/irreversible."
                    )
                elif step == 1 and proactive_watch:
                    attach_frame = initial_frame
                    pin_turn = False
                    fast_user_text = (
                        f"[MODE: FAST_ACTION]\n"
                        f"Timestamp: {format_ts()}\n"
                        f"Trigger: proactive_screen_change (changed_area={change_ratio * 100:.1f}%)\n"
                        f"{_res_note(attach_frame)}"
                        "The screen visually changed while you are observing live. Compare this new screenshot against the previous screenshot(s) in the conversation.\n"
                        "If the user asked you to monitor, watch, or report/narrate screen changes (or if an active interaction/condition calls for a response), immediately report what changed via `say \"...\"` (plus `done`) or take ONE action; output `noop` ONLY when no watch/narration is active and no proactive assistance is needed."
                    )
                elif step == 1 and not self._initial_frame_recorded:
                    attach_frame = initial_frame
                    pin_turn = True
                    self._initial_frame_recorded = True
                    frame_info = (
                        f"Initial screenshot seq={attach_frame.seq} captured at {attach_frame.ts_str} "
                        f"(archived in {self.history.history_path})."
                        if attach_frame is not None
                        else f"History archived in {self.history.history_path}."
                    )
                    fast_user_text = (
                        f"[MODE: FAST_ACTION]\n"
                        f"Timestamp: {format_ts()}\n"
                        f"User request ({source}): {goal}\n"
                        f"{frame_info}\n"
                        f"{_res_note(attach_frame)}"
                        f"Step: {step}/{self.cfg.agent.max_steps_per_task}\n"
                        + _FAST_OUTPUT
                    )
                elif step == 1:
                    attach_frame = None if frame_seen else initial_frame
                    fast_user_text = spec["text"] if spec is not None else self._request_turn(
                        goal, source,
                        initial_frame.seq if frame_seen and initial_frame is not None else None,
                        attach_frame,
                    )
                elif not from_reflect and reply_owed:
                    # The request was one thing, its one action is done and the system itself
                    # confirmed it: only the sentence for the user is owed. Asked for in text
                    # alone (no new screenshot to read: about a second less before the reply).
                    reply_owed = False
                    pending_fast_frame = None
                    fast_user_text = (
                        f"[MODE: FAST_ACTION]\n"
                        f"Goal: {goal}\n"
                        f"Previous action: {pending_fast_summary}\n"
                        "The system itself confirmed that this action took effect, and it is all the request asked for. "
                        "Write only: done \"one short sentence for the user, in the language of their request, saying what was done\""
                    )
                    pending_fast_summary = ""
                elif not from_reflect:
                    # Fast closed-loop continuation: feed the freshly captured post-action screenshot
                    # AND any chronological motion frames + live audio updates that arrived AFTER it!
                    live_frames = self._drain_live_frames(
                        label=f"live_step_{step}",
                        min_ts=pending_fast_frame.ts if pending_fast_frame is not None else None,
                    )
                    if pending_fast_frame is not None:
                        live_frames = [fr for fr in live_frames if fr.seq != pending_fast_frame.seq]
                        live_frames.append(pending_fast_frame)
                        live_frames.sort(key=lambda fr: (fr.ts, fr.seq))
                    pending_fast_frame = None
                    motion_note = ""
                    if len(live_frames) >= 2:
                        had_live_motion = True
                        attach_frame, attach_extra_frames = self._sample_motion_frames(live_frames, max_frames=5)
                        shown_frames = ([attach_frame] if attach_frame else []) + attach_extra_frames
                        seq_desc = " -> ".join(f"seq={f.seq}@{f.ts_str}" for f in shown_frames)
                        motion_note = (
                            f"Motion sequence attached ({len(shown_frames)} chronological frames: {seq_desc}; "
                            "the last attached image is the current live screen).\n"
                        )
                    elif len(live_frames) == 1:
                        attach_frame = live_frames[0]
                    else:
                        attach_frame = None
                    stream_notes = ""
                    if self._live_stream_notes:
                        stream_notes = "Live stream updates:\n- " + "\n- ".join(self._live_stream_notes) + "\n"
                        self._live_stream_notes.clear()
                    self._live_speech_event.clear()
                    plan_line = f"Active plan from planner: {active_plan}\n" if active_plan else ""
                    res_frame = attach_extra_frames[-1] if attach_extra_frames else attach_frame
                    fast_user_text = (
                        f"[MODE: FAST_ACTION]\n"
                        f"Timestamp: {format_ts()}\n"
                        f"Goal: {goal}\n"
                        f"{_res_note(res_frame)}"
                        f"Step: {step}/{self.cfg.agent.max_steps_per_task} (fast {burst_steps}/{self.cfg.agent.fast_burst_max_steps})\n"
                        f"Previous action: {pending_fast_summary}\n"
                        f"{motion_note}"
                        f"{post_action_stale_note}{stream_notes}"
                        f"{plan_line}"
                        "Inspect the latest screenshot and stream updates. If complete, emit `done \"brief summary\"`. "
                        + _FAST_OUTPUT
                    )
                    pending_fast_summary = ""
                else:
                    # Previous reflect turn already appended the pre-think screenshot & JSON plan.
                    # If the screen kept changing in real time while planning, attach up to 3 chronological
                    # post-think frames ending with the freshest live frame!
                    from_reflect = False
                    for fresh in self._drain_live_frames(label=f"after_think_{step}"):
                        if not post_think_frames or fresh.seq != post_think_frames[-1].seq:
                            post_think_frames.append(fresh)
                    think_update_note = ""
                    if post_think_frames:
                        had_live_motion = len(post_think_frames) >= 2
                        attach_frame, attach_extra_frames = self._sample_motion_frames(post_think_frames, max_frames=5)
                        seq_span = (
                            f"seq={post_think_frames[0].seq}..{post_think_frames[-1].seq}"
                            if len(post_think_frames) > 1
                            else f"seq={post_think_frames[-1].seq}"
                        )
                        think_update_note = (
                            f"Live screen updated while planning ({len(post_think_frames)} frame(s) archived: {seq_span}). "
                            "Verify the latest live screenshot below before acting (re-ground coordinates or adapt if the scene moved).\n"
                        )
                        post_think_frames = []
                    stream_notes = ""
                    if self._live_stream_notes:
                        stream_notes = "Live stream updates during planning:\n- " + "\n- ".join(self._live_stream_notes) + "\n"
                        self._live_stream_notes.clear()
                    self._live_speech_event.clear()
                    recall_block = (
                        f"\nRecalled excerpts from {self.history.history_path}:\n{recalled_history}\n"
                        if recalled_history
                        else "\n"
                    )
                    res_frame = attach_extra_frames[-1] if attach_extra_frames else attach_frame
                    fast_user_text = (
                        f"[MODE: FAST_ACTION]\n"
                        f"Timestamp: {format_ts()}\n"
                        f"Goal: {goal}\n"
                        f"{_res_note(res_frame)}"
                        f"Step: {step}/{self.cfg.agent.max_steps_per_task}\n"
                        f"{think_update_note}"
                        f"{post_action_stale_note}{stream_notes}"
                        f"Execute the planner's next_action_plan: {active_plan}"
                        f"{recall_block}"
                        + _FAST_OUTPUT
                    )
                    recalled_history = ""

                latest_attached = attach_extra_frames[-1] if attach_extra_frames else attach_frame
                if latest_attached is not None:
                    self._last_visual_seq_seen = latest_attached.seq
                    self._seen_frame = latest_attached
                post_action_stale_note = ""
                self._step_actions = []  # (the step before is in the history by now)
                if step == 1 and carried:
                    fast_user_text += (
                        "\nAlready carried out a moment ago, while the first part of this same request was being "
                        "handled (it took effect; do NOT do it again, go on from there): " + "; ".join(carried)
                    )
                    carried = []
                    self._carried_unused = []
                evicted_fast = self.memory.append_user(
                    fast_user_text,
                    frame=attach_frame,
                    extra_frames=attach_extra_frames or None,
                    tag="initial_fast_action" if pin_turn else f"fast_prompt_step_{step}",
                    pinned=pin_turn,
                    verbatim=(step == 1 and spec is not None),
                )
                if evicted_fast:
                    st = self.memory.stats()
                    self.history.log_eviction(st["evicted_turns"], st["kept_turns"], st["estimated_tokens"])

                action_messages = self.memory.messages()

                parser = LineActionParser()
                raw_chunks: list[str] = []
                step_results: list[ActionResult] = []
                cmd_queue: asyncio.Queue[ActionCommand | None] = asyncio.Queue()

                async def executor_worker() -> None:
                    nonlocal last_shortcut, last_confirmed, pending_reply, said_in_task
                    while True:
                        cmd = await cmd_queue.get()
                        if cmd is None:
                            return
                        if marks:
                            marks.append(("got", time.perf_counter()))
                        if not self._resume_event.is_set():
                            try:
                                await asyncio.wait_for(self._resume_event.wait(), timeout=6.0)
                            except TimeoutError:
                                self._resume_event.set()
                        if self._cancel_event.is_set():
                            continue
                        if (
                            cmd.verb in ("say", "done") and source == "voice" and not proactive_watch and not early_partial
                            and str(cmd.args.get("text", "")).strip() and not self.room_busy()
                        ):
                            # The user is still speaking (the rest of the same sentence, as a
                            # rule): the reply waits for them. If what they say is joined to
                            # this request, the task restarts and this reply is never given
                            # ("Wikipedia is open." was said in the middle of "open Wikipedia,
                            # search for Beijing, then tell me what the first paragraph says").
                            waited = time.monotonic()
                            while (
                                (getattr(self, "user_speaking", False)
                                 or time.monotonic() - getattr(self, "user_spoke_at", 0.0) < 0.45)
                                and time.monotonic() - waited < 4.0 and not self._cancel_event.is_set()
                            ):
                                await asyncio.sleep(0.05)
                            if self._cancel_event.is_set():
                                continue
                        if early_partial and cmd.verb.lower() not in _EARLY_PARTIAL_SAFE_VERBS:
                            res = ActionResult(
                                command=cmd,
                                ok=True,
                                error="deferred_until_final_speech",
                                elapsed_ms=0.0,
                                simulated=True,
                            )
                            step_results.append(res)
                            continue
                        changed = any(
                            r.ok and (
                                r.command.verb in ("open_app", "open_url", "close_tab", "select_tab", "menu")
                                or (r.command.verb == "type_in" and r.command.args.get("enter"))
                                or (r.command.verb in ("press", "hotkey") and [str(k).lower() for k in r.command.args.get("keys") or []] in (["enter"], ["return"]))
                            )
                            for r in step_results
                        )
                        if changed and cmd.verb not in ("say", "done", "noop", "escalate", "wait"):
                            # "After anything that changes what is on screen, stop and look":
                            # what the model wrote after it in the same turn (a stray cmd+v, a
                            # second close) was written blind, and is not run.
                            res = ActionResult(
                                command=cmd, ok=True, simulated=True,
                                note="not run: the screen had just changed; look at the new screenshot first",
                            )
                            step_results.append(res)
                            await self._emit("action.result", step=step, **res.to_dict())
                            continue
                        shortcut = "+".join(str(k).lower() for k in cmd.args.get("keys") or []) if cmd.verb in ("press", "hotkey") else ""
                        if shortcut and "cmd" in shortcut and shortcut == last_shortcut:
                            # The same command-key shortcut twice running: the second undoes or
                            # doubles the first (Finder's Documents was "not shown" after two).
                            res = ActionResult(
                                command=cmd, ok=False,
                                error=f"{shortcut} was pressed a moment ago: it is not pressed again. Look at the screen: "
                                      "if it did what was wanted go on (or `done`); if not, use the menu bar with click_text",
                            )
                            step_results.append(res)
                            await self._emit("action.result", step=step, **res.to_dict())
                            continue
                        if cmd.verb == "menu" and cmd.raw.strip() == last_confirmed:
                            # The same menu command again right after the system confirmed it
                            # took effect: not run a second time, and no failure either.
                            res = ActionResult(
                                command=cmd, ok=True, simulated=True,
                                note="not run: this was already done a moment ago and the system confirmed it; `done` if that completes the request",
                            )
                            step_results.append(res)
                            await self._emit("action.result", step=step, **res.to_dict())
                            continue
                        if shortcut:
                            last_shortcut = shortcut
                        elif cmd.verb not in ("say", "done", "noop", "wait"):
                            last_shortcut = ""
                        if (
                            cmd.verb == "close_tab"
                            and ("close_tab" in task_gui_verbs or any(r.command.verb == "close_tab" and r.ok for r in step_results))
                            and not self._several(goal)
                        ):
                            # One tab was asked for. After a correction the fast model once
                            # closed three in a row.
                            res = ActionResult(
                                command=cmd, ok=False,
                                error="a tab has already been closed for this request, which asked for one: no more are closed",
                            )
                            step_results.append(res)
                            await self._emit("action.result", step=step, **res.to_dict())
                            continue
                        if any(not r.ok for r in step_results) and cmd.verb not in ("say", "escalate"):
                            # What follows a failure in the same turn was written without knowing
                            # of it ("type" failed, yet "press enter" and "done" went ahead).
                            continue
                        if marks:
                            marks.append(("guards", time.perf_counter()))
                        await self._emit("action.emit", step=step, raw=cmd.raw, verb=cmd.verb, args=cmd.args)
                        if marks:
                            marks.append(("emit", time.perf_counter()))
                        if cmd.verb == "wait":
                            # Event-driven interruptible wait:
                            # - Wakes immediately (<1ms) when live speech arrives.
                            # - For visual animations, collects a compact multi-frame motion burst rather than aborting on 1 frame.
                            t_w0 = time.perf_counter()
                            wait_ms = max(50, min(int(cmd.args.get("ms", 500)), 2500))
                            if not self._live_speech_event.is_set() and not self._cancel_event.is_set():
                                if not self._live_stream_frames and not self._live_stream_notes:
                                    self._live_stream_event.clear()
                                    try:
                                        await asyncio.wait_for(self._live_stream_event.wait(), timeout=wait_ms / 1000.0)
                                    except TimeoutError:
                                        pass
                                    # If woken by visual motion (not speech), allow up to 180ms coalesce to capture trajectory frames
                                    rem_s = (wait_ms / 1000.0) - (time.perf_counter() - t_w0)
                                    if not self._live_speech_event.is_set() and self._live_stream_frames and rem_s > 0.04:
                                        try:
                                            await asyncio.wait_for(self._live_speech_event.wait(), timeout=min(0.18, rem_s))
                                        except TimeoutError:
                                            pass
                                elif self._live_stream_frames:
                                    # Ongoing continuous animation: observe up to min(wait_ms, 550ms), waking instantly on speech
                                    try:
                                        await asyncio.wait_for(self._live_speech_event.wait(), timeout=min(wait_ms, 550) / 1000.0)
                                    except TimeoutError:
                                        pass
                            res = ActionResult(
                                command=cmd,
                                ok=True,
                                elapsed_ms=(time.perf_counter() - t_w0) * 1000.0,
                            )
                        else:
                            if marks:
                                marks.append(("execute", time.perf_counter()))
                                print("[TIMING] first action after the frame: " + ", ".join(
                                    f"{name} +{(t - marks[i][1]) * 1000:.0f} ms" for i, (name, t) in enumerate(marks[1:])),
                                    flush=True)
                                marks.clear()
                            res = await self._execute_tracked(cmd, self._latest_frame)
                            times = self._times(goal) if cmd.verb == "scroll" else 1
                            if (
                                res.ok and times > 1 and "scroll" not in task_gui_verbs
                                and not any(r.command.verb == "scroll" for r in step_results)
                            ):
                                # "Scroll down twice": the same scroll again, here, as many times
                                # as was asked (the fast model takes a turn and a screenshot for
                                # each, three seconds apiece, whatever it is told).
                                done_times = 1
                                for _ in range(times - 1):
                                    again = await self._execute_tracked(cmd, self._latest_frame)
                                    if not again.ok:
                                        break
                                    done_times += 1
                                import dataclasses as _dc
                                res = _dc.replace(res, note=(res.note or "verified: scrolled") + (
                                    f" ({done_times} times, as the request asked: do not scroll again)"))
                        if cmd.verb not in ("say", "done", "noop", "wait"):
                            last_confirmed = cmd.raw.strip() if (res.ok and (res.note or "").startswith("verified")) else ""
                            if not res.ok and pending_reply is not None:
                                # The sentence written in the same turn as an action that then
                                # failed was written blind ("已往下滚动。" stood, and was said,
                                # after the scroll had moved nothing and the model had corrected
                                # itself): it is dropped, and the next turn's sentence stands.
                                pending_reply = None
                                said_in_task = False
                        step_results.append(res)
                        await self._emit("action.result", step=step, **res.to_dict())
                        if cmd.verb == "say" and str(cmd.args.get("text", "")).strip():
                            await self._emit("assistant.reply", step=step, source="fast", text=str(cmd.args["text"]).strip())

                worker = asyncio.create_task(executor_worker())
                try:
                    if step == 1 and instant_clear:
                        raw_chunks.append(instant_clear.raw)
                        cmd_queue.put_nowait(instant_clear)
                    else:
                        said_lines: set[str] = set()

                        def _enqueue(cmd: ActionCommand) -> None:
                            nonlocal said_in_task, pending_reply, step_has_gui, claim_unchecked
                            if cmd.verb in ("say", "done") and cmd.raw.strip() in said_lines:
                                return  # (the same sentence written again in one turn: once is enough)
                            if cmd.verb in ("say", "done"):
                                said_lines.add(cmd.raw.strip())
                            if cmd.verb not in ("say", "done", "noop", "escalate", "wait", *_OVERLAY_VERBS):
                                step_has_gui = True
                            # A task that touched the screen says nothing until the verifier has
                            # looked: "searched for X" was once announced over an empty search box.
                            hold = (bool(task_gui_verbs) or step_has_gui) and not early_partial and not proactive_watch
                            if cmd.verb == "noop" and source == "voice" and not proactive_watch:
                                self._unaddressed_at = time.monotonic()  # talk that was not for the assistant
                                self.note_room_talk()
                            if (
                                cmd.verb == "say" and source == "voice" and not proactive_watch and not hold
                                and (time.monotonic() - getattr(self, "_unaddressed_at", 0.0) < 300.0 or self.room_busy())
                                and re.search(r"[?？]\s*$", str(cmd.args.get("text", "")).strip())
                            ):
                                # In the middle of talk that is not for the assistant (the words
                                # just before were not), words it cannot place are more of the
                                # same: it does not break in with a question. ("看一下我多肉",
                                # said to a pet, was answered "我在屏幕上没看到多肉植物…你是想让我…吗？")
                                self._unaddressed_at = time.monotonic()
                                cmd_queue.put_nowait(ActionCommand(verb="noop", args={}, raw="noop"))
                                return
                            if (
                                cmd.verb in ("say", "done") and source == "voice" and not proactive_watch and not hold
                                and not report_only and not task_gui_verbs
                                and str(cmd.args.get("text", "")).strip()
                                and not (self._commands(goal) or self._question_to_me(goal)
                                         or getattr(self, "_taken_up", False))
                            ):
                                # Words that neither ask nor tell the assistant anything are not
                                # answered: it does not join a conversation. (Just after a start,
                                # with nothing yet known of the room, it replied four times to
                                # two people talking about moving house: "嗯嗯，听起来…你最后是
                                # 怎么想的呀？")
                                self._unaddressed_at = time.monotonic()
                                self.note_room_talk()
                                cmd_queue.put_nowait(ActionCommand(verb="noop", args={}, raw="noop"))
                                return
                            if cmd.verb == "say":
                                said_in_task = True
                                if hold:
                                    pending_reply = str(cmd.args.get("text", "")).strip() or pending_reply
                                    return
                            elif (
                                cmd.verb == "done" and not said_in_task and not early_partial
                                and str(cmd.args.get("text", "")).strip().lower() not in ("", "answered", "watching", "not for me")
                            ):
                                # `done "..."` is the reply the user sees and hears
                                said_in_task = True
                                text = str(cmd.args["text"]).strip()
                                if hold:
                                    pending_reply = text
                                elif source in ("voice", "text", "ws_text") and not proactive_watch and not report_only:
                                    # "Done: ..." with nothing done in this task: a claim, not
                                    # an answer (answers come by `say`). It is held and checked:
                                    # "closed the previous tab" was once said with no action.
                                    if re.fullmatch(
                                        r"(?:(?:好的?|收到|已?确认|明白了?|了解|知道了|没问题|嗯+|我等着|我在听?呢?|在的|等你|不急|请说|请讲|你说|ok(?:ay)?|got it|understood|noted|sure|alright|roger|i'?ll wait|take your time)[，,。.!！~\s]*)+",
                                        text, re.IGNORECASE,
                                    ):
                                        # A bare acknowledgment of words that asked for nothing
                                        # ("I'm in.", said to someone else in the room, was
                                        # answered "好的，收到。" after a check by the verifier):
                                        # the same as `noop`, and nothing is said.
                                        said_in_task = False
                                        cmd_queue.put_nowait(ActionCommand(verb="noop", args={}, raw="noop"))
                                        return
                                    pending_reply = text
                                    claim_unchecked = True
                                else:
                                    cmd_queue.put_nowait(ActionCommand(verb="say", args={"text": text}, raw=f'say "{text}"'))
                            cmd_queue.put_nowait(cmd)

                        async def _ahead():  # the step worked out before the sentence was over
                            yield spec["raw"]

                        if step == 1:
                            marks.append(("stream", time.perf_counter()))
                        stream = _ahead() if (step == 1 and spec is not None) else self.llm.stream_fast_action(action_messages)
                        async for delta in stream:
                            if self._cancel_event.is_set():
                                break
                            raw_chunks.append(delta)
                            for cmd in parser.feed(delta):
                                _enqueue(cmd)
                        if not self._cancel_event.is_set():
                            for cmd in parser.flush():
                                _enqueue(cmd)
                    cmd_queue.put_nowait(None)
                    await worker
                except BaseException:
                    worker.cancel()
                    await asyncio.gather(worker, return_exceptions=True)
                    # Lossless interrupt commit: record already-executed lines so KV cache & action state stay intact!
                    executed_lines = [r.command.raw for r in step_results]
                    partial_reply = (
                        "\n".join(executed_lines) + "\n# interrupted by user"
                        if executed_lines
                        else "# interrupted by user before any action executed"
                    )
                    self.history.log_actions(step, partial_reply, step_results, ttft_ms=self.llm.last_ttft_ms)
                    self.memory.append_assistant(partial_reply, tag=f"fast_interrupted_step_{step}")
                    raise

                if self._cancel_event.is_set():
                    final_status = "stopped"
                    break

                fast_usage = {} if instant_clear and step == 1 else dict(self.llm.last_usage)
                ttft_ms = 0.0 if instant_clear and step == 1 else self.llm.last_ttft_ms
                self.memory.record_usage(fast_usage)
                raw_action_text = "".join(raw_chunks).strip() or "noop"
                self.history.log_actions(step, raw_action_text, step_results, ttft_ms=ttft_ms)

                # Pure append of fast-action assistant reply -> keeps prefix 100% intact for low-think reflector!
                self.memory.append_assistant(raw_action_text, tag=f"fast_reply_step_{step}")

                # Early partial-speech speculative step: execute at most 1 safe prep action,
                # capture the updated post-action frame, and return immediately without slow reflection.
                if early_partial:
                    executed_safe = [
                        r for r in step_results
                        if r.command.verb.lower() in _EARLY_PARTIAL_SAFE_VERBS
                        and r.command.verb.lower() != "noop"
                        and not r.error
                    ]
                    if executed_safe:
                        acted_any = True
                        if any(r.command.verb not in _OVERLAY_VERBS for r in executed_safe):
                            if self.cfg.agent.post_action_settle_ms > 0 and not self.cfg.agent.dry_run:
                                await asyncio.sleep(self.cfg.agent.post_action_settle_ms / 1000.0)
                            if all(r.command.verb == "wait" for r in executed_safe):
                                self._capture_if_enabled("after_early_action")
                            else:
                                await self._capture_post_action_frame(
                                    "after_early_action",
                                    fresh_after=time.time(),
                                )
                        final_status = "early_acted"
                    else:
                        final_status = "early_noop"
                    all_steps.append({
                        "step": step,
                        "fast_ttft_ms": round(ttft_ms, 1) if ttft_ms is not None else None,
                        "fast_usage": fast_usage,
                        "actions": [r.to_dict() for r in step_results],
                        "reflection": None,
                    })
                    break

                # Proactive screen watch returning `noop` silently stores the screen frame in 128K memory
                # and skips the slow reflector completely (zero UI flicker, zero extra latency).
                has_real_action = any(r.command.verb != "noop" for r in step_results)
                if proactive_watch and step == 1 and not has_real_action:
                    final_status = "noop"
                    all_steps.append({
                        "step": step,
                        "fast_ttft_ms": round(ttft_ms, 1) if ttft_ms is not None else None,
                        "fast_usage": fast_usage,
                        "actions": [r.to_dict() for r in step_results],
                        "reflection": None,
                    })
                    break

                if proactive_watch and step == 1 and has_real_action:
                    acted_any = True
                    self._state = "running"
                    self._tasks_processed += 1
                    first_summary = next((r.command.raw for r in step_results if r.command.verb != "noop"), "Proactive assist")
                    await self._emit("task.started", goal=f"[Proactive] {first_summary[:80]}", source="screen_watch")

                had_gui_action = any(
                    r.command.verb not in ("say", "done", "noop", "escalate", *_OVERLAY_VERBS) for r in step_results
                )
                had_overlay = any(r.command.verb in _OVERLAY_VERBS for r in step_results)
                any_overlay_executed_in_task |= had_overlay
                is_pure_wait = bool(step_results) and all(r.command.verb == "wait" for r in step_results)
                fast_escalated = any(r.command.verb == "escalate" for r in step_results)
                if had_gui_action:
                    any_gui_executed_in_task = True
                task_gui_verbs.extend(
                    r.command.verb for r in step_results
                    if r.command.verb not in ("say", "done", "noop", "escalate", "wait", *_OVERLAY_VERBS)
                    and not r.note.startswith("not run:")
                )
                acted_now = [
                    r for r in step_results
                    if r.command.verb not in ("say", "done", "noop", "escalate", "wait", *_OVERLAY_VERBS)
                    and not r.note.startswith("not run:")
                ]
                if acted_now:
                    last_proven = acted_now[-1].ok and (
                        acted_now[-1].note.startswith("verified:") or self._numbered(goal, acted_now[-1].note))
                    # (an action that was refused or found nothing to act on did nothing: it is
                    # not one of the request's actions, and the next one stands on its own)
                    all_proven = all_proven and all(
                        (a.note or "").startswith("verified") for a in acted_now if a.ok)
                task_proof.extend(
                    r.note for r in step_results
                    if r.note.startswith("verified:")
                    or (r.note.startswith("verified-current:") and self._this_one(goal))
                    or (r.note.startswith("verified-previous:") and self._previous_one(goal))
                    or (r.note.startswith(("verified-tab", "verified-current", "verified-previous")) and self._numbered(goal, r.note))
                )
                if had_gui_action and not is_pure_wait and self.cfg.agent.post_action_settle_ms > 0 and not self.cfg.agent.dry_run:
                    await asyncio.sleep(self.cfg.agent.post_action_settle_ms / 1000.0)

                post_frame: ScreenFrame | None = None
                post_frame_fresh = True
                if had_gui_action and not (is_pure_wait and self._live_stream_frames):
                    if is_pure_wait:
                        post_frame = self._capture_if_enabled(f"after_step_{step}")
                    else:
                        post_frame, post_frame_fresh = await self._capture_post_action_frame(
                            f"after_step_{step}",
                            fresh_after=time.time(),
                        )
                if had_gui_action and not is_pure_wait and not post_frame_fresh:
                    post_action_stale_note = (
                        "IMPORTANT: the post-action screenshot above could NOT be confirmed as fresh "
                        "(screen stream lagged behind your last action). Do NOT blindly repeat a toggle action "
                        "such as pressing space or clicking play/pause; emit `wait 600` and re-check first.\n"
                    )
                marker_pt: tuple[int, int] | None = None
                if post_frame is not None and had_gui_action and not is_pure_wait:
                    post_frame, marker_pt = self._annotate_pointer_marker(
                        post_frame,
                        step_results,
                        coord_space=self.cfg.agent.coord_space,
                    )
                burst_action_results.extend(step_results)
                step_has_gui = False
                if pending_reply and any(r.command.verb == "escalate" for r in step_results) and not any(
                    r.command.verb == "done" for r in step_results
                ):
                    await _reply_now(pending_reply, step)  # a word before handing over ("Checking...")
                    pending_reply = None

                step_signature = "|".join(r.command.raw.strip().lower() for r in step_results)
                if is_pure_wait:
                    # Consecutive `wait` steps are normal when observing live motion; allow extended fast observation
                    # while frames are actively changing so slow reflection never interrupts mid-animation.
                    consecutive_waits += 1
                    cycle_len = 0
                    active_motion_now = had_live_motion or bool(self._live_stream_frames) or (attach_frame is not None and step > 1)
                    wait_cap = 16 if (had_live_motion or bool(self._live_stream_frames)) else 8
                    repeated_same_action = consecutive_waits >= wait_cap
                    if active_motion_now and burst_steps >= self.cfg.agent.fast_burst_max_steps - 1 and consecutive_waits < wait_cap:
                        burst_steps = max(1, self.cfg.agent.fast_burst_max_steps - 2)
                else:
                    consecutive_waits = 0
                    if had_gui_action and step_signature:
                        recent_signatures.append(step_signature)
                        if len(recent_signatures) > 8:
                            recent_signatures = recent_signatures[-8:]
                    cycle_len = _detect_cycle(recent_signatures) if had_gui_action else 0
                    repeated_same_action = cycle_len > 0
                    if (
                        repeated_same_action and cycle_len == 1 and len(recent_signatures) >= 2
                        and recent_signatures[-1].startswith("scroll ")
                        and (len(recent_signatures) < 3 or recent_signatures[-3] != recent_signatures[-1])
                    ):
                        # The same scroll twice running is how "scroll down twice" (or "a bit
                        # more") is done, not a loop: three in a row is.
                        repeated_same_action = False
                        cycle_len = 0

                fast_emitted_done = any(r.command.verb == "done" for r in step_results)
                # A first step that is whole in itself (opened something, closed or chose a tab,
                # wrote into a field, scrolled) goes straight to the verifier, which also words
                # the reply: the fast model's extra turn only to say "done" cost 2.5 s before
                # the 2.5-3 s of checking could even begin.
                straight_to_verifier = (
                    self.cfg.agent.reflect_mode.lower() == "auto"
                    and not fast_emitted_done and had_gui_action
                    # (a request with several parts is left to run: asking after its first
                    # step cost a 3 s plan that the next step did not need)
                    and self._one_thing(goal)
                    and not any(
                        r.note.startswith("verified:")
                        or (r.note.startswith("verified-current:") and self._this_one(goal))
                        or (r.note.startswith("verified-previous:") and self._previous_one(goal))
                    or (r.note.startswith(("verified-tab", "verified-current", "verified-previous")) and self._numbered(goal, r.note))
                        for r in step_results
                    )
                    # the task's first action, whichever step it came in
                    and len(task_gui_verbs) == sum(
                        1 for r in step_results
                        if r.command.verb not in ("say", "done", "noop", "escalate", "wait", *_OVERLAY_VERBS)
                    )
                    and not proactive_watch and not early_partial
                    and all(r.ok for r in step_results)
                    and all(
                        r.command.verb in ("open_app", "open_url", "close_tab", "select_tab", "type_in", "press", "scroll", "say", "menu")
                        for r in step_results
                    )
                )
                fast_stopped = (
                    (not step_results)
                    or fast_emitted_done
                    or straight_to_verifier
                    or fast_escalated
                    or (not had_gui_action)
                    or repeated_same_action
                    or (burst_steps >= max(1, self.cfg.agent.fast_burst_max_steps))
                    or (step >= self.cfg.agent.max_steps_per_task)
                )

                claim_again = (
                    claim_unchecked and not task_gui_verbs and not claim_retried and pending_reply is not None
                    # (not when the request's action was taken while it was spoken: that is no bare claim)
                    and not (getattr(self, "_early_done", None) and time.monotonic() - self._early_done[0] < 12.0
                             and self._early_done[2].startswith("verified:"))
                    and not fast_escalated and step < self.cfg.agent.max_steps_per_task
                )
                noop_again = (
                    source == "voice" and not proactive_watch and not early_partial and not noop_retried
                    and bool(step_results) and all(r.command.verb == "noop" for r in step_results)
                    and not task_gui_verbs and self._commands(goal)
                    and step < self.cfg.agent.max_steps_per_task
                )
                if noop_again:
                    # `noop` to plain words of command ("打开 Safari", with Safari already in
                    # front, was met with silence in the user's session): asked once more, to
                    # act or to say that it is already so.
                    noop_retried = True
                    fast_stopped = False
                    claim_again = True  # (the same path: another fast turn with a note)
                    step_results = [r for r in step_results if r.command.verb != "noop"]
                if claim_again:
                    # "Done" with nothing done. Before the verifier is asked (three seconds),
                    # the fast model is told so and asked once more (one): it then acts, or
                    # says again that nothing is needed, and only that goes to the verifier.
                    claim_retried = True
                    claim_unchecked = False
                    pending_reply = None
                    said_in_task = False
                    fast_stopped = False
                if not fast_stopped:
                    # Keep running in the ultra-fast no-CoT closed loop until Fast finishes, loops, or hits burst cap!
                    pending_fast_frame = post_frame
                    summary = "; ".join(
                        f"{r.command.raw} -> {'OK' if r.ok else f'ERR({r.error})'}" + (f" [{r.note}]" if r.note else "") for r in step_results
                    )
                    if noop_again:
                        summary = (
                            "your `noop` was NOT accepted: these words are a direct request to you. If what they ask "
                            "is already so on the screen, say so in one `done` sentence (in the user's language); if not, carry it out now"
                        )
                    elif claim_again:
                        summary = (
                            "your `done` was NOT accepted: no action has been taken for this request yet, so nothing "
                            "on the screen has changed. Look at the State line and the screenshot: if the request is "
                            "not yet true on the screen, emit the action for it now; only if it already is, `done` again"
                        )
                    if marker_pt is not None:
                        summary += f" (red crosshair marks exact landing point {marker_pt[0]}, {marker_pt[1]})"
                    pending_fast_summary = summary
                    reply_owed = (
                        self.cfg.agent.reflect_mode.lower() == "auto"
                        and source in ("voice", "text", "ws_text") and not proactive_watch
                        and self._one_thing(goal) and len(task_gui_verbs) == 1 and bool(task_proof)
                        and all(r.ok for r in step_results) and not said_in_task
                        and not self._asks(goal)
                    )
                    if self._asks(goal) and source in ("voice", "text", "ws_text") and not proactive_watch:
                        # A question is not answered by the search for it ("已在维基百科搜索…" to
                        # "北京的人口是多少"): the next turn reads the answer off the new screen.
                        pending_fast_summary += (
                            ". The user's request is a QUESTION: it is not finished by this action. Read the answer off "
                            "the new screenshot and give it: done \"the answer, in the user's language\" (scroll or open a "
                            "result first if the answer is not yet visible)"
                        )
                    from_reflect = False
                    all_steps.append({
                        "step": step,
                        "fast_ttft_ms": round(ttft_ms, 1) if ttft_ms is not None else None,
                        "fast_usage": fast_usage,
                        "actions": [r.to_dict() for r in step_results],
                        "reflection": None,
                    })
                    continue

                # Smart reflection policy:
                #   - A successful overlay-only turn is complete even in always-reflect mode.
                #   - For ANY task that executed GUI actions (or had errors/loops/empty stop), ALWAYS call
                #     the Slow Planner/Verifier once the fast loop stops so complex tasks never end prematurely!
                had_error = any(not r.ok for r in burst_action_results)
                hit_burst_cap = (burst_steps >= max(1, self.cfg.agent.fast_burst_max_steps)) and not fast_emitted_done
                empty_stop = not step_results
                # Speech that asks for nothing (other people, thinking aloud) gets `noop`: no reply.
                fast_gave_up_noop = (not has_real_action) and (not proactive_watch) and source != "voice"
                # "auto": whatever touched the GUI goes to the verifier; the reply is already out.
                # A task of one action that the system itself confirmed ("verified: ..." on its
                # result: the app is in front, the browser shows the site, the page scrolled)
                # is not sent to the verifier. One action only: "open Finder and show my
                # Documents" ended at "opened Finder" when two were let through unchecked.
                # Failures that changed nothing on the screen (a name not found, a shortcut
                # refused, a tab that is not there) do not by themselves call for the verifier
                # when what was then done is confirmed by the system.
                failed_harmlessly = all(
                    r.ok or r.command.verb in ("click_text", "menu", "select_tab", "close_tab", "press", "hotkey", "type_in")
                    for r in burst_action_results
                ) and sum(1 for r in burst_action_results if not r.ok) <= 1
                early = getattr(self, "_early_done", None)
                self._early_done = None
                if (early and time.monotonic() - early[0] < 12.0 and early[2].startswith("verified:")
                        and source in ("voice", "text", "ws_text") and not proactive_watch
                        and not task_gui_verbs and self._one_thing(goal)):
                    # the request's one action was taken while it was being spoken (an app or a
                    # site opened at once), outside this task's own steps
                    task_gui_verbs.append(early[1])
                    task_proof.append(early[2])
                    last_proven = True
                trivial = (
                    self.cfg.agent.reflect_mode.lower() == "auto"
                    and len(task_gui_verbs) == 1
                    and bool(task_proof)
                    and source in ("voice", "text", "ws_text")
                    and self._one_thing(goal)
                ) or (
                    # two or three actions whose last one the system confirmed, for a request
                    # of at most two parts ("open Finder, show Documents": Go, then Documents,
                    # and the window is titled Documents)
                    self.cfg.agent.reflect_mode.lower() == "auto"
                    and 1 <= len(task_gui_verbs) <= 3
                    # (an app merely opened is the first half of such a request, not its end)
                    and not (len(task_gui_verbs) == 1 and task_gui_verbs[0] in ("open_app", "open_url"))
                    and last_proven
                    and all_proven
                    and source in ("voice", "text", "ws_text")
                    and self._parts(goal) <= 2
                    and failed_harmlessly
                ) or (
                    # three parts, and at least as many actions as parts, every one of them
                    # confirmed by the system ("open Wikipedia, search for X, then scroll down
                    # twice": the site opened, the search shown, the page scrolled)
                    self.cfg.agent.reflect_mode.lower() == "auto"
                    and self._parts(goal) == 3 and 3 <= len(task_gui_verbs) <= 5
                    and last_proven and all_proven
                    and source in ("voice", "text", "ws_text")
                    and all(r.ok for r in burst_action_results)
                )
                trivial = trivial and not self._asks(goal)  # (an answer is checked: it must be on the screen)
                if trivial and len(task_gui_verbs) == 1 and task_gui_verbs[0] in ("open_app", "open_url"):
                    opened = next((r for r in reversed(burst_action_results)
                                   if r.command.verb == task_gui_verbs[0]), None)
                    target = str(opened.command.args.get("text", "")) if opened is not None else str(
                        (getattr(self, "_early_target", "") or ""))
                    if target and not self._names(goal, task_gui_verbs[0], target):
                        trivial = False  # (opened, but is it what was asked for? the verifier says)
                needs_reflect = (
                    self.cfg.agent.reflect_mode.lower() == "always"
                    or (any_gui_executed_in_task and not trivial)
                    or fast_escalated
                    or fast_gave_up_noop
                    or (had_error and not trivial)
                    or repeated_same_action
                    or hit_burst_cap
                    or empty_stop
                )

                # ScreenCaptureKit excludes our HUD, so the reflector cannot verify it visually.
                if (
                    any_overlay_executed_in_task
                    and not any_gui_executed_in_task
                    and not had_error
                    and not fast_escalated
                    and (fast_emitted_done or (not had_gui_action and had_overlay))
                ):
                    needs_reflect = False

                # Proactive screen-watch pure commentary (`say` without GUI clicks/errors/escalate)
                # finishes in fast mode immediately so continuous live narration ("watch & speak") stays fluid.
                if (
                    proactive_watch
                    and has_real_action
                    and not any_gui_executed_in_task
                    and not had_error
                    and not fast_escalated
                ):
                    needs_reflect = False

                if claim_unchecked and not task_gui_verbs:
                    needs_reflect = True
                    try:
                        # ... unless the system itself can say that what was asked for is already
                        # so (the app in front, the folder shown): "it is already like that"
                        # then needs no second opinion.
                        if SkyDiveRuntime.already_true is not None and await asyncio.to_thread(
                                SkyDiveRuntime.already_true, goal):
                            needs_reflect = False
                    except Exception:
                        pass
                if report_only:
                    needs_reflect = False  # (already verified: this turn only words the reply)
                if not needs_reflect:
                    if pending_reply:
                        await _reply_now(pending_reply, step)
                        pending_reply = None
                    all_steps.append({
                        "step": step,
                        "fast_ttft_ms": round(ttft_ms, 1) if ttft_ms is not None else None,
                        "fast_usage": fast_usage,
                        "actions": [r.to_dict() for r in step_results],
                        "reflection": None,
                    })
                    final_status = "completed"
                    break

                # ============================================================
                # (b) POST-BURST LOW-THINK PLANNER & VERIFIER PHASE:
                #     Verifies completion quality and produces an ordered
                #     milestone plan that persists across the next fast burst!
                #     Records changed live frames in background while thinking
                #     so real-time dynamic apps/games have ZERO visual blind spots.
                # ============================================================
                if cycle_len > 0:
                    loop_note = (
                        f"Fast executor entered a {cycle_len}-step repeating loop ({' -> '.join(recent_signatures[-cycle_len:])}). "
                        "Abandon this failing sequence and choose a completely different strategy toward the main goal."
                    )
                elif consecutive_waits >= 6:
                    loop_note = (
                        f"Fast executor waited {consecutive_waits} consecutive steps without acting. "
                        "Check the latest screen state and decide whether to act now or conclude."
                    )
                elif claim_unchecked and not task_gui_verbs:
                    loop_note = (
                        "The fast executor reported the request as done WITHOUT performing any action in this task. "
                        "Check the State line and the screenshot: if what the user asked for is not already the case, set "
                        "task_completed=false and plan the action; only if it truly is already so, set task_completed=true."
                    )
                elif straight_to_verifier:
                    loop_note = (
                        "The fast executor has acted once and has not reported yet. If that completes the user's goal, set "
                        "task_completed=true and put in next_action_plan exactly one line `say \"one short sentence telling the user what was done\"` "
                        "in the language of the user's request. If more is needed, plan the remaining steps as usual."
                    )
                    loop_note = "NOTE: " + loop_note
                elif fast_gave_up_noop:
                    loop_note = (
                        "Fast executor emitted `noop` without answering or acting on the user's direct request. "
                        "Do not leave a user request unanswered: set task_completed=false, should_continue=true, and instruct the fast executor to reply via `say \"...\"` + `done` or perform the requested action."
                    )
                elif not said_in_task and not pending_reply and source in ("voice", "text", "ws_text") and not proactive_watch:
                    # The fast executor stopped without its sentence for the user (its burst of
                    # steps ran out): the verifier supplies it with its verdict, which saves
                    # the extra fast turn (about two seconds) that was spent on only that.
                    loop_note = (
                        "NOTE: The fast executor has acted and has not reported to the user yet. If the user's goal is complete, set "
                        "task_completed=true and put in next_action_plan exactly one line `say \"one short sentence telling the user what was done\"` "
                        "in the language of the user's request. If more is needed, plan the remaining steps as usual."
                    )
                else:
                    loop_note = ""
                if (
                    loop_note and "`say" not in loop_note and not said_in_task and not pending_reply
                    and source in ("voice", "text", "ws_text") and not proactive_watch
                ):
                    # (whatever else the note says: e.g. "scroll down twice" reads as a repeated action)
                    loop_note += (
                        " The user has not been told anything yet: if the goal is in fact complete, set task_completed=true and put in "
                        "next_action_plan exactly one line `say \"one short sentence telling the user what was done\"` in the language of the user's request."
                    )

                if post_frame is None and self._live_stream_frames:
                    drained_pre_reflect = self._drain_live_frames(label=f"pre_reflect_{step}")
                    if drained_pre_reflect:
                        post_frame = drained_pre_reflect[-1]

                think_captured_frames: list[ScreenFrame] = []
                think_stop = asyncio.Event()

                async def _record_frames_during_think() -> None:
                    interval_s = max(0.18, self.cfg.agent.think_frame_interval_ms / 1000.0)
                    last_raw_bytes: bytes | None = self._latest_frame.jpeg_bytes if self._latest_frame is not None else None
                    while not think_stop.is_set() and not self._cancel_event.is_set():
                        if not self._live_stream_frames:
                            self._live_stream_event.clear()
                            try:
                                await asyncio.wait_for(self._live_stream_event.wait(), timeout=interval_s)
                            except TimeoutError:
                                pass
                        if think_stop.is_set() or self._cancel_event.is_set():
                            break
                        candidates: list[ScreenFrame] = []
                        if self._live_stream_frames:
                            candidates.extend(self._live_stream_frames)
                            self._live_stream_frames.clear()
                        elif self._frame_provider is not None:
                            try:
                                cand = await asyncio.to_thread(self._frame_provider, self._frame_seq + 1)
                                if cand is not None:
                                    candidates.append(cand)
                            except Exception:
                                pass
                        for cand in candidates:
                            if cand.jpeg_bytes == last_raw_bytes:
                                continue
                            ratio = await asyncio.to_thread(self._visual_diff_ratio, last_raw_bytes, cand.jpeg_bytes)
                            if ratio < 0.015:
                                continue
                            last_raw_bytes = cand.jpeg_bytes
                            prev_seq = self._frame_seq
                            saved = self._ingest_live_frame(cand, label="during_think")
                            if saved.seq != prev_seq:
                                think_captured_frames.append(saved)

                think_recorder = asyncio.create_task(_record_frames_during_think())
                try:
                    await self._emit("reflection.started", step=step)
                    report = await self.reflector.evaluate(
                        goal=goal,
                        step=step,
                        action_results=burst_action_results,
                        memory=self.memory,
                        post_action_frame=post_frame,
                        history_path=str(self.history.history_path),
                        loop_note=loop_note,
                        frame_warning=post_action_stale_note,
                        history_bounds=self.history.time_bounds(),
                        session_index=self.history.session_index(),
                    )
                    burst_action_results = []
                    burst_steps = 0
                    recent_signatures.clear()
                    consecutive_waits = 0
                    from_reflect = True
                    if report.evicted_before_call:
                        st = self.memory.stats()
                        self.history.log_eviction(st["evicted_turns"], st["kept_turns"], st["estimated_tokens"])

                    decision = report.decision
                    self._last_reflection = decision
                    self.history.log_reflection(
                        step,
                        decision,
                        elapsed_ms=report.elapsed_ms,
                        reasoning_preview=report.reasoning_content,
                    )

                    # Slow-model tool loop: supports BOTH interval history recall (actions + screenshots)
                    # AND controlled local bash execution (`run_bash ...`), strictly Append-Only for 100% KV hit.
                    tool_rounds = 0
                    max_tool_rounds = max(1, int(self.cfg.agent.slow_max_tool_rounds))
                    while decision.should_continue and tool_rounds < max_tool_rounds:
                        recall_req = parse_recall_directive(decision.next_action_plan)
                        bash_cmd = (
                            parse_bash_directive(decision.next_action_plan)
                            if (recall_req is None and self.cfg.agent.allow_slow_bash)
                            else None
                        )
                        if recall_req is None and bash_cmd is None:
                            break
                        tool_rounds += 1
                        if recall_req is not None:
                            await self._emit("history.recalling", step=step, request=decision.next_action_plan[:80])
                            recalled = self.history.recall_window(
                                recall_req["start"],
                                recall_req["end"],
                                last_seconds=recall_req["last_seconds"],
                                keyword=recall_req["keyword"],
                                range_kind=recall_req.get("range_kind"),
                                range_start=recall_req.get("range_start"),
                                range_end=recall_req.get("range_end"),
                            )
                            self.history.log_recall(recalled)
                            await self._emit(
                                "history.recalled",
                                step=step,
                                range=recalled.range_desc or f"{recalled.start_ts_str}..{recalled.end_ts_str}",
                                keyword=recalled.keyword,
                                matched_lines=recalled.total_matched_lines,
                                attached_frames=len(recalled.frames),
                            )
                            report = await self.reflector.evaluate_with_recall(
                                goal=goal,
                                step=step,
                                memory=self.memory,
                                recalled=recalled,
                                history_path=str(self.history.history_path),
                                recall_index=tool_rounds,
                            )
                        else:
                            assert bash_cmd is not None
                            await self._emit("bash.started", step=step, command=bash_cmd)
                            bash_res = await run_safe_bash(
                                bash_cmd,
                                cwd=self.history.session_dir,
                                timeout_s=self.cfg.agent.slow_bash_timeout_s,
                            )
                            self.history.log_bash(
                                bash_res.command,
                                exit_code=bash_res.exit_code,
                                elapsed_ms=bash_res.elapsed_ms,
                                stdout=bash_res.stdout,
                                stderr=bash_res.stderr,
                                blocked=bash_res.blocked,
                            )
                            await self._emit(
                                "bash.result",
                                step=step,
                                command=bash_res.command,
                                exit_code=bash_res.exit_code,
                                blocked=bash_res.blocked,
                                timed_out=bash_res.timed_out,
                                elapsed_ms=round(bash_res.elapsed_ms, 1),
                            )
                            report = await self.reflector.evaluate_with_bash(
                                goal=goal,
                                step=step,
                                memory=self.memory,
                                bash_result=bash_res,
                                tool_index=tool_rounds,
                            )
                        if report.evicted_before_call:
                            st = self.memory.stats()
                            self.history.log_eviction(st["evicted_turns"], st["kept_turns"], st["estimated_tokens"])
                        decision = report.decision
                        self._last_reflection = decision
                        self.history.log_reflection(
                            step,
                            decision,
                            elapsed_ms=report.elapsed_ms,
                            reasoning_preview=report.reasoning_content,
                        )
                finally:
                    think_stop.set()
                    think_recorder.cancel()
                    await asyncio.gather(think_recorder, return_exceptions=True)

                # Grab any final post-think frames if the screen actually changed meaningfully while thinking
                if self._live_stream_frames:
                    for saved_end in self._drain_live_frames(label="during_think"):
                        if not think_captured_frames or saved_end.seq != think_captured_frames[-1].seq:
                            think_captured_frames.append(saved_end)
                elif self._frame_provider is not None and not decision.task_completed and decision.should_continue:
                    try:
                        end_cand = await asyncio.to_thread(self._frame_provider, self._frame_seq + 1)
                    except Exception:
                        end_cand = None
                    if end_cand is not None:
                        prev_b = (think_captured_frames[-1] if think_captured_frames else self._latest_frame)
                        ratio = await asyncio.to_thread(
                            self._visual_diff_ratio,
                            prev_b.jpeg_bytes if prev_b is not None else None,
                            end_cand.jpeg_bytes,
                        )
                        if ratio >= 0.015:
                            prev_seq = self._frame_seq
                            saved_end = self._ingest_live_frame(end_cand, label="during_think")
                            if saved_end.seq != prev_seq:
                                think_captured_frames.append(saved_end)
                post_think_frames = think_captured_frames

                ctx_stats = self.memory.stats()
                await self._emit(
                    "reflection.json",
                    step=step,
                    decision=decision.model_dump(),
                    elapsed_ms=round(report.elapsed_ms, 1),
                    usage=report.usage,
                    has_reasoning=bool(report.reasoning_content),
                )
                await self._emit("context.stats", **ctx_stats)

                all_steps.append({
                    "step": step,
                    "fast_ttft_ms": round(ttft_ms, 1) if ttft_ms is not None else None,
                    "fast_usage": fast_usage,
                    "actions": [r.to_dict() for r in step_results],
                    "reflection": decision.model_dump(),
                    "reflection_elapsed_ms": round(report.elapsed_ms, 1),
                    "reflection_usage": report.usage,
                })

                only_reply = re.fullmatch(
                    # `say "…"` or `done "…"`, alone or as `say "…" then done "…"`
                    r"\s*(?:\d+[.)]\s*)?`?(?:done|say)\s+[\"“](.+?)[\"”]`?"
                    r"(?:[\s,，;；。.]*(?:then|and|and then|然后|并|再|\d+[.)])?\s*`?done(?:\s+[\"“][^\"”]*[\"”])?`?)?\s*[.。]?\s*",
                    decision.next_action_plan or "", re.S)
                if not decision.task_completed and only_reply:
                    # (also when the fast executor had a sentence of its own waiting: the
                    # verifier's is the one that was checked against the screen. Three rounds
                    # went by on "北京的人口是多少" with the answer in every verdict.)
                    pending_reply = None
                    # "Not complete; next: done "…"": everything was done, only the sentence
                    # for the user is owed. It is given now (another fast turn and a second
                    # check cost four seconds for nothing).
                    decision.task_completed = True
                    decision.should_continue = False
                    decision.next_action_plan = ""
                    await _reply_now(only_reply.group(1).strip(), step)
                    said_in_task = True
                if decision.task_completed and pending_reply:
                    await _reply_now(pending_reply, step)  # verified: now the user is told
                    pending_reply = None
                elif not decision.task_completed and pending_reply:
                    pending_reply = None  # not done after all: the fast model will report again
                    said_in_task = False
                if decision.task_completed:
                    # If the slow model returned `task_completed=true` WITH a user-facing `say "..."` in
                    # `next_action_plan` (e.g. right after `run_bash` or `recall_history`), deliver that
                    # bubble directly to the user so the answer is never silently dropped!
                    plan_txt = (decision.next_action_plan or "").strip()
                    if plan_txt:
                        say_cmd = parse_action_line(plan_txt.splitlines()[0])
                        if say_cmd is not None and say_cmd.verb == "say" and say_cmd.args.get("text"):
                            say_text = str(say_cmd.args["text"])
                            await self._emit("assistant.reply", step=step, text=say_text)
                            await self._emit("action.emit", step=step, raw=say_cmd.raw, verb=say_cmd.verb, args=say_cmd.args)
                            say_res = await self.executor.execute(say_cmd, post_frame or initial_frame)
                            await self._emit("action.result", step=step, **say_res.to_dict())
                            self.history.log_actions(step, say_cmd.raw, [say_res])
                            said_in_task = True
                    if not said_in_task and not report_only and not proactive_watch and step < self.cfg.agent.max_steps_per_task:
                        # Checked and complete, but nobody has told the user: one more fast
                        # turn only to word it (the verifier sometimes leaves its `say` out,
                        # and the task then ended in silence).
                        report_only = True
                        active_plan = (
                            "The verifier confirmed the goal is complete. Do nothing more on screen: emit only "
                            "`done \"one short sentence telling the user what was done\"` in the language of the user's request."
                        )
                        continue
                    final_status = "completed"
                    break
                if not decision.should_continue:
                    why = (decision.next_action_plan or "").strip()
                    if (
                        why and source in ("voice", "text", "ws_text") and not proactive_watch
                        and not re.match(r"\s*(?:\d+[.)]\s*)?`?[a-z_]+\b", why)  # (words for the user, not a command)
                    ):
                        # "It cannot be done, and here is why" is the answer: the user is told
                        # (asked to go back on a page with no history, the verifier explained
                        # that to nobody, and the request ended in silence).
                        await _reply_now(why[:160], step)
                    final_status = "paused"
                    break
                active_plan = decision.next_action_plan

            # Once model output stops, proactively rollover if >= idle watermark & warm-prefill KV cache!
            if final_status != "stopped":
                llm_url = getattr(getattr(self.llm, "cfg", None), "base_url", "") or ""
                is_public_wan = bool(llm_url) and not llm_url.startswith(("http://127.0.0.1", "http://localhost", "http://[::1]"))
                if (
                    is_public_wan
                    and not getattr(self.llm, "_dedup_enabled", False)
                    and not early_partial
                    and not proactive_watch
                    and self.memory.stats()["attached_images"] > 6
                ):
                    self.memory.prune_old_images(keep_recent_frames=3)
                if self.memory.should_idle_rollover():
                    if self.memory.rollover_for_prefill():
                        st = self.memory.stats()
                        self.history.log_eviction(st["evicted_turns"], st["kept_turns"], st["estimated_tokens"])
                self._schedule_background_prefill()

            result = {
                "status": final_status,
                "goal": goal,
                "history_file": str(self.history.history_path),
                "steps": all_steps,
                "last_reflection": self._last_reflection.model_dump() if self._last_reflection else None,
                "context": self.memory.stats(),
            }
            if acted_any:
                await self._emit("task.completed", status=final_status, goal=goal, total_steps=step)
            return result
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            await self._emit("error", message=str(exc), goal=goal, step=step)
            if acted_any:
                await self._emit("task.completed", status="error", goal=goal, total_steps=step)
            return {
                "status": "error",
                "goal": goal,
                "error": str(exc),
                "history_file": str(self.history.history_path),
                "steps": all_steps,
                "context": self.memory.stats(),
            }
        finally:
            if acted_any:
                self.last_action_finished_at = time.monotonic()
            self.last_task_acted = bool(task_gui_verbs) or said_in_task
            self._state = "idle"
            if acted_any and not early_partial and not self._cancel_event.is_set():
                # The screen as the task left it goes into the cache now, not when the user
                # next opens their mouth: a short request was over before that had finished.
                async def _prime_after() -> None:
                    await asyncio.sleep(0.05)
                    if self.is_idle:
                        await self.prime_frame()
                asyncio.create_task(_prime_after())
            self._current_goal = None
            queued = self._pending_partial_text
            if early_partial and queued and not self._cancel_event.is_set():
                self._pending_partial_text = None
                asyncio.create_task(self.submit_partial_speech(queued, wait=False))

    async def aclose(self) -> None:
        if self._prefill_task is not None and not self._prefill_task.done():
            self._prefill_task.cancel()
            await asyncio.gather(self._prefill_task, return_exceptions=True)
            self._prefill_task = None
        await self.stop_current(reason="shutdown")
        if self._owns_llm:
            if hasattr(self.llm, "aclose"):
                await self.llm.aclose()
        elif hasattr(self.llm, "release_remote_session"):
            await self.llm.release_remote_session()  # type: ignore[attr-defined]
        if self._owns_asr and hasattr(self.asr, "aclose"):
            await self.asr.aclose()  # type: ignore[attr-defined]
