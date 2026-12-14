"""데이터 수집 도구: 버튼으로 DX1 MQTT 토픽을 폴더에 모으고, 이상을 만든 시각을 labels.txt에 남긴다.

설계: docs/superpowers/specs/2026-11-19-data-recorder-design.md
실행: tools/데이터수집.bat (또는 uv run --no-sync python tools/data_recorder.py)
"""
from __future__ import annotations

import json
import threading
import time
import uuid
from collections import deque
from datetime import datetime
from pathlib import Path

DEFAULT_HOST = "192.168.250.200"
DEFAULT_PORT = 1883
TOPICS = ("dx1/AxisData", "dx1/ProcStart", "dx1/SenData", "dx1/TaktTime")
QOS = 1
SAVE_ROOT = Path(r"C:\WORK\10. Jetson\JSONData")
PROC_TAG = "NX5_ProcStart:U{}_ProcStart"
PROCESSES = 11
SETTINGS_PATH = Path.home() / ".jetson_data_recorder.json"
LABEL_FILE = "labels.txt"
RATE_SECONDS = 5.0          # 초당 메시지 수를 계산하는 구간
SILENT_SECONDS = 10.0       # 이 시간 넘게 안 들어온 토픽은 경고
CONNECT_TIMEOUT = 8.0
_BAD_CHARS = set('<>:"/\\|?*')


class RecorderError(Exception):
    pass


def file_name(topic: str) -> str:
    return f"DX_{topic.rsplit('/', 1)[-1]}.json"


def check_folder(root, folder: str) -> Path:
    """수집할 폴더 경로를 돌려준다. 이름이 잘못됐거나 이미 데이터가 있으면 RecorderError."""
    name = (folder or "").strip()
    if not name:
        raise RecorderError("폴더명을 입력하세요.")
    if name in (".", "..") or any(c in _BAD_CHARS for c in name):
        raise RecorderError('폴더명에 \\ / : * ? " < > | 는 쓸 수 없습니다.')
    path = Path(root) / name
    if path.exists():
        existing = [p.name for p in path.iterdir() if p.suffix in (".json", ".jsonl")]
        if existing:
            raise RecorderError(f"'{name}' 폴더에 이미 데이터가 있습니다({', '.join(existing)}). 다른 폴더명을 쓰세요.")
    return path


class ProcessTracker:
    """ProcStart 메시지로 수집 시작 후의 사이클(공정 0이 켜진 횟수)과 마지막으로 켜진 공정을 센다.
    분석 코드(process_scores)와 같게, 처음 본 값이 켜져 있으면 그때 켜진 것으로 본다."""

    def __init__(self) -> None:
        self.cycle = 0
        self.process = None
        self.data_time = None   # 마지막으로 받은 ProcStart 레코드의 DX1 timestamp (원문 그대로)
        self._on = [False] * PROCESSES

    def feed(self, payload: bytes) -> None:
        try:
            records = json.loads(payload).get("records", [])
        except (ValueError, AttributeError):
            return
        if not isinstance(records, list):
            return
        for record in records:
            if not isinstance(record, dict):
                continue
            stamp = record.get("timestamp")
            if isinstance(stamp, str) and stamp.strip():
                self.data_time = stamp.strip()
            for n in range(PROCESSES):
                value = record.get(PROC_TAG.format(n))
                if not isinstance(value, (int, float)):
                    continue
                on = value >= 0.5
                if on and not self._on[n]:
                    if n == 0:
                        self.cycle += 1
                    self.process = n
                self._on[n] = on


class Session:
    """수집 한 번. 토픽별 파일에 payload를 한 줄씩 쓰고, labels.txt에 시작/이상/정지를 남긴다."""

    def __init__(self, root, folder: str, clock=time.monotonic, now=None) -> None:
        self.path = check_folder(root, folder)
        self.path.mkdir(parents=True, exist_ok=True)
        self._clock = clock
        self._now = now or (lambda: datetime.now().astimezone())
        self._lock = threading.Lock()
        self._files: dict = {}
        self._times = {t: deque() for t in TOPICS}
        self._last = {}
        self.started = clock()
        self.messages = 0
        self.tracker = ProcessTracker()
        self._append_label("시작")

    def write(self, topic: str, payload: bytes) -> None:
        line = payload.replace(b"\r", b"").replace(b"\n", b" ") + b"\n"
        with self._lock:
            f = self._files.get(topic)
            if f is None:
                f = self._files[topic] = open(self.path / file_name(topic), "ab")
            f.write(line)
            f.flush()
            self.messages += 1
            t = self._clock()
            self._times.setdefault(topic, deque()).append(t)
            self._last[topic] = t
            if topic.endswith("/ProcStart"):
                self.tracker.feed(payload)

    def label(self, text: str):
        text = " ".join((text or "").split())
        if not text:
            return None
        with self._lock:
            process = "-" if self.tracker.process is None else self.tracker.process
            return self._append_label(f"사이클 {self.tracker.cycle}\t공정 {process}\t{text}")

    def stats(self) -> dict:
        with self._lock:
            now = self._clock()
            rates, silent = {}, []
            for topic, times in self._times.items():
                while times and times[0] <= now - RATE_SECONDS:
                    times.popleft()
                rates[topic] = len(times) / min(RATE_SECONDS, max(now - self.started, 1e-9))
                if now - self._last.get(topic, self.started) > SILENT_SECONDS:
                    silent.append(topic)
            return {
                "seconds": now - self.started, "messages": self.messages, "rates": rates,
                "silent": silent, "cycle": self.tracker.cycle, "process": self.tracker.process,
            }

    def close(self) -> str:
        with self._lock:
            for f in self._files.values():
                f.close()
            self._files.clear()
            return self._append_label(f"정지 (메시지 {self.messages}개)")

    def _append_label(self, text: str) -> str:
        # PC 시각과 함께, 그 순간 받은 마지막 데이터의 DX1 시각을 남긴다.
        # 분석은 DX1 시각(데이터와 같은 시계)으로 맞추므로 PC와 DX1 시계가 달라도 영향이 없다.
        stamp = self._now().isoformat(timespec="milliseconds")
        line = f"{stamp}\tDX1 {self.tracker.data_time or '-'}\t{text}"
        with open(self.path / LABEL_FILE, "a", encoding="utf-8") as f:
            f.write(line + "\n")
        return line


def keep_awake(on: bool) -> None:
    """수집하는 동안 Windows가 절전 모드로 들어가지 않게 한다(화면 꺼짐은 막지 않음).
    절전에 들어가면 브로커와 수집이 같이 멈춰 그동안의 데이터가 빠진다. 화면 스레드에서 부른다."""
    try:
        import ctypes
        es_continuous, es_system_required = 0x80000000, 0x00000001
        flags = es_continuous | (es_system_required if on else 0)
        ctypes.windll.kernel32.SetThreadExecutionState(flags)
    except (AttributeError, OSError):   # Windows가 아니면 할 일 없음
        pass


def load_settings(path=SETTINGS_PATH) -> dict:
    settings = {"host": DEFAULT_HOST, "port": DEFAULT_PORT, "folder": ""}
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if isinstance(data, dict):
            if isinstance(data.get("host"), str) and data["host"].strip():
                settings["host"] = data["host"].strip()
            if isinstance(data.get("port"), int):
                settings["port"] = data["port"]
            if isinstance(data.get("folder"), str):
                settings["folder"] = data["folder"]
    except (OSError, ValueError):
        pass
    return settings


def save_settings(path, settings: dict) -> None:
    try:
        Path(path).write_text(json.dumps(settings, ensure_ascii=False), encoding="utf-8")
    except OSError:
        pass


# ---------------------------------------------------------------- 화면 ----

class App:
    def __init__(self) -> None:
        import tkinter as tk
        from tkinter import messagebox

        self.tk, self.messagebox = tk, messagebox
        self.root = tk.Tk()
        self.root.title("DX1 데이터 수집")
        self.root.resizable(False, False)
        self.settings = load_settings()
        self.session = None
        self.client = None
        self.connected = False
        self.connect_started = None
        self.pending = None          # (host, port, folder) 연결을 기다리는 중
        self.lock = threading.Lock()

        font = ("맑은 고딕", 10)
        pad = {"padx": 6, "pady": 4}
        top = tk.Frame(self.root)
        top.pack(fill="x", **pad)
        tk.Label(top, text="브로커", font=font).grid(row=0, column=0, sticky="w")
        self.host = tk.Entry(top, width=18, font=font)
        self.host.insert(0, self.settings["host"])
        self.host.grid(row=0, column=1, sticky="w")
        tk.Label(top, text="포트", font=font).grid(row=0, column=2, sticky="w", padx=(8, 0))
        self.port = tk.Entry(top, width=6, font=font)
        self.port.insert(0, str(self.settings["port"]))
        self.port.grid(row=0, column=3, sticky="w")

        tk.Label(top, text="폴더명", font=font).grid(row=1, column=0, sticky="w", pady=(6, 0))
        self.folder = tk.Entry(top, width=28, font=font)
        self.folder.insert(0, self.settings["folder"])
        self.folder.grid(row=1, column=1, columnspan=3, sticky="w", pady=(6, 0))
        self.start_btn = tk.Button(top, text="시작", width=8, font=font, command=self.start)
        self.start_btn.grid(row=1, column=4, padx=(8, 0), pady=(6, 0))
        self.stop_btn = tk.Button(top, text="정지", width=8, font=font, command=self.stop, state="disabled")
        self.stop_btn.grid(row=1, column=5, padx=(4, 0), pady=(6, 0))
        tk.Label(top, text=f"저장 위치: {SAVE_ROOT}", font=("맑은 고딕", 8), fg="#666").grid(
            row=2, column=0, columnspan=6, sticky="w")

        self.status = tk.Label(self.root, text="대기 중", font=font, anchor="w", justify="left")
        self.status.pack(fill="x", **pad)
        self.warning = tk.Label(self.root, text="", font=font, fg="#c00", anchor="w", justify="left")
        self.warning.pack(fill="x", padx=6)

        mid = tk.Frame(self.root)
        mid.pack(fill="x", **pad)
        tk.Label(mid, text="이상 내용", font=font).pack(side="left")
        self.note = tk.Entry(mid, width=34, font=font)
        self.note.pack(side="left", padx=4)
        self.note.bind("<Return>", lambda _e: self.add_label())
        self.label_btn = tk.Button(mid, text="이상 기록", width=10, font=font, command=self.add_label,
                                   state="disabled")
        self.label_btn.pack(side="left")

        tk.Label(self.root, text="기록 (labels.txt)", font=("맑은 고딕", 9), fg="#666", anchor="w").pack(
            fill="x", padx=6)
        self.log = tk.Listbox(self.root, height=8, width=80, font=("Consolas", 9))
        self.log.pack(fill="both", **pad)

        self.root.protocol("WM_DELETE_WINDOW", self.on_close)
        self.root.after(1000, self.tick)

    # 버튼 ------------------------------------------------------------------
    def start(self) -> None:
        host = self.host.get().strip()
        try:
            port = int(self.port.get().strip())
            if not 0 < port < 65536:
                raise ValueError
        except ValueError:
            self.messagebox.showerror("수집", "포트는 1~65535 숫자여야 합니다.")
            return
        if not host:
            self.messagebox.showerror("수집", "브로커 주소를 입력하세요.")
            return
        folder = self.folder.get().strip()
        try:
            check_folder(SAVE_ROOT, folder)
        except RecorderError as e:
            self.messagebox.showerror("수집", str(e))
            return
        import paho.mqtt.client as mqtt

        client = mqtt.Client(client_id=f"data-recorder-{uuid.uuid4().hex[:8]}", clean_session=True)
        client.on_connect = self._on_connect
        client.on_disconnect = self._on_disconnect
        client.on_message = self._on_message
        with self.lock:
            self.pending = (host, port, folder)
            self.connected = False
            self.client = client
        self.connect_started = time.monotonic()
        try:
            client.connect_async(host, port, keepalive=30)
            client.loop_start()
        except Exception as e:  # noqa: BLE001  잘못된 주소 등
            self._drop_client()
            self.messagebox.showerror("수집", f"브로커에 연결할 수 없습니다: {e}")
            return
        save_settings(SETTINGS_PATH, {"host": host, "port": port, "folder": folder})
        self._set_running(True)
        self.status.config(text=f"{host}:{port} 연결 중…")

    def stop(self) -> None:
        self._drop_client()
        with self.lock:
            session, self.session, self.pending = self.session, None, None
        if session is not None:
            self._log(session.close())
            self.status.config(text=f"정지함 · {session.path} · 메시지 {session.messages}개")
        else:
            self.status.config(text="대기 중")
        self.warning.config(text="")
        self._set_running(False)

    def add_label(self) -> None:
        with self.lock:
            session = self.session
        if session is None:
            return
        line = session.label(self.note.get())
        if line:
            self._log(line)

    def on_close(self) -> None:
        if self.session is not None or self.pending is not None:
            if not self.messagebox.askyesno("수집", "수집을 멈추고 닫을까요?"):
                return
            self.stop()
        self.root.destroy()

    # MQTT 콜백(별도 스레드) ------------------------------------------------
    def _on_connect(self, client, _userdata, _flags, rc) -> None:
        if rc != 0:
            return
        with self.lock:
            if client is not self.client:
                return
            self.connected = True
            if self.session is None and self.pending is not None:
                try:
                    self.session = Session(SAVE_ROOT, self.pending[2])
                except (RecorderError, OSError) as e:
                    self.pending = ("error", str(e), None)
                    return
                self.pending = None
        for topic in TOPICS:
            client.subscribe(topic, qos=QOS)

    def _on_disconnect(self, client, _userdata, _rc) -> None:
        with self.lock:
            if client is self.client:
                self.connected = False

    def _on_message(self, client, _userdata, msg) -> None:
        with self.lock:
            session = self.session if client is self.client else None
        if session is not None:
            session.write(msg.topic, msg.payload)

    # 화면 갱신 ---------------------------------------------------------------
    def tick(self) -> None:
        try:
            self._refresh()
        finally:
            self.root.after(1000, self.tick)

    def _refresh(self) -> None:
        with self.lock:
            session, pending, connected = self.session, self.pending, self.connected
        if pending is not None and pending[0] == "error":
            self.stop()
            self.messagebox.showerror("수집", pending[1])
            return
        if pending is not None:
            if time.monotonic() - self.connect_started > CONNECT_TIMEOUT:
                host, port, _ = pending
                self.stop()
                self.messagebox.showerror(
                    "수집", f"{host}:{port} 브로커에 연결되지 않습니다.\n주소·포트와 브로커(Mosquitto)가 켜져 있는지 확인하세요.")
            return
        if session is None:
            return
        st = session.stats()
        m, s = divmod(int(st["seconds"]), 60)
        h, m = divmod(m, 60)
        rates = "  ".join(f"{t.split('/')[-1]} {st['rates'][t]:.1f}/s" for t in TOPICS)
        process = "-" if st["process"] is None else st["process"]
        self.status.config(text=(
            f"수집 중 {h:d}:{m:02d}:{s:02d} · 메시지 {st['messages']}개 · 사이클 {st['cycle']} 공정 {process}\n{rates}"))
        problems = []
        if not connected:
            problems.append("브로커 연결 끊김 (자동 재연결 시도 중)")
        if st["silent"]:
            problems.append(f"{SILENT_SECONDS:.0f}초 넘게 안 들어옴: " + ", ".join(t.split('/')[-1] for t in st["silent"]))
        self.warning.config(text="\n".join(problems))

    def _set_running(self, running: bool) -> None:
        keep_awake(running)
        on, off = ("normal", "disabled") if running else ("disabled", "normal")
        self.start_btn.config(state=off)
        self.stop_btn.config(state=on)
        self.label_btn.config(state=on)
        for entry in (self.host, self.port, self.folder):
            entry.config(state=off)

    def _drop_client(self) -> None:
        with self.lock:
            client, self.client, self.connected = self.client, None, False
        if client is not None:
            try:
                client.disconnect()
                client.loop_stop()
            except Exception:  # noqa: BLE001
                pass

    def _log(self, line: str) -> None:
        self.log.insert("end", line.replace("\t", "  "))
        self.log.see("end")

    def run(self) -> None:
        self.root.mainloop()


if __name__ == "__main__":
    App().run()
