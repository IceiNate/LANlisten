"""Hardware/model setup dialog for LANlisten.

All detection, network probes and downloads run on a worker thread.  The Tk
window only receives immutable plans/results through a queue on its own thread.
"""
from __future__ import annotations

import queue
import threading
import tkinter as tk
from pathlib import Path
from tkinter import ttk

import hardware
import model_catalog as catalog
import model_wizard as mw
from profiles import apply_profile

BG = "#171A20"
CARD = "#222832"
FG = "#EEF2F7"
SUB = "#98A2B3"
ACC = "#2F6FED"


def _size(value) -> str:
    if not value:
        return "—"
    n = float(value)
    for unit in ("B", "KiB", "MiB", "GiB"):
        if n < 1024 or unit == "GiB":
            return f"{n:.1f} {unit}"
        n /= 1024
    return "—"


class ModelSetupDialog(tk.Toplevel):
    """One non-modal setup window: scan first, download only after a click."""

    def __init__(self, master, cfg: dict, *, on_apply=None, on_close=None):
        super().__init__(master, bg=BG)
        self.title("LANlisten · 硬件与模型")
        self.geometry("760x540")
        self.minsize(640, 460)
        self.cfg = dict(cfg)
        self.on_apply = on_apply or (lambda new_cfg: None)
        self.on_close = on_close or (lambda: None)
        self._q: queue.Queue = queue.Queue()
        self._thread = None
        self._token = None
        self._plan = None
        self._busy = False
        self._closed = False
        self._applied = False

        pad = {"padx": 18}
        tk.Label(self, text="硬件识别与按档位补齐模型", bg=BG, fg=FG,
                 font=("Microsoft YaHei UI", 14, "bold")).pack(anchor="w", pady=(16, 4), **pad)
        self.hw_label = tk.Label(self, text="正在检测硬件并扫描已安装模型…", bg=BG, fg=SUB,
                                 justify="left", anchor="w", wraplength=710,
                                 font=("Microsoft YaHei UI", 9))
        self.hw_label.pack(fill="x", **pad)
        self.profile_label = tk.Label(self, text="", bg=BG, fg=FG, justify="left", anchor="w",
                                      wraplength=710, font=("Microsoft YaHei UI", 10, "bold"))
        self.profile_label.pack(fill="x", pady=(6, 10), **pad)

        holder = tk.Frame(self, bg=BG)
        holder.pack(fill="both", expand=True, **pad)
        cols = ("component", "item", "status", "action", "size")
        self.tree = ttk.Treeview(holder, columns=cols, show="headings", height=7)
        for col, head, width in zip(cols, ("组件", "模型", "状态", "计划", "大小"),
                                    (110, 220, 100, 110, 90)):
            self.tree.heading(col, text=head)
            self.tree.column(col, width=width, anchor="w")
        sb = ttk.Scrollbar(holder, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=sb.set)
        self.tree.pack(side="left", fill="both", expand=True)
        sb.pack(side="right", fill="y")

        self.status = tk.Label(self, text="扫描只读取硬件和本机文件，不下载。", bg=BG, fg=SUB,
                               justify="left", anchor="w", wraplength=710,
                               font=("Microsoft YaHei UI", 9))
        self.status.pack(fill="x", pady=(10, 4), **pad)
        self.bar = ttk.Progressbar(self, mode="determinate", maximum=100)
        self.bar.pack(fill="x", pady=(0, 8), **pad)
        tk.Label(self, text="仅补齐缺失项；模型来自 Ollama、Hugging Face 等上游，受各自许可约束，"
                            "下载会校验上游公布的摘要。配置保存后需重启 LANlisten 生效。",
                 bg=BG, fg=SUB, anchor="w", justify="left", wraplength=710,
                 font=("Microsoft YaHei UI", 8)).pack(fill="x", pady=(0, 8), **pad)

        btns = tk.Frame(self, bg=BG)
        btns.pack(fill="x", pady=(0, 14), **pad)

        def button(text, command, primary=False):
            b = tk.Button(btns, text=text, command=command, bg=ACC if primary else CARD,
                          fg="#FFFFFF" if primary else FG, activebackground="#3B82F6" if primary else "#2A2F38",
                          activeforeground=FG, disabledforeground="#596273", relief="flat", bd=0,
                          font=("Microsoft YaHei UI", 9), cursor="hand2")
            b.pack(side="left", expand=True, fill="x", ipady=7, padx=3)
            return b

        self.btn_scan = button("重新扫描", self._scan)
        self.btn_install = button("补齐缺失模型并应用", self._install, primary=True)
        self.btn_install.config(state="disabled")
        self.btn_close = button("关闭", self._on_close)
        self.protocol("WM_DELETE_WINDOW", self._on_close)
        self.after(30, self._scan)

    # ------------------------------- worker thread -------------------------------
    def _begin(self, dry_run: bool) -> None:
        if self._busy:
            return
        self._busy = True
        self._applied = False
        self._token = mw.CancelToken()
        token = self._token
        self.btn_scan.config(state="disabled")
        self.btn_install.config(state="disabled")
        self.bar.config(mode="determinate", value=0)
        self.status.config(text="正在检测硬件与模型，不启动 Ollama 服务…", fg=SUB)
        self._thread = threading.Thread(target=self._work, args=(dry_run, token),
                                        name="model-setup", daemon=True)
        self._thread.start()
        self.after(60, self._poll)

    def _work(self, dry_run: bool, token) -> None:
        try:
            hw = hardware.detect()
            cfg = dict(self.cfg)
            plan = mw.build_plan("auto", hw=hw, cfg=cfg)
            self._q.put(("plan", (hw, plan)))
            if dry_run:
                return
            def progress(event):
                self._q.put(("progress", event))
            result = mw.run_wizard(plan.profile, hw=hw, cfg=cfg, token=token,
                                   on_progress=progress)
            self._q.put(("result", (plan, result)))
        except Exception as exc:  # noqa: BLE001
            self._q.put(("error", f"{type(exc).__name__}: {exc}"))
        finally:
            self._q.put(("finished", None))

    # -------------------------------- Tk thread ----------------------------------
    def _plan_values(self, hw, plan):
        gpu = hw.gpu_name or "未检出 NVIDIA GPU"
        if hw.vram_mb:
            gpu += f" · 显存 {hw.vram_mb} MiB"
        cpu = hw.cpu_name or "CPU 型号未知"
        if hw.physical_cores:
            cpu += f" · {hw.physical_cores} 核"
        ram = f" · 内存 {hw.ram_total_mb / 1024:.1f} GiB" if hw.ram_total_mb else ""
        self.hw_label.config(text=f"GPU：{gpu}\nCPU：{cpu}{ram}")
        profile = plan.profile
        self.profile_label.config(
            text=f"推荐档位 · {profile.label}（{profile.tier}）\n"
                 f"翻译 {profile.ollama_model} · 识别 {profile.asr_model}/{profile.asr_device}/{profile.asr_compute_type}\n"
                 f"{profile.reason}")

    def _show_plan(self, hw, plan) -> None:
        self._plan = plan
        self._plan_values(hw, plan)
        self.tree.delete(*self.tree.get_children())
        for step in plan.steps:
            self.tree.insert("", "end", values=(
                step.component, step.item, step.status,
                "下载" if step.action == "download" else "跳过", _size(step.size_bytes)))
        notes = list(plan.warnings)
        if not plan.ollama_reachable and plan.ollama_error:
            notes.append(f"Ollama 暂不可达：{plan.ollama_error}")
        line = f"扫描完成：{len(plan.steps)} 项，其中 {sum(s.action == 'download' for s in plan.steps)} 项缺失或待确认。"
        if notes:
            line += "\n" + "；".join(notes)
        self.status.config(text=line, fg=SUB)

    def _poll(self) -> None:
        if self._closed:
            return
        finished = False
        try:
            while True:
                kind, value = self._q.get_nowait()
                if kind == "plan":
                    self._show_plan(*value)
                elif kind == "progress":
                    pct = value.percent
                    if pct is not None:
                        self.bar.config(value=max(0.0, min(100.0, float(pct))))
                    msg = value.message or f"{value.phase} {value.component} · {value.item}"
                    self.status.config(text=f"{value.component} / {value.item} · {msg[:220]}", fg=FG)
                elif kind == "result":
                    plan, result = value
                    self._on_result(plan, result)
                elif kind == "error":
                    self.status.config(text=f"操作失败：{value}", fg="#FF9B9B")
                elif kind == "finished":
                    finished = True
        except queue.Empty:
            pass
        if finished:
            self._busy = False
            self.btn_scan.config(state="normal")
            # Re-scan after an install so every row reflects what is really on disk.
            self.btn_install.config(state="normal" if self._plan is not None and not self._applied else "disabled")
        if not self._closed:
            self.after(60, self._poll)

    def _on_result(self, plan, result) -> None:
        total = _size(result.downloaded_bytes)
        if not result.ok:
            self.status.config(text=f"未完成（{result.status}）：{result.error or '未知错误'}", fg="#FF9B9B")
            return
        profile = plan.profile
        spec = catalog.get_whisper_spec(profile.asr_model)
        whisper_dir = str(Path(plan.models_root) / spec.install_relpath)
        try:
            new_cfg = apply_profile(self.cfg, profile, whisper_dir=whisper_dir)
            self.on_apply(new_cfg)
        except Exception as exc:  # noqa: BLE001
            self.status.config(text=f"模型已就绪，但保存配置失败：{type(exc).__name__}: {exc}", fg="#FF9B9B")
            return
        self._applied = True
        extra = "；" + "；".join(result.warnings) if result.warnings else ""
        self.status.config(
            text=f"已完成，本次下载 {total}。已应用 {profile.tier} 档位，重启 LANlisten 后生效。{extra}",
            fg="#9BE7B0")

    def _scan(self) -> None:
        self._begin(dry_run=True)

    def _install(self) -> None:
        if self._plan is None:
            return
        self._begin(dry_run=False)

    def _on_close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            if self._token is not None:
                self._token.cancel()
        except Exception:  # noqa: BLE001
            pass
        try:
            self.destroy()
        except tk.TclError:
            pass
        self.on_close()


__all__ = ["ModelSetupDialog"]
