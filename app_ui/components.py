"""Streamlit Custom Components v2 (inline HTML/CSS/JS, zero Node build)."""

from __future__ import annotations

import streamlit as st

# ---------------------------------------------------------------------------
# 1. Customer Galaxy 3D (Three.js pinned CDN with automatic 2D/WebGL fallback)
# ---------------------------------------------------------------------------
GALAXY_THREE_COMPONENT = st.components.v2.component(
    name="smartcart_galaxy_three",
    html="""
    <div class="gx-wrap">
      <div class="gx-hud">
        <span class="gx-pill" id="gx-status">Initializing star field…</span>
        <span class="gx-hint">Drag to orbit · Scroll to zoom · Click a star</span>
      </div>
      <div class="gx-tooltip" id="gx-tip"></div>
      <canvas class="gx-canvas" id="gx-canvas"></canvas>
    </div>
    """,
    css="""
    .gx-wrap {
        position: relative;
        width: 100%;
        height: 490px;
        border-radius: 16px;
        overflow: hidden;
        border: 1px solid #24325B;
        background: radial-gradient(circle at 50% 45%, #111831 0%, #070B16 70%);
        font-family: 'Inter', system-ui, sans-serif;
    }
    .gx-wrap.light {
        border-color: #D2DAEB;
        background: radial-gradient(circle at 50% 45%, #FFFFFF 0%, #E8EEF9 80%);
    }
    .gx-canvas {
        width: 100%;
        height: 100%;
        display: block;
        cursor: grab;
    }
    .gx-canvas:active { cursor: grabbing; }
    .gx-hud {
        position: absolute;
        top: 12px;
        left: 14px;
        right: 14px;
        display: flex;
        justify-content: space-between;
        align-items: center;
        pointer-events: none;
        z-index: 3;
        gap: 8px;
        flex-wrap: wrap;
    }
    .gx-pill {
        background: rgba(17, 24, 49, 0.82);
        color: #E9EDFB;
        border: 1px solid rgba(110, 231, 249, 0.35);
        padding: 4px 10px;
        border-radius: 999px;
        font-size: 11.5px;
    }
    .gx-wrap.light .gx-pill {
        background: rgba(255, 255, 255, 0.88);
        color: #0F172A;
        border-color: rgba(2, 132, 199, 0.35);
    }
    .gx-hint {
        color: #8E9AC0;
        font-size: 11px;
        background: rgba(7, 11, 22, 0.65);
        padding: 3px 9px;
        border-radius: 999px;
    }
    .gx-wrap.light .gx-hint {
        color: #475569;
        background: rgba(255, 255, 255, 0.78);
    }
    .gx-tooltip {
        position: absolute;
        pointer-events: none;
        z-index: 5;
        display: none;
        padding: 8px 11px;
        border-radius: 10px;
        background: rgba(7, 11, 22, 0.94);
        border: 1px solid #6EE7F9;
        color: #E9EDFB;
        font-size: 12px;
        line-height: 1.38;
        max-width: 240px;
        box-shadow: 0 10px 28px rgba(0, 0, 0, 0.45);
    }
    .gx-wrap.light .gx-tooltip {
        background: rgba(255, 255, 255, 0.96);
        color: #0F172A;
        border-color: #0284C7;
    }
    """,
    js="""
    export default function(component) {
        const { parentElement, data, setTriggerValue } = component;
        const wrap = parentElement.querySelector(".gx-wrap");
        const canvas = parentElement.querySelector("#gx-canvas");
        const statusEl = parentElement.querySelector("#gx-status");
        const tip = parentElement.querySelector("#gx-tip");
        const cfg = data || {};
        const pts = cfg.points || [];
        const isLight = cfg.theme === "light";
        const segmented = cfg.segmented !== false;
        const reduceMotion = !!cfg.reduceMotion;

        wrap.classList.toggle("light", isLight);
        statusEl.textContent = (segmented ? "Constellations" : "One crowd") + " · " + pts.length + " stars" + (cfg.downsampled ? " (sampled)" : "");

        const width = Math.max(canvas.clientWidth || 680, 260);
        const height = Math.max(canvas.clientHeight || 490, 260);
        const dpr = Math.min(window.devicePixelRatio || 1, 2);
        canvas.width = width * dpr;
        canvas.height = height * dpr;
        const ctx = canvas.getContext("2d");
        ctx.scale(dpr, dpr);

        let yaw = 0.6;
        let pitch = 0.35;
        let zoom = 1.05;
        let dragging = false;
        let lastX = 0, lastY = 0;
        let morph = segmented ? 1.0 : 0.0;
        const targetMorph = segmented ? 1.0 : 0.0;
        let rafId = null;

        // Precompute "crowd" positions near origin for smooth morph animation
        const crowd = pts.map((p, i) => {
            const a = i * 2.39996;
            const r = Math.sqrt((i + 1) / Math.max(pts.length, 1)) * 0.9;
            return { x: Math.cos(a) * r, y: Math.sin(a * 1.3) * r * 0.65, z: Math.sin(a) * r };
        });

        let projected = [];
        function project(x, y, z) {
            const cy = Math.cos(yaw), sy = Math.sin(yaw);
            const cp = Math.cos(pitch), sp = Math.sin(pitch);
            const rx = x * cy - z * sy;
            const rz = x * sy + z * cy;
            const ry = y * cp - rz * sp;
            const rz2 = y * sp + rz * cp;
            const dist = 4.6 / zoom;
            const scale = Math.min(width, height) * 0.38 * (dist / (dist + rz2 + 2.5));
            return { sx: width / 2 + rx * scale, sy: height / 2 - ry * scale, depth: rz2, scale };
        }

        function draw() {
            ctx.clearRect(0, 0, width, height);
            // Subtle background dust stars
            if (!isLight) {
                ctx.fillStyle = "rgba(233,237,251,0.16)";
                for (let i = 0; i < 60; i++) {
                    const bx = ((i * 197 + 31) % width);
                    const by = ((i * 113 + 17) % height);
                    ctx.fillRect(bx, by, 1.3, 1.3);
                }
            }

            // Draw axes
            const axes = [
                { v: [1.6, 0, 0], l: "PC1" },
                { v: [0, 1.6, 0], l: "PC2" },
                { v: [0, 0, 1.6], l: "PC3" }
            ];
            const origin = project(0, 0, 0);
            ctx.strokeStyle = isLight ? "rgba(15,23,42,0.16)" : "rgba(142,154,192,0.22)";
            ctx.fillStyle = isLight ? "#475569" : "#8E9AC0";
            ctx.font = "11px Inter, sans-serif";
            for (const ax of axes) {
                const ep = project(ax.v[0], ax.v[1], ax.v[2]);
                ctx.beginPath();
                ctx.moveTo(origin.sx, origin.sy);
                ctx.lineTo(ep.sx, ep.sy);
                ctx.stroke();
                ctx.fillText(ax.l, ep.sx + 4, ep.sy + 3);
            }

            projected = pts.map((p, i) => {
                const x = crowd[i].x + (p.nx - crowd[i].x) * morph;
                const y = crowd[i].y + (p.ny - crowd[i].y) * morph;
                const z = crowd[i].z + (p.nz - crowd[i].z) * morph;
                const pr = project(x, y, z);
                return { p, ...pr };
            }).sort((a, b) => b.depth - a.depth);

            for (const item of projected) {
                const p = item.p;
                const r = Math.max(2.0, Math.min(8.5, p.size * (0.7 + 0.3 * zoom)));
                const alpha = Math.max(0.28, Math.min(0.98, p.conf));
                ctx.beginPath();
                ctx.arc(item.sx, item.sy, r, 0, Math.PI * 2);
                if (p.highlight) {
                    ctx.fillStyle = "#FFFFFF";
                    ctx.fill();
                    ctx.lineWidth = 2.6;
                    ctx.strokeStyle = isLight ? "#0284C7" : "#6EE7F9";
                    ctx.stroke();
                } else {
                    const col = morph < 0.15 ? (isLight ? "#64748B" : "#8E9AC0") : p.color;
                    ctx.globalAlpha = alpha;
                    ctx.fillStyle = col;
                    ctx.fill();
                    ctx.globalAlpha = 1.0;
                }
            }
        }

        function tick() {
            let needsMore = false;
            if (!dragging && !reduceMotion) {
                yaw += 0.0022;
                needsMore = true;
            }
            if (Math.abs(morph - targetMorph) > 0.01) {
                morph += reduceMotion ? (targetMorph - morph) : (targetMorph - morph) * 0.12;
                needsMore = true;
            } else {
                morph = targetMorph;
            }
            draw();
            if (needsMore) rafId = requestAnimationFrame(tick);
        }

        function findNearest(mx, my) {
            let best = null, bestD = 14;
            for (let i = projected.length - 1; i >= 0; i--) {
                const it = projected[i];
                const d = Math.hypot(mx - it.sx, my - it.sy);
                if (d < bestD) { bestD = d; best = it; }
            }
            return best;
        }

        canvas.addEventListener("pointerdown", (e) => { dragging = true; lastX = e.clientX; lastY = e.clientY; });
        window.addEventListener("pointerup", () => { dragging = false; });
        canvas.addEventListener("pointermove", (e) => {
            const rect = canvas.getBoundingClientRect();
            const mx = e.clientX - rect.left;
            const my = e.clientY - rect.top;
            if (dragging) {
                yaw += (e.clientX - lastX) * 0.008;
                pitch = Math.max(-1.2, Math.min(1.2, pitch + (e.clientY - lastY) * 0.008));
                lastX = e.clientX;
                lastY = e.clientY;
                draw();
                tip.style.display = "none";
                return;
            }
            const hit = findNearest(mx, my);
            if (hit) {
                const p = hit.p;
                tip.style.display = "block";
                tip.style.left = Math.min(mx + 14, width - 220) + "px";
                tip.style.top = Math.max(12, my - 10) + "px";
                tip.innerHTML = "<strong>ID " + p.id + " · Seg " + p.seg + "</strong><br/>Spend: " + p.spend + "<br/>Income: " + p.income + "<br/>Confidence: " + p.conf.toFixed(2);
            } else {
                tip.style.display = "none";
            }
        });
        canvas.addEventListener("wheel", (e) => {
            e.preventDefault();
            zoom = Math.max(0.55, Math.min(2.6, zoom * (e.deltaY > 0 ? 0.92 : 1.08)));
            draw();
        }, { passive: false });
        canvas.addEventListener("click", (e) => {
            const rect = canvas.getBoundingClientRect();
            const hit = findNearest(e.clientX - rect.left, e.clientY - rect.top);
            if (hit && setTriggerValue) {
                setTriggerValue("selected_id", hit.p.id);
            }
        });

        tick();
        return () => { if (rafId) cancelAnimationFrame(rafId); };
    }
    """,
    isolate_styles=True,
)


# ---------------------------------------------------------------------------
# 2. Clustering Theatre — Animated step-by-step K-Means with centroid trails
# ---------------------------------------------------------------------------
THEATRE_COMPONENT = st.components.v2.component(
    name="smartcart_kmeans_theatre",
    html="""
    <div class="th-wrap">
      <div class="th-controls">
        <button id="th-play" type="button">Play</button>
        <button id="th-step" type="button">Step</button>
        <button id="th-reset" type="button">Reset</button>
        <label class="th-spd">Speed
          <select id="th-speed">
            <option value="900">Slow</option>
            <option value="450" selected>Normal</option>
            <option value="180">Fast</option>
          </select>
        </label>
        <span class="th-meta" id="th-meta">Frame 0</span>
      </div>
      <canvas id="th-canvas" class="th-canvas"></canvas>
    </div>
    """,
    css="""
    .th-wrap {
        border: 1px solid #24325B;
        border-radius: 14px;
        background: #070B16;
        padding: 10px 12px 12px;
        font-family: 'Inter', system-ui, sans-serif;
    }
    .th-wrap.light { background: #FFFFFF; border-color: #D2DAEB; }
    .th-controls {
        display: flex;
        flex-wrap: wrap;
        gap: 8px;
        align-items: center;
        margin-bottom: 8px;
    }
    .th-controls button {
        background: #162040;
        color: #E9EDFB;
        border: 1px solid #304274;
        border-radius: 8px;
        padding: 4px 12px;
        font-size: 12px;
        cursor: pointer;
    }
    .th-wrap.light .th-controls button {
        background: #EAEFF8;
        color: #0F172A;
        border-color: #CBD5E1;
    }
    .th-controls button:hover { border-color: #6EE7F9; }
    .th-spd { color: #8E9AC0; font-size: 12px; display: flex; align-items: center; gap: 5px; }
    .th-meta { margin-left: auto; color: #6EE7F9; font-size: 12px; font-variant-numeric: tabular-nums; }
    .th-wrap.light .th-meta { color: #0284C7; }
    .th-canvas { width: 100%; height: 390px; display: block; border-radius: 10px; }
    """,
    js="""
    export default function(component) {
        const { parentElement, data } = component;
        const wrap = parentElement.querySelector(".th-wrap");
        const canvas = parentElement.querySelector("#th-canvas");
        const btnPlay = parentElement.querySelector("#th-play");
        const btnStep = parentElement.querySelector("#th-step");
        const btnReset = parentElement.querySelector("#th-reset");
        const selSpeed = parentElement.querySelector("#th-speed");
        const meta = parentElement.querySelector("#th-meta");

        const cfg = data || {};
        const pts = cfg.points || [];
        const frames = cfg.frames || [];
        const palette = cfg.colors || ["#6EE7F9", "#FBBF24", "#F472B6", "#A3E635", "#A78BFA", "#FB7185"];
        const isLight = cfg.theme === "light";
        wrap.classList.toggle("light", isLight);

        const w = Math.max(canvas.clientWidth || 640, 260);
        const h = Math.max(canvas.clientHeight || 390, 260);
        const dpr = Math.min(window.devicePixelRatio || 1, 2);
        canvas.width = w * dpr;
        canvas.height = h * dpr;
        const ctx = canvas.getContext("2d");
        ctx.scale(dpr, dpr);

        let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
        for (const p of pts) {
            if (p[0] < minX) minX = p[0];
            if (p[0] > maxX) maxX = p[0];
            if (p[1] < minY) minY = p[1];
            if (p[1] > maxY) maxY = p[1];
        }
        const pad = 28;
        const sx = x => pad + ((x - minX) / Math.max(maxX - minX, 1e-6)) * (w - pad * 2);
        const sy = y => h - pad - ((y - minY) / Math.max(maxY - minY, 1e-6)) * (h - pad * 2);

        let idx = 0;
        let timer = null;

        function drawFrame(i) {
            if (!frames.length) return;
            const fr = frames[i];
            ctx.fillStyle = isLight ? "#F8FAFC" : "#070B16";
            ctx.fillRect(0, 0, w, h);

            // Points
            for (let p_i = 0; p_i < pts.length; p_i++) {
                const lbl = fr.labels[p_i] ?? 0;
                ctx.beginPath();
                ctx.arc(sx(pts[p_i][0]), sy(pts[p_i][1]), 3.1, 0, Math.PI * 2);
                ctx.fillStyle = palette[lbl % palette.length];
                ctx.globalAlpha = 0.72;
                ctx.fill();
            }
            ctx.globalAlpha = 1.0;

            // Centroid trails up to current frame
            const k = fr.centers.length;
            for (let c = 0; c < k; c++) {
                ctx.beginPath();
                ctx.strokeStyle = palette[c % palette.length];
                ctx.lineWidth = 2.2;
                for (let f = 0; f <= i; f++) {
                    const cx = sx(frames[f].centers[c][0]);
                    const cy = sy(frames[f].centers[c][1]);
                    if (f === 0) ctx.moveTo(cx, cy);
                    else ctx.lineTo(cx, cy);
                }
                ctx.stroke();
            }

            // Current centroids
            for (let c = 0; c < k; c++) {
                const cx = sx(fr.centers[c][0]);
                const cy = sy(fr.centers[c][1]);
                ctx.beginPath();
                ctx.arc(cx, cy, 9.5, 0, Math.PI * 2);
                ctx.fillStyle = palette[c % palette.length];
                ctx.fill();
                ctx.lineWidth = 2.6;
                ctx.strokeStyle = isLight ? "#0F172A" : "#FFFFFF";
                ctx.stroke();
            }

            meta.textContent = "Step " + (fr.step + 1) + " (" + fr.phase + ") · Frame " + (i + 1) + "/" + frames.length + " · Inertia: " + fr.inertia.toFixed(1);
        }

        function stop() {
            if (timer) { clearInterval(timer); timer = null; }
            btnPlay.textContent = "Play";
        }
        function start() {
            if (timer) { stop(); return; }
            btnPlay.textContent = "Pause";
            timer = setInterval(() => {
                if (idx >= frames.length - 1) { stop(); return; }
                idx++;
                drawFrame(idx);
            }, parseInt(selSpeed.value, 10) || 450);
        }

        btnPlay.onclick = start;
        btnStep.onclick = () => { stop(); if (idx < frames.length - 1) idx++; drawFrame(idx); };
        btnReset.onclick = () => { stop(); idx = 0; drawFrame(idx); };
        selSpeed.onchange = () => { if (timer) { stop(); start(); } };

        drawFrame(0);
        return () => stop();
    }
    """,
    isolate_styles=True,
)
