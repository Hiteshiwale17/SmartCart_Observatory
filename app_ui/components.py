"""Streamlit Custom Components v2 (inline HTML/CSS/JS, zero Node build)."""

from __future__ import annotations

import streamlit as st

# ---------------------------------------------------------------------------
# 1. Customer Galaxy 3D — Pinned Three.js WebGL with automatic Canvas fallback
# ---------------------------------------------------------------------------
GALAXY_THREE_COMPONENT = st.components.v2.component(
    name="smartcart_galaxy_three",
    html="""
    <div class="gx-wrap">
      <div class="gx-hud">
        <span class="gx-pill" id="gx-status">Initializing star field…</span>
        <span class="gx-hint">Drag to orbit · Scroll to zoom · Hover or click a star</span>
      </div>
      <div class="gx-tooltip" id="gx-tip"></div>
      <div class="gx-mount" id="gx-mount"></div>
      <canvas class="gx-canvas" id="gx-canvas"></canvas>
    </div>
    """,
    css="""
    .gx-wrap {
        position: relative;
        width: 100%;
        height: 495px;
        border-radius: 16px;
        overflow: hidden;
        border: 1px solid #24325B;
        background: radial-gradient(circle at 50% 45%, #111831 0%, #070B16 72%);
        font-family: 'Inter', system-ui, sans-serif;
    }
    .gx-wrap.light {
        border-color: #D2DAEB;
        background: radial-gradient(circle at 50% 45%, #FFFFFF 0%, #E8EEF9 80%);
    }
    .gx-mount, .gx-canvas {
        position: absolute;
        inset: 0;
        width: 100%;
        height: 100%;
        display: block;
        cursor: grab;
    }
    .gx-mount:active, .gx-canvas:active { cursor: grabbing; }
    .gx-hud {
        position: absolute;
        top: 12px;
        left: 14px;
        right: 14px;
        display: flex;
        justify-content: space-between;
        align-items: center;
        pointer-events: none;
        z-index: 4;
        gap: 8px;
        flex-wrap: wrap;
    }
    .gx-pill {
        background: rgba(17, 24, 49, 0.85);
        color: #E9EDFB;
        border: 1px solid rgba(110, 231, 249, 0.35);
        padding: 4px 11px;
        border-radius: 999px;
        font-size: 11.5px;
        font-variant-numeric: tabular-nums;
    }
    .gx-wrap.light .gx-pill {
        background: rgba(255, 255, 255, 0.90);
        color: #0F172A;
        border-color: rgba(2, 132, 199, 0.35);
    }
    .gx-hint {
        color: #8E9AC0;
        font-size: 11px;
        background: rgba(7, 11, 22, 0.68);
        padding: 3px 9px;
        border-radius: 999px;
    }
    .gx-wrap.light .gx-hint {
        color: #475569;
        background: rgba(255, 255, 255, 0.82);
    }
    .gx-tooltip {
        position: absolute;
        pointer-events: none;
        z-index: 6;
        display: none;
        padding: 8px 11px;
        border-radius: 10px;
        background: rgba(7, 11, 22, 0.95);
        border: 1px solid #6EE7F9;
        color: #E9EDFB;
        font-size: 12px;
        line-height: 1.4;
        max-width: 245px;
        box-shadow: 0 10px 28px rgba(0, 0, 0, 0.45);
    }
    .gx-wrap.light .gx-tooltip {
        background: rgba(255, 255, 255, 0.97);
        color: #0F172A;
        border-color: #0284C7;
    }
    """,
    js="""
    export default function(component) {
        const { parentElement, data, setTriggerValue } = component;
        const wrap = parentElement.querySelector(".gx-wrap");
        const mount = parentElement.querySelector("#gx-mount");
        const canvas = parentElement.querySelector("#gx-canvas");
        const statusEl = parentElement.querySelector("#gx-status");
        const tip = parentElement.querySelector("#gx-tip");
        const cfg = data || {};
        const pts = cfg.points || [];
        const isLight = cfg.theme === "light";
        const segmented = cfg.segmented !== false;
        const reduceMotion = !!cfg.reduceMotion;

        wrap.classList.toggle("light", isLight);
        const modeLabel = segmented ? "Constellations" : "One crowd";
        const sampleNote = cfg.downsampled ? " (sampled)" : "";

        // Accessible geometric shape drawer for Canvas fallback (circle/diamond/square/triangle)
        function drawShape(ctx, shapeIdx, x, y, r) {
            ctx.beginPath();
            const m = shapeIdx % 4;
            if (m === 1) {
                ctx.moveTo(x, y - r * 1.15);
                ctx.lineTo(x + r * 1.15, y);
                ctx.lineTo(x, y + r * 1.15);
                ctx.lineTo(x - r * 1.15, y);
                ctx.closePath();
            } else if (m === 2) {
                ctx.rect(x - r * 0.85, y - r * 0.85, r * 1.7, r * 1.7);
            } else if (m === 3) {
                ctx.moveTo(x, y - r * 1.15);
                ctx.lineTo(x + r * 1.05, y + r * 0.95);
                ctx.lineTo(x - r * 1.05, y + r * 0.95);
                ctx.closePath();
            } else {
                ctx.arc(x, y, r, 0, Math.PI * 2);
            }
        }

        // Precompute "crowd" positions near origin for morph animation
        const crowd = pts.map((p, i) => {
            const a = i * 2.39996;
            const r = Math.sqrt((i + 1) / Math.max(pts.length, 1)) * 0.9;
            return { x: Math.cos(a) * r, y: Math.sin(a * 1.3) * r * 0.65, z: Math.sin(a) * r };
        });

        let disposed = false;
        let rafId = null;
        let threeRenderer = null;

        // 2D-projected HTML5 Canvas fallback (always works offline / without WebGL)
        function startCanvasFallback(engineTag) {
            if (disposed) return;
            mount.style.display = "none";
            canvas.style.display = "block";
            statusEl.textContent = modeLabel + " · " + pts.length + " stars" + sampleNote + " · " + engineTag;

            const width = Math.max(wrap.clientWidth || 680, 260);
            const height = Math.max(wrap.clientHeight || 495, 260);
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
                return { sx: width / 2 + rx * scale, sy: height / 2 - ry * scale, depth: rz2 };
            }

            function draw() {
                ctx.clearRect(0, 0, width, height);
                if (!isLight) {
                    ctx.fillStyle = "rgba(233,237,251,0.16)";
                    for (let i = 0; i < 65; i++) {
                        ctx.fillRect((i * 197 + 31) % width, (i * 113 + 17) % height, 1.3, 1.3);
                    }
                }
                const origin = project(0, 0, 0);
                ctx.strokeStyle = isLight ? "rgba(15,23,42,0.16)" : "rgba(142,154,192,0.22)";
                ctx.fillStyle = isLight ? "#475569" : "#8E9AC0";
                ctx.font = "11px Inter, sans-serif";
                for (const ax of [{ v: [1.6, 0, 0], l: "PC1" }, { v: [0, 1.6, 0], l: "PC2" }, { v: [0, 0, 1.6], l: "PC3" }]) {
                    const ep = project(ax.v[0], ax.v[1], ax.v[2]);
                    ctx.beginPath(); ctx.moveTo(origin.sx, origin.sy); ctx.lineTo(ep.sx, ep.sy); ctx.stroke();
                    ctx.fillText(ax.l, ep.sx + 4, ep.sy + 3);
                }

                projected = pts.map((p, i) => {
                    const x = crowd[i].x + (p.nx - crowd[i].x) * morph;
                    const y = crowd[i].y + (p.ny - crowd[i].y) * morph;
                    const z = crowd[i].z + (p.nz - crowd[i].z) * morph;
                    return { p, ...project(x, y, z) };
                }).sort((a, b) => b.depth - a.depth);

                for (const item of projected) {
                    const p = item.p;
                    const r = Math.max(2.1, Math.min(8.5, p.size * (0.7 + 0.3 * zoom)));
                    if (p.highlight) {
                        ctx.beginPath();
                        ctx.arc(item.sx, item.sy, r + 5.5, 0, Math.PI * 2);
                        ctx.strokeStyle = isLight ? "#0284C7" : "#6EE7F9";
                        ctx.lineWidth = 2;
                        ctx.stroke();
                        ctx.beginPath();
                        ctx.arc(item.sx, item.sy, r + 1.5, 0, Math.PI * 2);
                        ctx.fillStyle = "#FFFFFF";
                        ctx.fill();
                    } else {
                        drawShape(ctx, morph < 0.15 ? 0 : p.seg, item.sx, item.sy, r);
                        ctx.globalAlpha = Math.max(0.28, Math.min(0.98, p.conf));
                        ctx.fillStyle = morph < 0.15 ? (isLight ? "#64748B" : "#8E9AC0") : p.color;
                        ctx.fill();
                        ctx.globalAlpha = 1.0;
                    }
                }
            }

            function tick() {
                if (disposed) return;
                let more = false;
                if (!dragging && !reduceMotion) { yaw += 0.0022; more = true; }
                if (Math.abs(morph - targetMorph) > 0.01) {
                    morph += reduceMotion ? (targetMorph - morph) : (targetMorph - morph) * 0.12;
                    more = true;
                } else { morph = targetMorph; }
                draw();
                if (more) rafId = requestAnimationFrame(tick);
            }

            function findNearest(mx, my) {
                let best = null, bestD = 14;
                for (let i = projected.length - 1; i >= 0; i--) {
                    const d = Math.hypot(mx - projected[i].sx, my - projected[i].sy);
                    if (d < bestD) { bestD = d; best = projected[i]; }
                }
                return best;
            }

            canvas.onpointerdown = (e) => { dragging = true; lastX = e.clientX; lastY = e.clientY; };
            window.addEventListener("pointerup", () => { dragging = false; });
            canvas.onpointermove = (e) => {
                const rect = canvas.getBoundingClientRect();
                const mx = e.clientX - rect.left, my = e.clientY - rect.top;
                if (dragging) {
                    yaw += (e.clientX - lastX) * 0.008;
                    pitch = Math.max(-1.2, Math.min(1.2, pitch + (e.clientY - lastY) * 0.008));
                    lastX = e.clientX; lastY = e.clientY; draw(); tip.style.display = "none"; return;
                }
                const hit = findNearest(mx, my);
                if (hit) {
                    const p = hit.p;
                    tip.style.display = "block";
                    tip.style.left = Math.min(mx + 14, width - 225) + "px";
                    tip.style.top = Math.max(12, my - 10) + "px";
                    tip.innerHTML = "<strong>ID " + p.id + " · Seg " + p.seg + "</strong><br/>Spend: " + p.spend + "<br/>Income: " + p.income + "<br/>Confidence: " + p.conf.toFixed(2);
                } else { tip.style.display = "none"; }
            };
            canvas.onwheel = (e) => {
                e.preventDefault();
                zoom = Math.max(0.55, Math.min(2.6, zoom * (e.deltaY > 0 ? 0.92 : 1.08)));
                draw();
            };
            canvas.onclick = (e) => {
                const rect = canvas.getBoundingClientRect();
                const hit = findNearest(e.clientX - rect.left, e.clientY - rect.top);
                if (hit && setTriggerValue) setTriggerValue("selected_id", hit.p.id);
            };
            tick();
        }

        // Attempt pinned Three.js WebGL (0.170.0), gracefully falling back if CDN/WebGL unavailable
        async function tryThreeJS() {
            const testC = document.createElement("canvas");
            const glOk = !!(testC.getContext("webgl2") || testC.getContext("webgl"));
            if (!glOk) { startCanvasFallback("Canvas 2D"); return; }

            try {
                const THREE = await import("https://cdn.jsdelivr.net/npm/three@0.170.0/build/three.module.js");
                if (disposed) return;

                canvas.style.display = "none";
                mount.style.display = "block";
                const width = Math.max(wrap.clientWidth || 680, 260);
                const height = Math.max(wrap.clientHeight || 495, 260);

                const scene = new THREE.Scene();
                const camera = new THREE.PerspectiveCamera(48, width / height, 0.1, 100);
                camera.position.set(2.9, 1.7, 3.6);
                camera.lookAt(0, 0, 0);

                threeRenderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
                threeRenderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
                threeRenderer.setSize(width, height);
                mount.innerHTML = "";
                mount.appendChild(threeRenderer.domElement);

                // Subtle axes lines
                const axMat = new THREE.LineBasicMaterial({ color: isLight ? 0x64748b : 0x475569, transparent: true, opacity: 0.45 });
                for (const dir of [[1.7, 0, 0], [0, 1.7, 0], [0, 0, 1.7]]) {
                    const g = new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(0, 0, 0), new THREE.Vector3(...dir)]);
                    scene.add(new THREE.Line(g, axMat));
                }

                // Instanced star spheres/points via BufferGeometry
                const count = pts.length;
                const posArr = new Float32Array(count * 3);
                const colArr = new Float32Array(count * 3);
                const baseColor = new THREE.Color(isLight ? "#64748B" : "#8E9AC0");
                const tmpC = new THREE.Color();

                for (let i = 0; i < count; i++) {
                    const p = pts[i];
                    const t = segmented ? 1.0 : 0.0;
                    posArr[i * 3] = crowd[i].x + (p.nx - crowd[i].x) * t;
                    posArr[i * 3 + 1] = crowd[i].y + (p.ny - crowd[i].y) * t;
                    posArr[i * 3 + 2] = crowd[i].z + (p.nz - crowd[i].z) * t;
                    tmpC.set(p.highlight ? "#FFFFFF" : (segmented ? p.color : baseColor));
                    colArr[i * 3] = tmpC.r; colArr[i * 3 + 1] = tmpC.g; colArr[i * 3 + 2] = tmpC.b;
                }

                const geom = new THREE.BufferGeometry();
                geom.setAttribute("position", new THREE.BufferAttribute(posArr, 3));
                geom.setAttribute("color", new THREE.BufferAttribute(colArr, 3));
                const mat = new THREE.PointsMaterial({ size: 0.09, vertexColors: true, transparent: true, opacity: 0.92, sizeAttenuation: true });
                const cloud = new THREE.Points(geom, mat);
                scene.add(cloud);

                // Highlight marker beacon if present
                const hl = pts.find(p => p.highlight);
                let beacon = null;
                if (hl) {
                    const bg = new THREE.SphereGeometry(0.11, 20, 20);
                    const bm = new THREE.MeshBasicMaterial({ color: isLight ? 0x0284c7 : 0x6ee7f9, wireframe: true });
                    beacon = new THREE.Mesh(bg, bm);
                    beacon.position.set(hl.nx, hl.ny, hl.nz);
                    scene.add(beacon);
                }

                statusEl.textContent = modeLabel + " · " + pts.length + " stars" + sampleNote + " · Three.js WebGL";

                let yaw = 0.65, pitch = 0.35, radius = 4.6, dragging = false, lx = 0, ly = 0;
                let morph = segmented ? 1.0 : 0.0;
                const targetMorph = segmented ? 1.0 : 0.0;
                const raycaster = new THREE.Raycaster();
                raycaster.params.Points.threshold = 0.12;
                const pointer = new THREE.Vector2();

                function updateCam() {
                    camera.position.set(
                        radius * Math.cos(pitch) * Math.sin(yaw),
                        radius * Math.sin(pitch),
                        radius * Math.cos(pitch) * Math.cos(yaw)
                    );
                    camera.lookAt(0, 0, 0);
                }

                const dom = threeRenderer.domElement;
                dom.onpointerdown = (e) => { dragging = true; lx = e.clientX; ly = e.clientY; };
                window.addEventListener("pointerup", () => { dragging = false; });
                dom.onpointermove = (e) => {
                    const rect = dom.getBoundingClientRect();
                    if (dragging) {
                        yaw -= (e.clientX - lx) * 0.008;
                        pitch = Math.max(-1.25, Math.min(1.25, pitch + (e.clientY - ly) * 0.008));
                        lx = e.clientX; ly = e.clientY; tip.style.display = "none"; return;
                    }
                    pointer.x = ((e.clientX - rect.left) / rect.width) * 2 - 1;
                    pointer.y = -((e.clientY - rect.top) / rect.height) * 2 + 1;
                    raycaster.setFromCamera(pointer, camera);
                    const hits = raycaster.intersectObject(cloud);
                    if (hits.length > 0) {
                        const p = pts[hits[0].index];
                        tip.style.display = "block";
                        tip.style.left = Math.min(e.clientX - rect.left + 14, width - 225) + "px";
                        tip.style.top = Math.max(12, e.clientY - rect.top - 10) + "px";
                        tip.innerHTML = "<strong>ID " + p.id + " · Seg " + p.seg + "</strong><br/>Spend: " + p.spend + "<br/>Income: " + p.income + "<br/>Confidence: " + p.conf.toFixed(2);
                    } else { tip.style.display = "none"; }
                };
                dom.onwheel = (e) => {
                    e.preventDefault();
                    radius = Math.max(2.0, Math.min(9.5, radius * (e.deltaY > 0 ? 1.08 : 0.92)));
                };
                dom.onclick = (e) => {
                    const rect = dom.getBoundingClientRect();
                    pointer.x = ((e.clientX - rect.left) / rect.width) * 2 - 1;
                    pointer.y = -((e.clientY - rect.top) / rect.height) * 2 + 1;
                    raycaster.setFromCamera(pointer, camera);
                    const hits = raycaster.intersectObject(cloud);
                    if (hits.length > 0 && setTriggerValue) setTriggerValue("selected_id", pts[hits[0].index].id);
                };

                function animate() {
                    if (disposed) return;
                    if (!dragging && !reduceMotion) yaw += 0.0022;
                    if (Math.abs(morph - targetMorph) > 0.01) {
                        morph += reduceMotion ? (targetMorph - morph) : (targetMorph - morph) * 0.1;
                        const attr = geom.getAttribute("position");
                        for (let i = 0; i < count; i++) {
                            attr.setXYZ(
                                i,
                                crowd[i].x + (pts[i].nx - crowd[i].x) * morph,
                                crowd[i].y + (pts[i].ny - crowd[i].y) * morph,
                                crowd[i].z + (pts[i].nz - crowd[i].z) * morph
                            );
                        }
                        attr.needsUpdate = true;
                    }
                    if (beacon && !reduceMotion) beacon.rotation.y += 0.03;
                    updateCam();
                    threeRenderer.render(scene, camera);
                    rafId = requestAnimationFrame(animate);
                }
                animate();
            } catch (_err) {
                startCanvasFallback("Canvas Fallback");
            }
        }

        tryThreeJS();
        return () => {
            disposed = true;
            if (rafId) cancelAnimationFrame(rafId);
            if (threeRenderer) threeRenderer.dispose();
        };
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

            for (let p_i = 0; p_i < pts.length; p_i++) {
                const lbl = fr.labels[p_i] ?? 0;
                ctx.beginPath();
                ctx.arc(sx(pts[p_i][0]), sy(pts[p_i][1]), 3.1, 0, Math.PI * 2);
                ctx.fillStyle = palette[lbl % palette.length];
                ctx.globalAlpha = 0.72;
                ctx.fill();
            }
            ctx.globalAlpha = 1.0;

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


# ---------------------------------------------------------------------------
# 3. Animated Drift Radar Sweep (PSI blips + respect for reduceMotion)
# ---------------------------------------------------------------------------
RADAR_SWEEP_COMPONENT = st.components.v2.component(
    name="smartcart_drift_radar",
    html="""
    <div class="rd-wrap">
      <svg id="rd-svg" viewBox="0 0 260 260" class="rd-svg" role="img" aria-label="Drift radar sweep"></svg>
      <div class="rd-cap" id="rd-cap">Radar active</div>
    </div>
    """,
    css="""
    .rd-wrap {
        display: flex;
        flex-direction: column;
        align-items: center;
        justify-content: center;
        background: #070B16;
        border: 1px solid #24325B;
        border-radius: 14px;
        padding: 12px 10px 8px;
        font-family: 'Inter', system-ui, sans-serif;
    }
    .rd-wrap.light { background: #FFFFFF; border-color: #D2DAEB; }
    .rd-svg { width: 240px; height: 240px; display: block; }
    .rd-cap { margin-top: 6px; font-size: 11.5px; color: #8E9AC0; font-variant-numeric: tabular-nums; }
    @keyframes obsSweep { from { transform: rotate(0deg); } to { transform: rotate(360deg); } }
    .rd-sweep { transform-origin: 130px 130px; animation: obsSweep 4.2s linear infinite; }
    .rd-wrap.reduced .rd-sweep { animation: none; }
    """,
    js="""
    export default function(component) {
        const { parentElement, data } = component;
        const wrap = parentElement.querySelector(".rd-wrap");
        const svg = parentElement.querySelector("#rd-svg");
        const cap = parentElement.querySelector("#rd-cap");
        const cfg = data || {};
        const feats = cfg.features || [];
        const isLight = cfg.theme === "light";
        const reduced = !!cfg.reduceMotion;

        wrap.classList.toggle("light", isLight);
        wrap.classList.toggle("reduced", reduced);

        const accent = cfg.status === "major_drift" ? "#FB7185" : (cfg.status === "moderate_shift" ? "#FBBF24" : "#A3E635");
        const ringCol = isLight ? "rgba(15,23,42,0.16)" : "rgba(142,154,192,0.22)";
        const cx = 130, cy = 130, maxR = 104;

        let blips = "";
        feats.slice(0, 10).forEach((f, i) => {
            const angle = (2 * Math.PI * i / Math.max(Math.min(feats.length, 10), 1)) - Math.PI / 2;
            const normPsi = Math.min(Number(f.psi || 0) / 0.45, 1.0);
            const r = 18 + normPsi * (maxR - 18);
            const bx = cx + r * Math.cos(angle);
            const by = cy + r * Math.sin(angle);
            const col = f.status === "major_drift" ? "#FB7185" : (f.status === "moderate_shift" ? "#FBBF24" : "#A3E635");
            blips += `<circle cx="${bx.toFixed(1)}" cy="${by.toFixed(1)}" r="${f.status === "stable" ? 4 : 6}" fill="${col}" fill-opacity="0.92"><title>${f.feature}: PSI ${Number(f.psi).toFixed(3)}</title></circle>`;
            const lx = cx + (maxR + 13) * Math.cos(angle);
            const ly = cy + (maxR + 13) * Math.sin(angle);
            blips += `<text x="${lx.toFixed(1)}" y="${ly.toFixed(1)}" fill="${isLight ? "#475569" : "#8E9AC0"}" font-size="8.2" text-anchor="middle" dominant-baseline="middle">${String(f.feature).slice(0, 6)}</text>`;
        });

        svg.innerHTML = `
          <defs>
            <linearGradient id="rdGrad" x1="0" y1="0" x2="1" y2="1">
              <stop offset="0%" stop-color="${accent}" stop-opacity="0.38"/>
              <stop offset="100%" stop-color="${accent}" stop-opacity="0.0"/>
            </linearGradient>
          </defs>
          <circle cx="130" cy="130" r="104" fill="none" stroke="${ringCol}" stroke-width="1.2"/>
          <circle cx="130" cy="130" r="72" fill="none" stroke="${ringCol}" stroke-dasharray="3 3"/>
          <circle cx="130" cy="130" r="40" fill="none" stroke="${ringCol}" stroke-dasharray="2 4"/>
          <line x1="26" y1="130" x2="234" y2="130" stroke="${ringCol}" stroke-width="0.9"/>
          <line x1="130" y1="26" x2="130" y2="234" stroke="${ringCol}" stroke-width="0.9"/>
          <g class="rd-sweep">
            <path d="M130,130 L130,26 A104,104 0 0,1 215,72 Z" fill="url(#rdGrad)"/>
            <line x1="130" y1="130" x2="130" y2="26" stroke="${accent}" stroke-width="1.8"/>
          </g>
          ${blips}
          <circle cx="130" cy="130" r="4" fill="${accent}"/>
        `;
        cap.textContent = "Outer ring = major PSI drift (≥ 0.25) · Status: " + String(cfg.status || "stable").replace("_", " ").toUpperCase();
    }
    """,
    isolate_styles=True,
)
