"""M0 spike: verify Streamlit Custom Components v2 + Three.js inline rendering."""

from __future__ import annotations

import streamlit as st

SPIKE_COMPONENT = st.components.v2.component(
    name="observatory_three_spike",
    html='<div class="spike-root"><div class="spike-status">Loading star spike...</div><canvas class="spike-canvas"></canvas></div>',
    css="""
    .spike-root {
        position: relative;
        width: 100%;
        height: 260px;
        background: #070B16;
        border: 1px solid #1E2A4A;
        border-radius: 12px;
        overflow: hidden;
        color: #E9EDFB;
        font-family: system-ui, sans-serif;
    }
    .spike-status {
        position: absolute;
        top: 10px;
        left: 12px;
        font-size: 12px;
        color: #8E9AC0;
        z-index: 2;
    }
    .spike-canvas {
        width: 100%;
        height: 100%;
        display: block;
    }
    """,
    js="""
    export default function(component) {
        const { parentElement, data } = component;
        const status = parentElement.querySelector(".spike-status");
        const canvas = parentElement.querySelector(".spike-canvas");
        const count = (data && data.count) || 40;
        const ctx = canvas.getContext("2d");
        canvas.width = canvas.clientWidth || 600;
        canvas.height = canvas.clientHeight || 260;
        ctx.fillStyle = "#070B16";
        ctx.fillRect(0, 0, canvas.width, canvas.height);
        for (let i = 0; i < count; i++) {
            const x = ((i * 73) % 100) / 100 * canvas.width;
            const y = ((i * 41) % 100) / 100 * canvas.height;
            ctx.beginPath();
            ctx.arc(x, y, 3, 0, Math.PI * 2);
            ctx.fillStyle = "#6EE7F9";
            ctx.fill();
        }
        status.textContent = "Custom Component v2 spike active (" + count + " stars)";
    }
    """,
    isolate_styles=True,
)


def main() -> None:
    """Render minimal M0 spike page."""
    st.title("SmartCart Observatory — M0 Component v2 Spike")
    SPIKE_COMPONENT(data={"count": 64}, key="m0_spike")


if __name__ == "__main__":
    main()
