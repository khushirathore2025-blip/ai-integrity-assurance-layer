"""Reusable light-theme SaaS UI components and plain-English helpers for Streamlit."""

from __future__ import annotations

from html import escape
from typing import Dict, Sequence

import streamlit as st

SEVERITY_COLORS: Dict[str, str] = {
    "CRITICAL": "#DC2626",
    "HIGH": "#DC2626",
    "MEDIUM": "#D97706",
    "LOW": "#2563EB",
    "INFO": "#64748B",
}

STATUS_COLORS: Dict[str, str] = {
    "PASS": "#16A34A",
    "WARN": "#D97706",
    "FAIL": "#DC2626",
    "PARTIAL": "#D97706",
    "ERROR": "#DC2626",
    "NOT RUN": "#64748B",
    "UNASSESSED": "#64748B",
    "HEALTHY": "#16A34A",
    "DEGRADED": "#DC2626",
}

STATUS_DISPLAY_LABELS: Dict[str, str] = {
    "PASS": "PASS",
    "WARN": "WARNING",
    "FAIL": "FAIL",
    "PARTIAL": "PARTIAL",
    "ERROR": "FAIL",
    "UNASSESSED": "NOT RUN",
    "NOT RUN": "NOT RUN",
}

STATUS_MESSAGES: Dict[str, str] = {
    "PASS": (
        "Your check completed successfully. No issues were detected by the checks performed. "
        "Note: passing these checks does not guarantee that every aspect outside the checked rules is risk-free."
    ),
    "WARN": "Some unusual patterns were found. Please review them.",
    "FAIL": "The check failed or a serious integrity issue was detected.",
    "ERROR": "The check failed or a serious integrity issue was detected.",
    "PARTIAL": "Some checks could not run or only partially completed. Please review the details.",
    "NOT RUN": "This check has not been performed yet.",
    "UNASSESSED": "This check has not been performed yet.",
}

TERM_GLOSSARY: Dict[str, str] = {
    "SHA-256": "Creates a unique digital fingerprint of a file so you can tell if even one byte changed.",
    "pHash": "A visual fingerprint that helps spot duplicate or near-duplicate images.",
    "DAG": "Directed Acyclic Graph: shows the exact order of steps from original input to final prediction.",
    "PSI / KS / JS / MMD": "Statistical checks that measure how much new data differs from original training data.",
    "Ed25519 / HMAC": "Digital signatures that verify who produced a file or prediction and whether it was altered.",
}


def inject_saas_light_theme() -> None:
    """Apply a clean, modern light SaaS theme across the Streamlit dashboard."""
    st.markdown(
        """
        <style>
        .stApp {
            background-color: #F8FAFC;
            color: #0F172A;
        }
        [data-testid="stSidebar"] {
            background-color: #FFFFFF;
            border-right: 1px solid #E2E8F0;
        }
        [data-testid="stSidebar"] * {
            color: #1E293B;
        }
        .saas-hero {
            background-color: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 12px;
            padding: 24px 28px;
            margin-bottom: 18px;
        }
        .saas-hero-title {
            font-size: 2.0rem;
            font-weight: 700;
            color: #0F172A;
            margin: 0 0 6px 0;
            line-height: 1.2;
        }
        .saas-hero-sub {
            font-size: 1.08rem;
            font-weight: 500;
            color: #2563EB;
            margin: 0 0 8px 0;
        }
        .saas-hero-desc {
            font-size: 0.96rem;
            color: #475569;
            margin: 0;
        }
        .saas-card {
            background-color: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 12px;
            padding: 18px 20px;
            margin-bottom: 12px;
        }
        .saas-module-card {
            background-color: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 12px;
            padding: 20px 22px;
            min-height: 225px;
            margin-bottom: 8px;
        }
        .saas-module-title {
            font-size: 1.12rem;
            font-weight: 700;
            color: #0F172A;
            margin-bottom: 8px;
        }
        .saas-module-desc {
            font-size: 0.93rem;
            color: #475569;
            line-height: 1.45;
            margin: 0 0 10px 0;
        }
        .saas-module-list {
            margin: 0;
            padding-left: 18px;
            color: #334155;
            font-size: 0.89rem;
            line-height: 1.5;
        }
        .saas-badge {
            display: inline-block;
            padding: 3px 10px;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 700;
            letter-spacing: 0.03em;
        }
        .saas-metric-box {
            background-color: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 10px;
            padding: 14px 16px;
            min-height: 104px;
        }
        .saas-metric-label {
            font-size: 0.80rem;
            font-weight: 700;
            color: #475569;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            margin-bottom: 4px;
        }
        .saas-metric-value {
            font-size: 1.32rem;
            font-weight: 700;
            color: #0F172A;
            margin-bottom: 4px;
        }
        .saas-metric-help {
            font-size: 0.80rem;
            color: #64748B;
            line-height: 1.35;
        }
        .section-sub {
            color: #475569;
            font-size: 0.95rem;
            margin-top: -6px;
            margin-bottom: 14px;
        }
        div.stButton > button[kind="primary"] {
            background-color: #2563EB;
            border-color: #2563EB;
            color: #FFFFFF;
            border-radius: 8px;
        }
        div.stButton > button {
            border-radius: 8px;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_badge(label: str, color_map: Dict[str, str] | None = None) -> str:
    """Return an HTML pill badge styled for the light SaaS theme."""
    palette = color_map or STATUS_COLORS
    color = palette.get(label.upper(), "#64748B")
    return (
        f"<span class='saas-badge' style='background:{color}1A;color:{color};"
        f"border:1px solid {color}44;'>{escape(label)}</span>"
    )


def render_metric_tile(
    label: str,
    value: str,
    badge_color: str | None = None,
    help_text: str = "",
) -> None:
    """Render a clean metric card with a plain-English explanation."""
    val_style = f"color:{badge_color};" if badge_color else "color:#0F172A;"
    help_html = f"<div class='saas-metric-help'>{escape(help_text)}</div>" if help_text else ""
    st.markdown(
        f"""
        <div class="saas-metric-box" title="{escape(help_text)}">
            <div class="saas-metric-label">{escape(label)}</div>
            <div class="saas-metric-value" style="{val_style}">{escape(value)}</div>
            {help_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_page_intro(
    what_does_it_do: str,
    why_use_it: str,
    steps: Sequence[str],
) -> None:
    """Render beginner-friendly 'What does this do?', 'Why should I use it?', and 'How do I use it?' sections."""
    c1, c2 = st.columns(2)
    with c1:
        st.markdown(
            f"""
            <div class="saas-card">
                <div style="font-weight:700;color:#2563EB;margin-bottom:6px;">What does this do?</div>
                <div style="color:#334155;font-size:0.93rem;line-height:1.5;">{escape(what_does_it_do)}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            f"""
            <div class="saas-card">
                <div style="font-weight:700;color:#0F172A;margin-bottom:6px;">Why should I use it?</div>
                <div style="color:#334155;font-size:0.93rem;line-height:1.5;">{escape(why_use_it)}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    steps_html = "".join(f"<li>{escape(step)}</li>" for step in steps)
    st.markdown(
        f"""
        <div class="saas-card">
            <div style="font-weight:700;color:#0F172A;margin-bottom:6px;">How do I use it?</div>
            <ol style="margin:0;padding-left:20px;color:#334155;font-size:0.93rem;line-height:1.6;">
                {steps_html}
            </ol>
        </div>
        """,
        unsafe_allow_html=True,
    )
