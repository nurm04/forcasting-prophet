import io
import re
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
from prophet import Prophet

st.set_page_config(
    page_title="Peramalan Bisnis — Facebook Prophet & Komparasi Excel",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

MONTHS_MAP = {
    "januari": 1, "februari": 2, "maret": 3, "april": 4,
    "mei": 5, "juni": 6, "juli": 7, "agustus": 8,
    "september": 9, "oktober": 10, "november": 11, "desember": 12,
}

MONTHS_ID = [
    "Januari", "Februari", "Maret", "April", "Mei", "Juni",
    "Juli", "Agustus", "September", "Oktober", "November", "Desember",
]


def inject_palette_css():
    cream_bg = "#FAF4E8"
    cream_card = "#FFFDF9"
    cream_pill = "#F3E7CE"
    amber_primary = "#C87A14"
    amber_dark = "#9A5B09"
    amber_soft = "rgba(200, 122, 20, 0.12)"
    cocoa_dark = "#3B2414"
    cocoa_dropzone = "#4D301B"
    cocoa_text = "#2D1B0E"
    cocoa_muted = "#6E523D"
    border_cream = "#E5D5B7"

    css = f"""
    <style>
        @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap');

        html, body, .stApp {{
            font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
            background-color: {cream_bg} !important;
            color: {cocoa_text} !important;
        }}

        .block-container {{
            padding-top: 1.4rem !important;
            padding-bottom: 2.5rem !important;
            max-width: 1360px !important;
        }}

        header[data-testid="stHeader"] {{
            background-color: {cream_bg} !important;
            border-bottom: 1px solid {border_cream} !important;
        }}
        header[data-testid="stHeader"] button,
        header[data-testid="stHeader"] [data-testid="stBaseButton-header"],
        header[data-testid="stHeader"] [data-testid="stBaseButton-headerNoPadding"],
        [data-testid="collapsedControl"] button {{
            background-color: {cream_card} !important;
            color: {cocoa_text} !important;
            border: 1px solid {border_cream} !important;
            border-radius: 6px !important;
        }}
        header[data-testid="stHeader"] button:hover,
        [data-testid="collapsedControl"] button:hover {{
            background-color: {cream_pill} !important;
            border-color: {amber_primary} !important;
            color: {amber_dark} !important;
        }}

        /* Tombol Collapse / Expand Sidebar */
        [data-testid="stSidebarHeader"] {{
            padding: 12px 14px 4px 14px !important;
            display: flex !important;
            justify-content: flex-end !important;
            align-items: center !important;
        }}
        [data-testid="stSidebarHeader"] button,
        [data-testid="stSidebarCollapseButton"] button,
        [data-testid="stSidebarCollapseButton"] > button,
        section[data-testid="stSidebar"] [data-testid="stBaseButton-headerNoPadding"] {{
            width: 34px !important;
            height: 34px !important;
            min-width: 34px !important;
            padding: 0 !important;
            border-radius: 7px !important;
            background-color: {cream_pill} !important;
            color: {cocoa_text} !important;
            border: 1px solid {border_cream} !important;
            display: inline-flex !important;
            align-items: center !important;
            justify-content: center !important;
            opacity: 1 !important;
        }}
        [data-testid="stSidebarHeader"] button *,
        [data-testid="stSidebarCollapseButton"] button *,
        [data-testid="stSidebarHeader"] button svg,
        [data-testid="stSidebarCollapseButton"] button svg,
        [data-testid="stSidebarHeader"] button svg path,
        [data-testid="stSidebarCollapseButton"] button svg path,
        section[data-testid="stSidebar"] [data-testid="stBaseButton-headerNoPadding"] svg {{
            width: 17px !important;
            height: 17px !important;
            fill: {cocoa_text} !important;
            stroke: {cocoa_text} !important;
            color: {cocoa_text} !important;
            -webkit-text-fill-color: {cocoa_text} !important;
            opacity: 1 !important;
        }}
        [data-testid="stSidebarHeader"] button:hover,
        [data-testid="stSidebarCollapseButton"] button:hover,
        section[data-testid="stSidebar"] [data-testid="stBaseButton-headerNoPadding"]:hover {{
            background-color: {amber_primary} !important;
            color: #FFFFFF !important;
            border-color: {amber_dark} !important;
        }}
        [data-testid="stSidebarHeader"] button:hover *,
        [data-testid="stSidebarCollapseButton"] button:hover *,
        [data-testid="stSidebarHeader"] button:hover svg,
        [data-testid="stSidebarCollapseButton"] button:hover svg,
        [data-testid="stSidebarHeader"] button:hover svg path,
        [data-testid="stSidebarCollapseButton"] button:hover svg path {{
            fill: #FFFFFF !important;
            stroke: #FFFFFF !important;
            color: #FFFFFF !important;
            -webkit-text-fill-color: #FFFFFF !important;
        }}

        [data-testid="stAppViewContainer"] p,
        [data-testid="stAppViewContainer"] span,
        [data-testid="stAppViewContainer"] label,
        [data-testid="stAppViewContainer"] div {{
            color: {cocoa_text};
        }}

        /* Sidebar */
        section[data-testid="stSidebar"] {{
            background-color: {cocoa_dark} !important;
            border-right: 1px solid #52331C !important;
        }}
        section[data-testid="stSidebar"] p,
        section[data-testid="stSidebar"] span,
        section[data-testid="stSidebar"] label,
        section[data-testid="stSidebar"] div,
        section[data-testid="stSidebar"] small,
        section[data-testid="stSidebar"] h1,
        section[data-testid="stSidebar"] h2,
        section[data-testid="stSidebar"] h3 {{
            color: {cream_bg} !important;
        }}

        .sb-section-label {{
            font-size: 11px;
            font-weight: 700;
            letter-spacing: 0.08em;
            text-transform: uppercase;
            color: #D7C2A3 !important;
            margin: 18px 0 8px 0;
            padding-bottom: 6px;
            border-bottom: 1px solid rgba(250, 244, 232, 0.14);
        }}

        /* Label File Uploader di Sidebar */
        section[data-testid="stSidebar"] [data-testid="stFileUploader"] {{
            width: 100% !important;
        }}
        section[data-testid="stSidebar"] [data-testid="stFileUploader"] [data-testid="stWidgetLabel"],
        section[data-testid="stSidebar"] [data-testid="stFileUploader"] [data-testid="stWidgetLabel"] p,
        section[data-testid="stSidebar"] [data-testid="stFileUploader"] [data-testid="stWidgetLabel"] span,
        section[data-testid="stSidebar"] [data-testid="stFileUploader"] label {{
            color: {cream_bg} !important;
            -webkit-text-fill-color: {cream_bg} !important;
            font-weight: 600 !important;
            font-size: 13.5px !important;
            opacity: 1 !important;
        }}

        /* Sembunyikan row file duplikat di luar dropzone saja, biarkan row di dalam dropzone bisa di-edit warnanya */
        section[data-testid="stSidebar"] [data-testid="stFileUploader"] > section + div,
        section[data-testid="stSidebar"] [data-testid="stFileUploader"] ul,
        [data-testid="stFileUploaderUploadedFiles"],
        [data-testid="stFileUploaderPagination"],
        div[class*="uploadedFile"] {{
            display: none !important;
        }}

        /* Dropzone menyatu dengan sidebar cokelat & aksen amber */
        section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"],
        section[data-testid="stSidebar"] div[data-testid="stFileUploaderDropzone"] {{
            background-color: {cocoa_dropzone} !important;
            border: 1px dashed rgba(200, 122, 20, 0.85) !important;
            border-radius: 10px !important;
            padding: 12px !important;
            display: flex !important;
            flex-direction: column !important;
            align-items: stretch !important;
            gap: 10px !important;
            opacity: 1 !important;
            visibility: visible !important;
        }}
        section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] > div,
        section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] > div > div {{
            display: flex !important;
            visibility: visible !important;
            opacity: 1 !important;
            max-height: none !important;
            height: auto !important;
            overflow: visible !important;
        }}

        /* Default teks di dalam dropzone (di atas latar cokelat #4D301B) */
        section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] span,
        section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] small,
        section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] div,
        section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] p {{
            color: #FFFDF9 !important;
            -webkit-text-fill-color: #FFFDF9 !important;
            opacity: 1 !important;
            visibility: visible !important;
        }}
        section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] small {{
            color: #DFC9A6 !important;
            -webkit-text-fill-color: #DFC9A6 !important;
            font-size: 11px !important;
        }}
        section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] svg {{
            fill: {amber_primary} !important;
            color: {amber_primary} !important;
            opacity: 1 !important;
            visibility: visible !important;
        }}

        /* Paksa semua elemen di dalam row file (baik ber-testid stFileUploaderFile maupun wadah file di dropzone) jadi latar terang & teks cokelat tua */
        section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] [data-testid="stFileUploaderFile"],
        section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] [data-testid="stFileUploaderFile"] * {{
            color: {cocoa_text} !important;
            -webkit-text-fill-color: {cocoa_text} !important;
        }}
        section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] [data-testid="stFileUploaderFile"] {{
            background-color: {cream_card} !important;
            border: 1px solid {border_cream} !important;
            border-radius: 8px !important;
            padding: 8px 10px !important;
            display: flex !important;
            align-items: center !important;
            justify-content: space-between !important;
            gap: 8px !important;
        }}
        section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] [data-testid="stFileUploaderFile"] small {{
            color: {cocoa_muted} !important;
            -webkit-text-fill-color: {cocoa_muted} !important;
        }}
        section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] [data-testid="stFileUploaderFile"] svg {{
            fill: {amber_primary} !important;
            color: {amber_primary} !important;
        }}

        /* Fallback selector untuk semua versi Streamlit: jika ada elemen di dalam dropzone yang memiliki latar putih/terang atau merupakan baris file */
        section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] [data-testid="stMarkdownContainer"] p,
        section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] [data-testid="stMarkdownContainer"] span,
        section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] [data-testid="stMarkdownContainer"] div {{
            color: {cocoa_text} !important;
            -webkit-text-fill-color: {cocoa_text} !important;
        }}

        /* Target spesifik semua anak langsung dari wrapper file di dropzone yang memuat nama & ukuran file */
        section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] > div:has(button) > div,
        section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] > div:has(button) > div *,
        section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] div:has(> button):not(:has(input[type="file"])) > div:not(:has(button)),
        section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] div:has(> button):not(:has(input[type="file"])) > div:not(:has(button)) * {{
            color: {cocoa_text} !important;
            -webkit-text-fill-color: {cocoa_text} !important;
        }}

        /* Tombol remove di row file dropzone: ikon silang (×) di dalam lingkaran/kotak */
        section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] [data-testid="stFileUploaderFile"] button,
        section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] div:has(> button):not(:has(input[type="file"])) > button {{
            background-color: {amber_primary} !important;
            border: 1px solid {amber_dark} !important;
            border-radius: 999px !important;
            width: 24px !important;
            height: 24px !important;
            min-width: 24px !important;
            padding: 0 !important;
            display: inline-flex !important;
            align-items: center !important;
            justify-content: center !important;
            position: relative !important;
            font-size: 0 !important;
            line-height: 0 !important;
            color: transparent !important;
            -webkit-text-fill-color: transparent !important;
            flex-shrink: 0 !important;
        }}
        section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] [data-testid="stFileUploaderFile"] button > *,
        section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] [data-testid="stFileUploaderFile"] button span,
        section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] [data-testid="stFileUploaderFile"] button svg,
        section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] div:has(> button):not(:has(input[type="file"])) > button > *,
        section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] div:has(> button):not(:has(input[type="file"])) > button span,
        section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] div:has(> button):not(:has(input[type="file"])) > button svg {{
            display: none !important;
            visibility: hidden !important;
        }}
        section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] [data-testid="stFileUploaderFile"] button::after,
        section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] div:has(> button):not(:has(input[type="file"])) > button::after {{
            content: "↻" !important;
            font-size: 14px !important;
            line-height: 1 !important;
            font-weight: 700 !important;
            color: #FFFFFF !important;
            -webkit-text-fill-color: #FFFFFF !important;
            display: inline-flex !important;
            align-items: center !important;
            justify-content: center !important;
            visibility: visible !important;
        }}

        /* Tombol Browse / Pilih File di dropzone */
        section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] > button,
        section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] > div > button:not([data-testid="stFileUploaderFile"] button),
        section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] [data-testid="stBaseButton-secondary"] {{
            background-color: {cream_pill} !important;
            color: {cocoa_text} !important;
            border: 1px solid {border_cream} !important;
            border-radius: 6px !important;
            font-weight: 700 !important;
            font-size: 14px !important;
            padding: 5px 12px !important;
            opacity: 1 !important;
            visibility: visible !important;
            flex-shrink: 0 !important;
        }}
        section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] > button *,
        section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] > div > button:not([data-testid="stFileUploaderFile"] button) *,
        section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] [data-testid="stBaseButton-secondary"] * {{
            color: {cocoa_text} !important;
            -webkit-text-fill-color: {cocoa_text} !important;
            fill: {cocoa_text} !important;
            opacity: 1 !important;
            visibility: visible !important;
        }}
        section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] > button:hover,
        section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] > div > button:not([data-testid="stFileUploaderFile"] button):hover,
        section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] [data-testid="stBaseButton-secondary"]:hover {{
            background-color: {amber_primary} !important;
            border-color: {amber_dark} !important;
        }}
        section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] > button:hover *,
        section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] > div > button:not([data-testid="stFileUploaderFile"] button):hover *,
        section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] [data-testid="stBaseButton-secondary"]:hover * {{
            color: #FFFFFF !important;
            -webkit-text-fill-color: #FFFFFF !important;
            fill: #FFFFFF !important;
        }}

        /* Kartu ringkas file aktif di bawah uploader */
        .active-file-box {{
            background-color: #4D301B !important;
            border: 1px solid rgba(200, 122, 20, 0.55) !important;
            border-left: 3px solid {amber_primary} !important;
            border-radius: 8px !important;
            padding: 9px 11px !important;
            margin-top: 8px !important;
            margin-bottom: 6px !important;
        }}
        .active-file-title {{
            font-size: 14px !important;
            font-weight: 700 !important;
            color: #FFFDF9 !important;
            -webkit-text-fill-color: #FFFDF9 !important;
            white-space: nowrap;
            overflow: hidden;
            text-overflow: ellipsis;
        }}
        .active-file-sub {{
            font-size: 11px !important;
            color: #DFC9A6 !important;
            -webkit-text-fill-color: #DFC9A6 !important;
            margin-top: 2px;
        }}

        /* Tombol Ganti / Upload Ulang File di Sidebar */
        section[data-testid="stSidebar"] [data-testid="stBaseButton-secondary"]:not([data-testid="stFileUploaderDropzone"] button),
        section[data-testid="stSidebar"] button[kind="secondary"]:not([data-testid="stFileUploaderDropzone"] button) {{
            width: 100% !important;
            background-color: {amber_primary} !important;
            color: #FFFFFF !important;
            border: 1px solid {amber_dark} !important;
            border-radius: 7px !important;
            font-weight: 700 !important;
            font-size: 12.5px !important;
            padding: 7px 12px !important;
            margin-top: 2px !important;
            margin-bottom: 6px !important;
            opacity: 1 !important;
        }}
        section[data-testid="stSidebar"] [data-testid="stBaseButton-secondary"]:not([data-testid="stFileUploaderDropzone"] button) *,
        section[data-testid="stSidebar"] button[kind="secondary"]:not([data-testid="stFileUploaderDropzone"] button) * {{
            color: #FFFFFF !important;
            -webkit-text-fill-color: #FFFFFF !important;
            opacity: 1 !important;
        }}
        section[data-testid="stSidebar"] [data-testid="stBaseButton-secondary"]:not([data-testid="stFileUploaderDropzone"] button):hover,
        section[data-testid="stSidebar"] button[kind="secondary"]:not([data-testid="stFileUploaderDropzone"] button):hover {{
            background-color: {amber_dark} !important;
            border-color: #7A4605 !important;
        }}

        /* Slider & Selectbox di Sidebar */
        section[data-testid="stSidebar"] div[data-baseweb="slider"] div[role="slider"] {{
            background-color: {amber_primary} !important;
            border-color: {cream_card} !important;
        }}
        section[data-testid="stSidebar"] div[data-baseweb="slider"] > div > div > div:nth-child(2) {{
            background-color: {amber_primary} !important;
        }}
        section[data-testid="stSidebar"] div[data-testid="stThumbValue"] {{
            color: {cream_bg} !important;
        }}
        section[data-testid="stSidebar"] input[type="checkbox"]:checked + div {{
            background-color: {amber_primary} !important;
            border-color: {amber_primary} !important;
        }}
        section[data-testid="stSidebar"] div[data-baseweb="select"] > div {{
            background-color: {cocoa_dropzone} !important;
            border-color: #734A2C !important;
            border-radius: 6px !important;
        }}
        section[data-testid="stSidebar"] ul[role="listbox"] {{
            background-color: {cocoa_dark} !important;
            border: 1px solid #734A2C !important;
        }}
        section[data-testid="stSidebar"] ul[role="listbox"] li {{
            background-color: {cocoa_dark} !important;
            color: {cream_bg} !important;
        }}
        section[data-testid="stSidebar"] ul[role="listbox"] li:hover {{
            background-color: {amber_primary} !important;
            color: #FFFFFF !important;
        }}

        /* Top Editorial Header */
        .topbar-wrap {{
            display: flex;
            align-items: flex-end;
            justify-content: space-between;
            gap: 16px;
            padding-bottom: 16px;
            margin-bottom: 18px;
            border-bottom: 1px solid {border_cream};
            flex-wrap: wrap;
        }}
        .topbar-left {{
            display: flex;
            align-items: center;
            gap: 14px;
        }}
        .topbar-title {{
            font-size: 22px;
            font-weight: 700;
            letter-spacing: -0.02em;
            color: {cocoa_text} !important;
            margin: 0;
            line-height: 1.2;
        }}
        .topbar-meta {{
            font-size: 13px;
            color: {cocoa_muted} !important;
            margin: 3px 0 0 0;
        }}
        .topbar-right {{
            display: flex;
            align-items: center;
            gap: 8px;
            flex-wrap: wrap;
        }}
        .meta-tag {{
            background: {cream_card};
            border: 1px solid {border_cream};
            color: {cocoa_muted} !important;
            font-size: 12px;
            font-weight: 500;
            padding: 5px 10px;
            border-radius: 6px;
        }}
        .meta-tag strong {{
            color: {cocoa_text} !important;
            font-weight: 600;
        }}

        /* KPI Strip */
        .kpi-strip {{
            display: grid;
            grid-template-columns: repeat(4, minmax(0, 1fr));
            background: {cream_card};
            border: 1px solid {border_cream};
            border-radius: 10px;
            margin-bottom: 18px;
            overflow: hidden;
        }}
        @media (max-width: 1024px) {{
            .kpi-strip {{
                grid-template-columns: repeat(2, minmax(0, 1fr));
            }}
        }}
        @media (max-width: 600px) {{
            .kpi-strip {{
                grid-template-columns: 1fr;
            }}
        }}
        .kpi-cell {{
            padding: 16px 20px;
            border-right: 1px solid {border_cream};
        }}
        .kpi-cell:last-child {{
            border-right: none;
        }}
        @media (max-width: 1024px) {{
            .kpi-cell:nth-child(2) {{
                border-right: none;
            }}
            .kpi-cell:nth-child(1),
            .kpi-cell:nth-child(2) {{
                border-bottom: 1px solid {border_cream};
            }}
        }}
        @media (max-width: 600px) {{
            .kpi-cell {{
                border-right: none;
                border-bottom: 1px solid {border_cream};
            }}
            .kpi-cell:last-child {{
                border-bottom: none;
            }}
        }}
        .kpi-label {{
            font-size: 12px;
            font-weight: 600;
            color: {cocoa_muted} !important;
            margin-bottom: 6px;
        }}
        .kpi-number {{
            font-size: 26px;
            font-weight: 700;
            letter-spacing: -0.02em;
            color: {cocoa_text} !important;
            line-height: 1.15;
            font-variant-numeric: tabular-nums;
            margin-bottom: 6px;
        }}
        .kpi-sub {{
            font-size: 12px;
            color: {cocoa_muted} !important;
            display: flex;
            align-items: center;
            gap: 6px;
        }}
        .delta-tag {{
            color: {amber_dark} !important;
            background: {amber_soft};
            padding: 1px 6px;
            border-radius: 4px;
            font-weight: 600;
            font-size: 11.5px;
            white-space: nowrap;
            flex-shrink: 0;
        }}

        /* Method Note & Empty State Card */
        .method-note {{
            background: {cream_card};
            border: 1px solid {border_cream};
            border-left: 3px solid {amber_primary};
            border-radius: 8px;
            padding: 12px 16px;
            margin-bottom: 18px;
            font-size: 13px;
            line-height: 1.55;
            color: {cocoa_text} !important;
        }}
        .method-note strong {{
            color: {cocoa_text} !important;
            font-weight: 600;
        }}

        .empty-upload-card {{
            background: {cream_card};
            border: 1px solid {border_cream};
            border-left: 4px solid {amber_primary};
            border-radius: 10px;
            padding: 20px 22px;
            margin-top: 8px;
            color: {cocoa_text} !important;
        }}
        .empty-upload-card h3 {{
            font-size: 16px;
            font-weight: 700;
            color: {cocoa_text} !important;
            margin: 0 0 6px 0;
        }}
        .empty-upload-card p {{
            font-size: 13.5px;
            color: {cocoa_muted} !important;
            margin: 0 0 10px 0;
            line-height: 1.55;
        }}
        .empty-upload-card ul {{
            margin: 0;
            padding-left: 18px;
            font-size: 13px;
            color: {cocoa_text} !important;
            line-height: 1.65;
        }}

        /* Tabs */
        div[data-testid="stTabs"] [data-baseweb="tab-list"] {{
            gap: 24px !important;
            background: transparent !important;
            padding: 0 !important;
            border-bottom: 1px solid {border_cream} !important;
            margin-bottom: 18px !important;
        }}
        div[data-testid="stTabs"] button[role="tab"] {{
            height: 40px !important;
            padding: 0 2px !important;
            font-size: 13.5px !important;
            font-weight: 500 !important;
            color: {cocoa_muted} !important;
            background: transparent !important;
            border: none !important;
            border-bottom: 2px solid transparent !important;
            border-radius: 0 !important;
        }}
        div[data-testid="stTabs"] button[role="tab"] p,
        div[data-testid="stTabs"] button[role="tab"] span {{
            color: {cocoa_muted} !important;
        }}
        div[data-testid="stTabs"] button[role="tab"]:hover,
        div[data-testid="stTabs"] button[role="tab"]:hover p,
        div[data-testid="stTabs"] button[role="tab"]:hover span {{
            color: {cocoa_text} !important;
        }}
        div[data-testid="stTabs"] button[role="tab"][aria-selected="true"] {{
            color: {cocoa_text} !important;
            border-bottom: 2px solid {amber_primary} !important;
        }}
        div[data-testid="stTabs"] button[role="tab"][aria-selected="true"] p,
        div[data-testid="stTabs"] button[role="tab"][aria-selected="true"] span {{
            color: {cocoa_text} !important;
            font-weight: 700 !important;
        }}
        div[data-testid="stTabs"] [data-baseweb="tab-highlight"],
        div[data-testid="stTabs"] [data-baseweb="tab-border"] {{
            display: none !important;
        }}

        .section-head {{
            margin-bottom: 12px;
        }}
        .section-head h3 {{
            font-size: 16px;
            font-weight: 700;
            color: {cocoa_text} !important;
            margin: 0 0 3px 0;
            letter-spacing: -0.01em;
        }}
        .section-head p {{
            font-size: 13px;
            color: {cocoa_muted} !important;
            margin: 0;
        }}

        /* Dataframe & Tombol Export */
        [data-testid="stDataFrame"] {{
            background-color: {cream_card} !important;
            border: 1px solid {border_cream} !important;
            border-radius: 8px !important;
            padding: 4px !important;
        }}
        [data-testid="stDataFrame"] > div {{
            background-color: {cream_card} !important;
            color: {cocoa_text} !important;
        }}
        [data-testid="stDataFrame"] button,
        [data-testid="stDataFrame"] [data-testid="stElementToolbar"] button,
        [data-testid="stDataFrame"] [role="button"] {{
            background-color: {cream_pill} !important;
            color: {cocoa_text} !important;
            border: 1px solid {border_cream} !important;
            border-radius: 6px !important;
        }}
        [data-testid="stDataFrame"] button:hover {{
            background-color: {amber_primary} !important;
            color: #FFFFFF !important;
            border-color: {amber_dark} !important;
        }}
        [data-testid="stDataFrame"] button svg,
        [data-testid="stDataFrame"] [data-testid="stElementToolbar"] svg {{
            fill: {cocoa_text} !important;
            color: {cocoa_text} !important;
        }}
        [data-testid="stDataFrame"] button:hover svg {{
            fill: #FFFFFF !important;
            color: #FFFFFF !important;
        }}

        [data-testid="stPopoverBody"],
        div[data-baseweb="popover"] > div {{
            background-color: {cream_card} !important;
            color: {cocoa_text} !important;
            border: 1px solid {border_cream} !important;
            border-radius: 8px !important;
        }}
        [data-testid="stDownloadButton"] button {{
            background-color: {amber_primary} !important;
            color: #FFFFFF !important;
            border: 1px solid {amber_dark} !important;
            border-radius: 7px !important;
            font-weight: 600 !important;
            font-size: 13px !important;
            padding: 7px 16px !important;
            margin-top: 10px !important;
        }}
        [data-testid="stDownloadButton"] button:hover {{
            background-color: {amber_dark} !important;
            color: #FFFFFF !important;
        }}
        [data-testid="stDownloadButton"] button p,
        [data-testid="stDownloadButton"] button span {{
            color: #FFFFFF !important;
        }}

        .eval-summary {{
            background: {cream_card};
            border: 1px solid {border_cream};
            border-radius: 8px;
            padding: 14px 16px;
            margin: 14px 0 18px 0;
            font-size: 13px;
            line-height: 1.6;
            color: {cocoa_text} !important;
        }}
        .eval-summary strong {{
            color: {cocoa_text} !important;
            font-weight: 600;
        }}

        .upload-hint {{
            font-size: 11.5px;
            line-height: 1.45;
            color: #E3CFAF !important;
            margin: 6px 0 4px 0;
        }}
        .upload-hint strong {{
            color: #FFFDF9 !important;
            font-weight: 600;
        }}
        .sidebar-err-box {{
            background-color: #5A1E14 !important;
            border: 1px solid #C94A38 !important;
            border-left: 3px solid #E56B58 !important;
            border-radius: 7px;
            padding: 10px 12px;
            margin-top: 8px;
            font-size: 12px;
            line-height: 1.45;
            color: #FFF5F2 !important;
        }}
        .sidebar-err-box strong {{
            color: #FFFFFF !important;
            font-weight: 700;
        }}
    </style>
    """
    st.markdown(css, unsafe_allow_html=True)
    return {
        "cream_card": cream_card,
        "cream_pill": cream_pill,
        "amber_primary": amber_primary,
        "amber_dark": amber_dark,
        "cocoa_text": cocoa_text,
        "cocoa_muted": cocoa_muted,
        "border_cream": border_cream,
    }


@st.cache_data
def load_and_clean_excel(file_source) -> pd.DataFrame:
    """
    Membaca file Excel berformat Bulan & Tahun dan nilai deret waktu.
    Hasil dibakukan menjadi ds (tanggal awal bulan) dan y (nilai).
    """
    xls = pd.ExcelFile(file_source)
    df_raw = pd.read_excel(xls, sheet_name=xls.sheet_names[0])

    rows = []
    current_year = None

    for _, row in df_raw.iterrows():
        month_num = None
        month_name = None
        year_value = None
        numeric_candidates = []

        for value in row.tolist():
            if pd.isna(value):
                continue

            if isinstance(value, (pd.Timestamp,)):
                month_num = value.month
                month_name = MONTHS_ID[month_num - 1]
                year_value = value.year
                continue

            text_value = str(value).strip()
            text_lower = text_value.lower()

            for name, number in MONTHS_MAP.items():
                if re.search(rf"\b{name}\b", text_lower):
                    month_num = number
                    month_name = MONTHS_ID[number - 1]

            year_match = re.search(r"\b(20\d{2})(?:\.0+)?\b", text_value)
            if year_match and not re.search(
                r"[a-zA-Z]",
                text_value.replace(year_match.group(0), "").strip()
            ) and len(text_value) <= 8:
                year_value = int(year_match.group(1))
            elif year_match and month_num is not None:
                year_value = int(year_match.group(1))

            try:
                if isinstance(value, (int, float, np.integer, np.floating)):
                    number_value = float(value)
                elif re.match(r"^\d{1,3}([.,]\d{3})+$", text_value):
                    number_value = float(re.sub(r"[.,]", "", text_value))
                else:
                    cleaned = re.sub(r"[^\d.,-]", "", text_value).replace(",", ".")
                    number_value = (
                        float(cleaned)
                        if cleaned not in ("", ".", "-")
                        else None
                    )

                if number_value is not None and number_value > 0:
                    numeric_candidates.append(number_value)
            except (TypeError, ValueError):
                pass

        if year_value is not None:
            current_year = year_value

        price_candidates = []
        for index, candidate in enumerate(numeric_candidates):
            if current_year is not None and float(candidate) == float(current_year):
                continue
            if (
                month_num is not None
                and index == 0
                and len(numeric_candidates) >= 2
                and 1 <= candidate <= 200
            ):
                continue
            price_candidates.append(candidate)

        if month_num is not None and current_year is not None and price_candidates:
            price = price_candidates[-1]
            if price >= 1000:
                price = price / 1000.0

            rows.append({
                "ds": pd.Timestamp(
                    year=current_year,
                    month=month_num,
                    day=1
                ),
                "Tahun": current_year,
                "Bulan": month_name,
                "Periode": f"{month_name} {current_year}",
                "y": float(price),
            })

    if not rows:
        raise ValueError(
            "Data tidak terbaca. Pastikan file memuat nama bulan, tahun, dan nilai."
        )

    clean = (
        pd.DataFrame(rows)
        .sort_values("ds")
        .reset_index(drop=True)
    )

    if clean["ds"].duplicated().any():
        duplicates = clean.loc[clean["ds"].duplicated(), "Periode"].tolist()
        raise ValueError(f"Terdapat periode bulanan duplikat: {duplicates}")

    expected_dates = pd.date_range(
        start=clean["ds"].min(),
        end=clean["ds"].max(),
        freq="MS"
    )
    actual_dates = pd.DatetimeIndex(clean["ds"])

    if not actual_dates.equals(expected_dates):
        missing_dates = expected_dates.difference(actual_dates)
        missing_labels = [
            f"{MONTHS_ID[d.month - 1]} {d.year}" for d in missing_dates
        ]
        raise ValueError(
            "Data harus berurutan bulanan tanpa bulan yang hilang. "
            f"Periode yang belum tersedia: {', '.join(missing_labels)}"
        )

    if len(clean) < 24:
        raise ValueError(
            "Minimal diperlukan 24 observasi bulanan agar tersedia data "
            "training dan pengujian 12 bulan."
        )

    clean["t"] = np.arange(1, len(clean) + 1)
    return clean


def fit_manual_additive_model(data: pd.DataFrame):
    """
    Model pembanding manual yang sama dengan worksheet Excel:
    tren linear g(t) = a + bt, lalu seasonality = rata-rata residual per bulan.
    """
    work = data.copy()
    t = work["t"].to_numpy(dtype=float)
    y = work["y"].to_numpy(dtype=float)

    n = len(work)
    if n < 2:
        raise ValueError("Data training terlalu sedikit untuk menghitung tren.")

    sum_t = np.sum(t)
    sum_y = np.sum(y)
    sum_t2 = np.sum(t ** 2)
    sum_ty = np.sum(t * y)
    denominator = n * sum_t2 - sum_t ** 2

    if denominator == 0:
        raise ValueError("Koefisien tren tidak dapat dihitung dari data ini.")

    b = (n * sum_ty - sum_t * sum_y) / denominator
    a = (sum_y - b * sum_t) / n

    trend = a + b * t
    residual = y - trend

    seasonal = (
        pd.DataFrame({
            "month_number": work["ds"].dt.month.to_numpy(),
            "residual": residual,
        })
        .groupby("month_number")["residual"]
        .mean()
    )

    return {
        "a": float(a),
        "b": float(b),
        "seasonality": seasonal,
        "yhat_train": trend + work["ds"].dt.month.map(seasonal).to_numpy(),
        "residuals": residual,
    }


def predict_manual_additive(model, target_data: pd.DataFrame) -> np.ndarray:
    """Memprediksi data target memakai tren dan seasonality model manual."""
    t = target_data["t"].to_numpy(dtype=float)
    month_number = target_data["ds"].dt.month
    seasonal_values = month_number.map(model["seasonality"]).to_numpy(dtype=float)
    return model["a"] + model["b"] * t + seasonal_values


@st.cache_data(show_spinner=False)
def run_prophet_forecast(
    data: pd.DataFrame,
    periods: int,
    changepoint_prior_scale: float,
    seasonality_mode: str,
    fourier_order: int,
):
    """
    Melatih Prophet pada data yang diberikan dan mengembalikan
    fitted values + forecast ke depan. interval_width=0.80 berarti
    interval prediksi 80%.
    """
    model = Prophet(
        yearly_seasonality=fourier_order,
        weekly_seasonality=False,
        daily_seasonality=False,
        changepoint_prior_scale=changepoint_prior_scale,
        seasonality_mode=seasonality_mode,
        interval_width=0.80,
    )
    model.fit(data[["ds", "y"]])

    future = model.make_future_dataframe(
        periods=periods,
        freq="MS",
        include_history=True,
    )
    forecast = model.predict(future)
    return forecast


def calc_metrics(y_true: np.ndarray, y_pred: np.ndarray):
    """Menghitung metrik evaluasi pada pasangan aktual dan prediksi."""
    actual = np.asarray(y_true, dtype=float)
    predicted = np.asarray(y_pred, dtype=float)

    valid = np.isfinite(actual) & np.isfinite(predicted)
    actual = actual[valid]
    predicted = predicted[valid]

    if len(actual) == 0:
        raise ValueError("Tidak ada pasangan aktual dan prediksi yang valid.")

    error = actual - predicted
    mse = float(np.mean(error ** 2))
    rmse = float(np.sqrt(mse))
    mae = float(np.mean(np.abs(error)))

    nonzero_actual = actual != 0
    if nonzero_actual.any():
        mape = float(
            np.mean(
                np.abs(error[nonzero_actual] / actual[nonzero_actual])
            ) * 100
        )
    else:
        mape = float("nan")

    ss_res = float(np.sum(error ** 2))
    ss_tot = float(np.sum((actual - np.mean(actual)) ** 2))
    r2 = float(1 - ss_res / ss_tot) if ss_tot > 0 else float("nan")

    return {
        "MSE": mse,
        "RMSE": rmse,
        "MAE": mae,
        "MAPE": mape,
        "R2": r2,
        "n": int(len(actual)),
    }


pal = inject_palette_css()

if "uploader_key" not in st.session_state:
    st.session_state["uploader_key"] = 0

st.sidebar.markdown('<div class="sb-section-label">Dataset</div>', unsafe_allow_html=True)
uploaded_file = st.sidebar.file_uploader(
    "Upload Dataset Excel (.xlsx)",
    type=["xlsx"],
    key=f"excel_uploader_{st.session_state['uploader_key']}",
    help="Wajib mengupload file Excel (.xlsx) dengan minimal 24 data bulan berurutan",
)
st.sidebar.markdown(
    '<div class="upload-hint">Ketentuan: wajib upload file <strong>.xlsx</strong> dengan minimal <strong>24 data bulan</strong> berurutan tanpa bulan kosong (untuk pembagian data training dan pengujian 12 bulan terakhir).</div>',
    unsafe_allow_html=True,
)

if uploaded_file is None:
    st.markdown(
        """
        <div class="topbar-wrap">
            <div class="topbar-left">
                <div>
                    <h1 class="topbar-title">Peramalan Bisnis — Facebook Prophet &amp; Model Aditif Manual</h1>
                    <p class="topbar-meta">Aplikasi Perhitungan Time Series &amp; Evaluasi Out-of-Sample • Wajib Upload Dataset Bulanan (.xlsx)</p>
                </div>
            </div>
            <div class="topbar-right">
                <span class="meta-tag">Dataset: <strong>Belum Diupload</strong></span>
            </div>
        </div>
        <div class="empty-upload-card">
            <h3>Silakan Upload File Dataset Excel (.xlsx) Terlebih Dahulu</h3>
            <p>Tidak ada dataset default yang dimuat saat aplikasi dibuka. Gunakan panel <strong>Upload Dataset Excel (.xlsx)</strong> di sidebar kiri untuk memulai perhitungan.</p>
            <ul>
                <li>Format file: <strong>.xlsx</strong> berisi data bulan, tahun, dan nilai deret waktu.</li>
                <li>Jumlah data: minimal <strong>24 observasi bulanan</strong> berurutan tanpa bulan kosong.</li>
                <li>Evaluasi otomatis: 12 bulan terakhir dijadikan data testing, sisanya menjadi data training.</li>
            </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.stop()

try:
    df = load_and_clean_excel(uploaded_file)
    active_file_label = uploaded_file.name
except ValueError as e:
    err_msg = str(e)
    is_short_data = "Minimal diperlukan 24 observasi bulanan" in err_msg
    st.markdown(
        """
        <div class="topbar-wrap">
            <div class="topbar-left">
                <div>
                    <h1 class="topbar-title">Peramalan Bisnis — Facebook Prophet &amp; Model Aditif Manual</h1>
                    <p class="topbar-meta">Aplikasi Perhitungan Time Series &amp; Evaluasi Out-of-Sample • Wajib Upload Dataset Bulanan (.xlsx)</p>
                </div>
            </div>
            <div class="topbar-right">
                <span class="meta-tag">Dataset: <strong>Ditolak</strong></span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.sidebar.markdown(
        f'<div class="sidebar-err-box"><strong>File {uploaded_file.name} ditolak:</strong> {err_msg}</div>',
        unsafe_allow_html=True,
    )
    if is_short_data:
        st.error(
            f"Jumlah data pada file **{uploaded_file.name}** kurang dari 24 bulan. "
            f"Silakan upload file Excel yang memuat minimal **24 data bulan** berurutan."
        )
    else:
        st.error(f"Gagal memproses file **{uploaded_file.name}**: {err_msg}")
    st.stop()
except Exception as e:
    st.markdown(
        """
        <div class="topbar-wrap">
            <div class="topbar-left">
                <div>
                    <h1 class="topbar-title">Peramalan Bisnis — Facebook Prophet &amp; Model Aditif Manual</h1>
                    <p class="topbar-meta">Aplikasi Perhitungan Time Series &amp; Evaluasi Out-of-Sample • Wajib Upload Dataset Bulanan (.xlsx)</p>
                </div>
            </div>
            <div class="topbar-right">
                <span class="meta-tag">Dataset: <strong>Gagal Dibaca</strong></span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.sidebar.markdown(
        f'<div class="sidebar-err-box"><strong>Gagal membaca {uploaded_file.name}:</strong> {e}</div>',
        unsafe_allow_html=True,
    )
    st.error(f"Gagal membaca file Excel: {e}")
    st.stop()

st.sidebar.markdown('<div class="sb-section-label">Parameter Model</div>', unsafe_allow_html=True)
horizon = st.sidebar.slider("Horizon Peramalan (Bulan)", min_value=6, max_value=24, value=12, step=1)
changepoint_scale = st.sidebar.slider(
    "Changepoint Prior Scale",
    min_value=0.01,
    max_value=0.50,
    value=0.05,
    step=0.01,
)
fourier_order = st.sidebar.slider(
    "Orde Fourier Tahunan",
    min_value=1,
    max_value=10,
    value=5,
    step=1,
)
seasonality_mode = st.sidebar.selectbox(
    "Seasonality Mode",
    options=["additive", "multiplicative"],
    index=0,
)
show_excel_line = st.sidebar.checkbox("Tampilkan Pembanding Model Aditif Manual (Excel)", value=True)
st.sidebar.caption("Evaluasi otomatis menggunakan 12 bulan terakhir sebagai data testing.")

test_size = 12
train_df = df.iloc[:-test_size].copy().reset_index(drop=True)
test_df = df.iloc[-test_size:].copy().reset_index(drop=True)

if len(train_df) < 12:
    st.error("Jumlah data training minimal 12 bulan setelah pemisahan data testing.")
    st.stop()

validation_forecast_all = run_prophet_forecast(
    train_df,
    len(test_df),
    changepoint_scale,
    seasonality_mode,
    fourier_order,
)
validation_forecast = (
    validation_forecast_all[
        validation_forecast_all["ds"].isin(test_df["ds"])
    ][["ds", "yhat", "yhat_lower", "yhat_upper"]]
    .sort_values("ds")
    .reset_index(drop=True)
)

if len(validation_forecast) != len(test_df):
    st.error(
        "Tanggal hasil prediksi tidak sama dengan tanggal data testing. "
        "Periksa apakah data bulanan sudah lengkap dan berurutan."
    )
    st.stop()

manual_validation_model = fit_manual_additive_model(train_df)
test_result = test_df[["ds", "Tahun", "Bulan", "Periode", "y"]].copy()
test_result["Prophet_Prediction"] = validation_forecast["yhat"].to_numpy()
test_result["Prophet_Lower_80"] = validation_forecast["yhat_lower"].to_numpy()
test_result["Prophet_Upper_80"] = validation_forecast["yhat_upper"].to_numpy()
test_result["Manual_Prediction"] = predict_manual_additive(
    manual_validation_model,
    test_df,
)
test_result["Prophet_Error"] = (
    test_result["y"] - test_result["Prophet_Prediction"]
)
test_result["Prophet_APE"] = (
    np.abs(test_result["Prophet_Error"]) / test_result["y"].abs() * 100
)
test_result["Manual_Error"] = (
    test_result["y"] - test_result["Manual_Prediction"]
)
test_result["Manual_APE"] = (
    np.abs(test_result["Manual_Error"]) / test_result["y"].abs() * 100
)

metrics_prophet = calc_metrics(
    test_result["y"].to_numpy(),
    test_result["Prophet_Prediction"].to_numpy(),
)
metrics_excel = calc_metrics(
    test_result["y"].to_numpy(),
    test_result["Manual_Prediction"].to_numpy(),
)

forecast_df = run_prophet_forecast(
    df,
    horizon,
    changepoint_scale,
    seasonality_mode,
    fourier_order,
)
fut_forecast_df = (
    forecast_df[forecast_df["ds"] > df["ds"].max()]
    .copy()
    .reset_index(drop=True)
)

manual_final_model = fit_manual_additive_model(df)
manual_hist_pred = predict_manual_additive(manual_final_model, df)

manual_future_data = pd.DataFrame({
    "ds": fut_forecast_df["ds"].to_numpy(),
    "t": np.arange(len(df) + 1, len(df) + len(fut_forecast_df) + 1),
})
manual_future_pred = predict_manual_additive(
    manual_final_model,
    manual_future_data,
)

test_eval_table = pd.DataFrame({
    "Periode": test_result["Periode"],
    "Nilai Aktual": test_result["y"].round(3),
    "Prediksi Prophet": test_result["Prophet_Prediction"].round(3),
    "APE Prophet (%)": test_result["Prophet_APE"].round(3),
    "Prediksi Manual Excel": test_result["Manual_Prediction"].round(3),
    "APE Manual Excel (%)": test_result["Manual_APE"].round(3),
})

n_hist = len(df)
mape_p = metrics_prophet["MAPE"]
mape_e = metrics_excel["MAPE"]

st.markdown(
    f"""
    <div class="topbar-wrap">
        <div class="topbar-left">
            <div>
                <h1 class="topbar-title">Peramalan Bisnis — Facebook Prophet &amp; Model Aditif Manual</h1>
                <p class="topbar-meta">Aplikasi Perhitungan Time Series &amp; Evaluasi Out-of-Sample • {n_hist} observasi bulanan ({len(train_df)} training, {len(test_df)} testing)</p>
            </div>
        </div>
        <div class="topbar-right">
            <span class="meta-tag">Dataset: <strong>{active_file_label}</strong></span>
            <span class="meta-tag">Mode: <strong>{seasonality_mode.capitalize()}</strong></span>
            <span class="meta-tag">Horizon: <strong>{horizon} Bulan</strong></span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

mean_val = df["y"].mean()
min_val = df["y"].min()
max_val = df["y"].max()

last_val = df["y"].iloc[-1]
prev_val = df["y"].iloc[-2]
diff_prev = last_val - prev_val
prev_arrow = "▲" if diff_prev >= 0 else "▼"

end_fc = fut_forecast_df["yhat"].iloc[-1]
end_date_str = f"{MONTHS_ID[fut_forecast_df['ds'].iloc[-1].month - 1]} {fut_forecast_df['ds'].iloc[-1].year}"
diff_fc = end_fc - last_val
fc_arrow = "▲" if diff_fc >= 0 else "▼"

st.markdown(
    f"""
    <div class="kpi-strip">
        <div class="kpi-cell">
            <div class="kpi-label">Rata-Rata Historis</div>
            <div class="kpi-number">{mean_val:.2f}</div>
            <div class="kpi-sub">Rentang {min_val:.2f} – {max_val:.2f}</div>
        </div>
        <div class="kpi-cell">
            <div class="kpi-label">Aktual ({df['Periode'].iloc[-1]})</div>
            <div class="kpi-number">{last_val:.2f}</div>
            <div class="kpi-sub">
                <span class="delta-tag">{prev_arrow} {diff_prev:+.2f}</span>
                <span>dari bulan sebelumnya</span>
            </div>
        </div>
        <div class="kpi-cell">
            <div class="kpi-label">Proyeksi ({end_date_str})</div>
            <div class="kpi-number">{end_fc:.2f}</div>
            <div class="kpi-sub">
                <span class="delta-tag">{fc_arrow} {diff_fc:+.2f}</span>
                <span>vs {df['Periode'].iloc[-1]}</span>
            </div>
        </div>
        <div class="kpi-cell">
            <div class="kpi-label">MAPE Uji {test_df['Tahun'].iloc[-1]} (Prophet)</div>
            <div class="kpi-number">{mape_p:.2f}%</div>
            <div class="kpi-sub">Manual Excel: <strong>{mape_e:.2f}%</strong></div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    f"""
    <div class="method-note">
        <strong>Skema Evaluasi Out-of-Sample:</strong> Model diuji pada {len(test_df)} bulan terakhir
        ({test_df['Periode'].iloc[0]}–{test_df['Periode'].iloc[-1]}) setelah dilatih menggunakan
        {len(train_df)} bulan sebelumnya ({train_df['Periode'].iloc[0]}–{train_df['Periode'].iloc[-1]}).
        Untuk proyeksi ke depan, model final dilatih ulang menggunakan seluruh {len(df)} observasi.
        Satuan nilai mengikuti angka pada file sumber.
    </div>
    """,
    unsafe_allow_html=True,
)

tab1, tab2, tab3, tab4 = st.tabs([
    "Grafik Peramalan",
    "Komponen Model",
    "Tabel & Export Data",
    "Perbandingan Model",
])

with tab1:
    st.markdown(
        f"""
        <div class="section-head">
            <h3>Proyeksi Deret Waktu ({horizon} Bulan ke Depan)</h3>
            <p>Perbandingan data aktual, garis prediksi Prophet beserta interval kepercayaan 80%, dan baseline model aditif manual.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=pd.concat([forecast_df["ds"], forecast_df["ds"][::-1]]),
        y=pd.concat([forecast_df["yhat_upper"], forecast_df["yhat_lower"][::-1]]),
        fill="toself",
        fillcolor="rgba(200, 122, 20, 0.16)",
        line=dict(color="rgba(255,255,255,0)"),
        hoverinfo="skip",
        name="Interval Prediksi (80%)",
    ))

    fig.add_trace(go.Scatter(
        x=df["ds"],
        y=df["y"],
        mode="lines+markers",
        name="Nilai Aktual",
        line=dict(color=pal["cocoa_text"], width=2.2),
        marker=dict(size=4.5, color=pal["cocoa_text"]),
    ))

    fig.add_trace(go.Scatter(
        x=forecast_df["ds"],
        y=forecast_df["yhat"],
        mode="lines",
        name="Prophet (yhat)",
        line=dict(color=pal["amber_primary"], width=2.5),
    ))

    if show_excel_line:
        all_excel_yhat = np.concatenate([manual_hist_pred, manual_future_pred])
        fig.add_trace(go.Scatter(
            x=forecast_df["ds"],
            y=all_excel_yhat,
            mode="lines",
            name="Model Aditif Manual (Excel)",
            line=dict(color=pal["cocoa_muted"], width=1.8, dash="dash"),
        ))

    cutoff_date = df["ds"].iloc[-1]
    fig.add_vline(x=cutoff_date, line_width=1.3, line_dash="dot", line_color=pal["amber_dark"])

    fig.update_layout(
        paper_bgcolor=pal["cream_card"],
        plot_bgcolor=pal["cream_card"],
        font=dict(color=pal["cocoa_text"], size=12),
        height=450,
        xaxis=dict(title="Periode", gridcolor="#EFE4CE", linecolor=pal["border_cream"]),
        yaxis=dict(title="Nilai", gridcolor="#EFE4CE", linecolor=pal["border_cream"]),
        hovermode="x unified",
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0,
            font=dict(color=pal["cocoa_text"], size=12),
            bgcolor="rgba(0,0,0,0)",
        ),
        margin=dict(l=16, r=16, t=42, b=16),
    )
    st.plotly_chart(fig, use_container_width=True)
    st.caption(
        "Garis batas vertikal menandai akhir data historis. Nilai MAPE dihitung secara terpisah pada tab Perbandingan Model menggunakan data testing."
    )

with tab2:
    st.markdown(
        """
        <div class="section-head">
            <h3>Dekomposisi Komponen Waktu Prophet</h3>
            <p>Pemisahan komponen tren jangka panjang g(t) dan pola musiman tahunan s(t) dari model final.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    fig_comp = make_subplots(
        rows=2,
        cols=1,
        subplot_titles=("Komponen Tren g(t)", "Komponen Musiman Tahunan s(t)"),
        vertical_spacing=0.14,
    )

    fig_comp.add_trace(
        go.Scatter(
            x=forecast_df["ds"],
            y=forecast_df["trend"],
            mode="lines",
            name="Trend g(t)",
            line=dict(color=pal["cocoa_text"], width=2.4),
        ),
        row=1,
        col=1,
    )

    fig_comp.add_trace(
        go.Scatter(
            x=forecast_df["ds"],
            y=forecast_df["yearly"],
            mode="lines",
            name="Yearly Seasonality s(t)",
            line=dict(color=pal["amber_primary"], width=2.2),
        ),
        row=2,
        col=1,
    )

    fig_comp.update_layout(
        paper_bgcolor=pal["cream_card"],
        plot_bgcolor=pal["cream_card"],
        font=dict(color=pal["cocoa_text"], size=12),
        height=500,
        showlegend=False,
        margin=dict(l=16, r=16, t=44, b=16),
    )
    fig_comp.update_xaxes(gridcolor="#EFE4CE", linecolor=pal["border_cream"])
    fig_comp.update_yaxes(gridcolor="#EFE4CE", linecolor=pal["border_cream"])
    st.plotly_chart(fig_comp, use_container_width=True)

with tab3:
    st.markdown(
        f"""
        <div class="section-head">
            <h3>Tabel Proyeksi {horizon} Bulan ke Depan</h3>
            <p>Rincian nilai prediksi Prophet, batas interval 80%, komponen dekomposisi, serta pembanding model aditif manual.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    table_out = pd.DataFrame({
        "No (t)": np.arange(n_hist + 1, n_hist + len(fut_forecast_df) + 1),
        "Periode": [
            f"{MONTHS_ID[d.month - 1]} {d.year}"
            for d in fut_forecast_df["ds"]
        ],
        "Prophet (yhat)": fut_forecast_df["yhat"].round(3),
        "Lower (80%)": fut_forecast_df["yhat_lower"].round(3),
        "Upper (80%)": fut_forecast_df["yhat_upper"].round(3),
        "Trend": fut_forecast_df["trend"].round(3),
        "Musiman": fut_forecast_df["yearly"].round(3),
        "Manual Additive (Excel)": np.round(manual_future_pred, 3),
    })

    st.dataframe(table_out, use_container_width=True, hide_index=True)

    buffer = io.BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        table_out.to_excel(
            writer,
            index=False,
            sheet_name="Forecast_2026",
        )
        test_eval_table.to_excel(
            writer,
            index=False,
            sheet_name="Evaluasi_Testing",
        )
        pd.DataFrame([
            {"Metrik": "MSE", "Prophet": metrics_prophet["MSE"], "Manual Excel": metrics_excel["MSE"]},
            {"Metrik": "RMSE", "Prophet": metrics_prophet["RMSE"], "Manual Excel": metrics_excel["RMSE"]},
            {"Metrik": "MAE", "Prophet": metrics_prophet["MAE"], "Manual Excel": metrics_excel["MAE"]},
            {"Metrik": "MAPE (%)", "Prophet": metrics_prophet["MAPE"], "Manual Excel": metrics_excel["MAPE"]},
            {"Metrik": "R2", "Prophet": metrics_prophet["R2"], "Manual Excel": metrics_excel["R2"]},
        ]).to_excel(
            writer,
            index=False,
            sheet_name="Ringkasan_Metrik",
        )

    st.download_button(
        label="Export Forecast dan Evaluasi ke Excel (.xlsx)",
        data=buffer.getvalue(),
        file_name="Hasil_Peramalan_Prophet_dan_Evaluasi.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )

with tab4:
    st.markdown(
        """
        <div class="section-head">
            <h3>Evaluasi Akurasi Model: Prophet vs Model Aditif Manual</h3>
            <p>Pengukuran kesalahan prediksi pada 12 bulan data testing yang tidak dilibatkan saat pelatihan model.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    comp_df = pd.DataFrame({
        "Metrik Evaluasi": [
            "MSE (Mean Squared Error)",
            "RMSE (Root Mean Squared Error)",
            "MAE (Mean Absolute Error)",
            "MAPE (Mean Absolute Percentage Error)",
            "Koefisien Determinasi (R²)",
        ],
        "Facebook Prophet (Python)": [
            f"{metrics_prophet['MSE']:.3f}",
            f"{metrics_prophet['RMSE']:.3f}",
            f"{metrics_prophet['MAE']:.3f}",
            f"{metrics_prophet['MAPE']:.2f}%",
            f"{metrics_prophet['R2']:.3f}",
        ],
        "Model Aditif Manual (Excel)": [
            f"{metrics_excel['MSE']:.3f}",
            f"{metrics_excel['RMSE']:.3f}",
            f"{metrics_excel['MAE']:.3f}",
            f"{metrics_excel['MAPE']:.2f}%",
            f"{metrics_excel['R2']:.3f}",
        ],
    })

    st.dataframe(comp_df, use_container_width=True, hide_index=True)

    if metrics_prophet["MAPE"] < metrics_excel["MAPE"]:
        comparison_sentence = (
            f"MAPE Prophet ({metrics_prophet['MAPE']:.2f}%) lebih rendah dibandingkan "
            f"model aditif manual ({metrics_excel['MAPE']:.2f}%) pada periode pengujian yang sama."
        )
    elif metrics_prophet["MAPE"] > metrics_excel["MAPE"]:
        comparison_sentence = (
            f"MAPE model aditif manual ({metrics_excel['MAPE']:.2f}%) lebih rendah dibandingkan "
            f"Prophet ({metrics_prophet['MAPE']:.2f}%) pada periode pengujian yang sama."
        )
    else:
        comparison_sentence = (
            "Kedua model menghasilkan nilai MAPE yang sama setelah pembulatan."
        )

    st.markdown(
        f"""
        <div class="eval-summary">
            <strong>Ringkasan Pengujian:</strong> {comparison_sentence}
            Pengujian dilakukan pada {len(test_df)} bulan ({test_df['Periode'].iloc[0]}–{test_df['Periode'].iloc[-1]})
            dengan model yang dilatih pada {len(train_df)} bulan ({train_df['Periode'].iloc[0]}–{train_df['Periode'].iloc[-1]}).
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("#### Kurva Aktual vs Prediksi pada Periode Testing")
    eval_chart = go.Figure()
    eval_chart.add_trace(go.Scatter(
        x=test_result["ds"],
        y=test_result["y"],
        mode="lines+markers",
        name="Nilai Aktual",
        line=dict(color=pal["cocoa_text"], width=2.2),
        marker=dict(size=6),
    ))
    eval_chart.add_trace(go.Scatter(
        x=test_result["ds"],
        y=test_result["Prophet_Prediction"],
        mode="lines+markers",
        name="Prediksi Prophet",
        line=dict(color=pal["amber_primary"], width=2.2),
        marker=dict(size=5.5),
    ))
    eval_chart.add_trace(go.Scatter(
        x=test_result["ds"],
        y=test_result["Manual_Prediction"],
        mode="lines+markers",
        name="Prediksi Manual Excel",
        line=dict(color=pal["cocoa_muted"], width=1.8, dash="dash"),
        marker=dict(size=5),
    ))
    eval_chart.update_layout(
        paper_bgcolor=pal["cream_card"],
        plot_bgcolor=pal["cream_card"],
        font=dict(color=pal["cocoa_text"], size=12),
        height=380,
        xaxis=dict(title="Periode pengujian", gridcolor="#EFE4CE"),
        yaxis=dict(title="Nilai", gridcolor="#EFE4CE"),
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0, bgcolor="rgba(0,0,0,0)"),
        margin=dict(l=16, r=16, t=42, b=16),
    )
    st.plotly_chart(eval_chart, use_container_width=True)

    st.markdown("#### Rincian Error Bulanan (Data Testing)")
    st.dataframe(test_eval_table, use_container_width=True, hide_index=True)